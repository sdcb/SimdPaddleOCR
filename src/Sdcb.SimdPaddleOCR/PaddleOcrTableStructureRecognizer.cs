using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Table structure recognition for SLANet_plus (<c>Sdcb.SimdPaddleOCR.Models.TableStructure</c>): reads a
/// table crop and returns its HTML structure tokens (rows, cells, row / column spans) and one box per
/// cell. Fill the cells with text with <see cref="PaddleOcrTableRecognition.Merge"/>. Standalone stage,
/// not part of <see cref="PaddleOcrAll"/>:
/// <code>
/// using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());
/// PaddleOcrTableStructure s = structure.Recognize(bgr, width, height);
/// string html = PaddleOcrTableRecognition.Merge(s, ocrLines, 0, 0, width, height);
/// </code>
/// Preprocessing and decoding follow PaddleX 3.7 (<c>ResizeTableImage</c> 488, ImageNet mean / std,
/// zero padding to 488 x 488, <c>TableLabelDecode</c>). The decoder is an ONNX <c>Loop</c> that stops at
/// the end token, so the number of steps depends on the table. Thread-safe: one shared compiled model,
/// pooled per-call sessions.
/// </summary>
public sealed class PaddleOcrTableStructureRecognizer : IDisposable
{
    private const int Size = TableStructurePostprocess.InputSize;

    private readonly CompiledModel _compiled;
    private readonly OcrSessionPool _pool;
    private readonly PaddleOcrTableStructureRecognizerOptions _options;
    private readonly string[] _vocabulary;
    private readonly int _locationsOutput, _probabilitiesOutput;
    private readonly bool _ownsModel;
    private bool _disposed;

    /// <summary>
    /// Uses a loaded SLANet model; the caller owns <paramref name="model"/>.
    /// <paramref name="dictionary"/> is the structure dictionary (one token per entry, e.g.
    /// <c>TableStructureModel.ReadDictionary()</c>).
    /// </summary>
    public PaddleOcrTableStructureRecognizer(Model model, IReadOnlyList<string> dictionary, PaddleOcrTableStructureRecognizerOptions? options = null)
        : this(model, dictionary, options, ownsModel: false)
    {
    }

    /// <summary>
    /// Loads the model from the current position of <paramref name="model"/> (read forward once, e.g.
    /// <c>TableStructureModel.OpenRead()</c>). The caller still disposes the stream.
    /// </summary>
    public PaddleOcrTableStructureRecognizer(Stream model, IReadOnlyList<string> dictionary, PaddleOcrTableStructureRecognizerOptions? options = null)
        : this(Model.Load(model ?? throw new ArgumentNullException(nameof(model))), dictionary, options, ownsModel: true)
    {
    }

    /// <summary>
    /// Loads the model and a UTF-8 structure dictionary (one token per line, e.g.
    /// <c>TableStructureModel.OpenDictionary()</c>). The caller still disposes both streams.
    /// </summary>
    public PaddleOcrTableStructureRecognizer(Stream model, Stream dictionary, PaddleOcrTableStructureRecognizerOptions? options = null)
        : this(model, ReadDictionary(dictionary), options)
    {
    }

    private PaddleOcrTableStructureRecognizer(Model model, IReadOnlyList<string> dictionary,
        PaddleOcrTableStructureRecognizerOptions? options, bool ownsModel)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        _options = options ?? new PaddleOcrTableStructureRecognizerOptions();
        _ownsModel = ownsModel;
        try
        {
            if (dictionary is null) throw new ArgumentNullException(nameof(dictionary));
            if (dictionary.Count == 0) throw new ArgumentException("The structure dictionary is empty.", nameof(dictionary));
            if (_options.IntraOpThreads is < 0 or > 16 || _options.MaxPooledSessions < 0 || _options.MaxImagePixels < 1)
                throw new ArgumentOutOfRangeException(nameof(options));
            _vocabulary = TableStructurePostprocess.BuildVocabulary(dictionary, _options.MergeNoSpanStructure);
            int threads = _options.IntraOpThreads == 0 ? Math.Min(Environment.ProcessorCount, 4) : _options.IntraOpThreads;
            _compiled = new CompiledModel(model, threads, releaseInput: true);
            using (IOcrSession probe = OcrSessionFactory.Create(_compiled, OcrBackend.Cpu))
            {
                probe.Reshape([1, 3, Size, Size]);
                if (probe.OutputCount != 2)
                    throw new ArgumentException("Table structure needs a model with two outputs (cell locations, structure probabilities).", nameof(model));
                _locationsOutput = -1;
                _probabilitiesOutput = -1;
                for (int i = 0; i < 2; i++)
                {
                    int[] s = probe.GetOutputShape(i).Dimensions;
                    if (s.Length != 3) throw new ArgumentException($"Table structure outputs must be [N, L, C], got {probe.GetOutputShape(i)}.", nameof(model));
                    if (s[2] == 8 && _locationsOutput < 0) _locationsOutput = i;
                    else _probabilitiesOutput = i;
                }
                if (_locationsOutput < 0 || _probabilitiesOutput < 0)
                    throw new ArgumentException("Table structure needs an [N, L, 8] cell-location output.", nameof(model));
                int classes = probe.GetOutputShape(_probabilitiesOutput).Dimensions[2];
                if (classes != _vocabulary.Length)
                    throw new ArgumentException($"The model predicts {classes} structure tokens, the dictionary gives {_vocabulary.Length} (with sos / eos).", nameof(dictionary));
            }
            _pool = new OcrSessionPool(_compiled, _options.Backend, _options.MaxPooledSessions);
        }
        catch
        {
            _compiled?.Dispose();
            if (ownsModel) model.Dispose();
            throw;
        }
    }

    private static string[] ReadDictionary(Stream dictionary)
    {
        if (dictionary is null) throw new ArgumentNullException(nameof(dictionary));
        using StreamReader reader = new(dictionary, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true, bufferSize: 4096, leaveOpen: true);
        List<string> tokens = [];
        while (reader.ReadLine() is { } line)
            tokens.Add(line);
        // a trailing newline is not a token
        while (tokens.Count > 0 && tokens[tokens.Count - 1].Length == 0) tokens.RemoveAt(tokens.Count - 1);
        return [.. tokens];
    }

    /// <summary>Decoder vocabulary in output index order (<c>sos</c>, the dictionary tokens, <c>eos</c>).</summary>
    public IReadOnlyList<string> Vocabulary => _vocabulary;

    /// <summary>
    /// Recognizes the structure of a table image (a table crop: the whole image is taken as the table).
    /// <paramref name="stride"/> 0 means tightly packed rows. Cell boxes are in source-image pixels.
    /// </summary>
    public PaddleOcrTableStructure Recognize(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrTableStructureRecognizer));
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        stride = ImagePixels.ResolveStride(width, stride, format);
        if ((long)width * height > _options.MaxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        IOcrSession session = _pool.Rent();
        try
        {
            session.Reshape([1, 3, Size, Size]);
            Span<float> input = session.InputData;
            PPOCRPreprocessV3.TableStructure(source, width, height, stride, format, input, session.InputIsNhwc);
            session.RunInternal(input);
            int[] probShape = session.GetOutputShape(_probabilitiesOutput).Dimensions;
            int[] locShape = session.GetOutputShape(_locationsOutput).Dimensions;
            int steps = probShape[1];
            if (locShape[1] != steps || probShape[2] != _vocabulary.Length)
                throw new InvalidDataException($"Table structure outputs disagree: {session.GetOutputShape(_locationsOutput)} / {session.GetOutputShape(_probabilitiesOutput)}.");
            ReadOnlySpan<float> locations = session.GetOutput(_locationsOutput);
            ReadOnlySpan<float> probabilities = session.GetOutput(_probabilitiesOutput);
            return TableStructurePostprocess.Decode(locations, probabilities, steps, _vocabulary, width, height);
        }
        finally
        {
            _pool.Return(session);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _pool.Dispose();
        _compiled.Dispose();
        if (_ownsModel) _compiled.Model.Dispose();
    }
}
