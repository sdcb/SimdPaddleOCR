using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Table structure recognition for SLANet_plus (<c>Sdcb.SimdPaddleOCR.Models.TableStructure</c>): reads a
/// table crop and returns its HTML structure tokens (rows, cells, row / column spans) and one box per
/// cell. Fill the cells with text with <see cref="PaddleOcrTableRecognition"/>.Merge. Standalone stage,
/// not part of <see cref="PaddleOcrAll"/>:
/// <code>
/// using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());
/// PaddleOcrTableStructure s = structure.Recognize(bgr, width, height);
/// string html = PaddleOcrTableRecognition.Merge(s, ocr.Run(bgr, width, height).Lines);
/// </code>
/// Preprocessing and decoding follow PaddleX 3.7 (<c>ResizeTableImage</c> 488, ImageNet mean / std,
/// zero padding to 488 x 488, <c>TableLabelDecode</c>). The decoder is an ONNX <c>Loop</c> that stops at
/// the end token, so the number of steps depends on the table. Thread-safe: one shared compiled model,
/// pooled per-call sessions.
/// </summary>
public sealed class PaddleOcrTableStructureRecognizer : IDisposable
{
    private const int Size = TableStructurePostprocess.InputSize;

    private readonly ModelHost _host;
    private readonly string[] _vocabulary;
    private readonly int _locationsOutput, _probabilitiesOutput;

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
        PaddleOcrTableStructureRecognizerOptions o = options ?? new PaddleOcrTableStructureRecognizerOptions();
        string[] vocabulary = [];
        int locations = -1, probabilities = -1;
        _host = new ModelHost(nameof(PaddleOcrTableStructureRecognizer), model, ownsModel, o, threads =>
        {
            if (dictionary is null) throw new ArgumentNullException(nameof(dictionary));
            if (dictionary.Count == 0) throw new ArgumentException("The structure dictionary is empty.", nameof(dictionary));
            vocabulary = TableStructurePostprocess.BuildVocabulary(dictionary, o.MergeNoSpanStructure);
            return new CompiledModel(model, threads, releaseInput: true);
        }, compiled =>
        {
            using IOcrSession probe = ModelHost.Probe(compiled);
            probe.Reshape([1, 3, Size, Size]);
            if (probe.OutputCount != 2)
                throw new ArgumentException("Table structure needs a model with two outputs (cell locations, structure probabilities).", nameof(model));
            for (int i = 0; i < 2; i++)
            {
                int[] s = probe.GetOutputShape(i).Dimensions;
                if (s.Length != 3) throw new ArgumentException($"Table structure outputs must be [N, L, C], got {probe.GetOutputShape(i)}.", nameof(model));
                if (s[2] == 8 && locations < 0) locations = i;
                else probabilities = i;
            }
            if (locations < 0 || probabilities < 0)
                throw new ArgumentException("Table structure needs an [N, L, 8] cell-location output.", nameof(model));
            int classes = probe.GetOutputShape(probabilities).Dimensions[2];
            if (classes != vocabulary.Length)
                throw new ArgumentException($"The model predicts {classes} structure tokens, the dictionary gives {vocabulary.Length} (with sos / eos).", nameof(dictionary));
        });
        (_vocabulary, _locationsOutput, _probabilitiesOutput) = (vocabulary, locations, probabilities);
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
    /// <paramref name="stride"/> 0 means tightly packed rows. Cell boxes are in pixels of this image.
    /// </summary>
    public PaddleOcrTableStructure Recognize(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        stride = _host.ValidateSource(source, width, height, stride, format);
        IOcrSession session = _host.Rent();
        try
        {
            session.Reshape([1, 3, Size, Size]);
            Span<float> input = session.InputData;
            PPOCRPreprocessDocument.TableStructure(source, width, height, stride, format, input, session.InputIsNhwc);
            session.RunInternal(input);
            int[] probShape = session.GetOutputShape(_probabilitiesOutput).Dimensions;
            int[] locShape = session.GetOutputShape(_locationsOutput).Dimensions;
            int steps = probShape[1];
            if (locShape[1] != steps || locShape[2] != 8 || probShape[2] != _vocabulary.Length)
                throw new InvalidDataException($"Table structure outputs disagree: {session.GetOutputShape(_locationsOutput)} / {session.GetOutputShape(_probabilitiesOutput)}.");
            ReadOnlySpan<float> locations = session.GetOutput(_locationsOutput);
            ReadOnlySpan<float> probabilities = session.GetOutput(_probabilitiesOutput);
            return TableStructurePostprocess.Decode(locations, probabilities, steps, _vocabulary, width, height);
        }
        finally
        {
            _host.Pool.Return(session);
        }
    }

    /// <summary>Releases the compiled model and pooled sessions (and the model when this instance loaded it).</summary>
    public void Dispose() => _host.Dispose();
}
