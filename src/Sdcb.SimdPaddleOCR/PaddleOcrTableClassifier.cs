using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Wired (ruled) / wireless (borderless) table classifier for PP-LCNet_x1_0_table_cls
/// (<c>Sdcb.SimdPaddleOCR.Models.TableClassification</c>). Feed it a table crop, e.g. a <c>table</c>
/// region from layout analysis; the result picks the table structure path. Standalone stage, not part of
/// <see cref="PaddleOcrAll"/>:
/// <code>
/// using var classifier = new PaddleOcrTableClassifier(TableClassificationModel.OpenRead());
/// PaddleOcrTableClassification c = classifier.Classify(bgr, width, height);
/// </code>
/// Preprocessing is the same as the page orientation model's (short side to 256, center crop 224,
/// ImageNet mean / std on RGB). Thread-safe: one shared compiled model, pooled per-call sessions.
/// </summary>
public sealed class PaddleOcrTableClassifier : IDisposable
{
    private const int Size = PPOCRPreprocess.DocumentOrientationSize;
    private readonly CompiledModel _compiled;
    private readonly OcrSessionPool _pool;
    private readonly PaddleOcrTableClassifierOptions _options;
    private readonly bool _ownsModel;
    private bool _disposed;

    /// <summary>Uses a loaded two-class model; the caller owns <paramref name="model"/>.</summary>
    public PaddleOcrTableClassifier(Model model, PaddleOcrTableClassifierOptions? options = null)
        : this(model, options, ownsModel: false)
    {
    }

    /// <summary>
    /// Loads the model from the current position of <paramref name="model"/> (read forward once, e.g.
    /// <c>TableClassificationModel.OpenRead()</c>). The caller still disposes the stream.
    /// </summary>
    public PaddleOcrTableClassifier(Stream model, PaddleOcrTableClassifierOptions? options = null)
        : this(Model.Load(model ?? throw new ArgumentNullException(nameof(model))), options, ownsModel: true)
    {
    }

    private PaddleOcrTableClassifier(Model model, PaddleOcrTableClassifierOptions? options, bool ownsModel)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        _options = options ?? new PaddleOcrTableClassifierOptions();
        _ownsModel = ownsModel;
        try
        {
            if (_options.IntraOpThreads is < 0 or > 16 || _options.MaxPooledSessions < 0 || _options.MaxImagePixels < 1)
                throw new ArgumentOutOfRangeException(nameof(options));
            int threads = _options.IntraOpThreads == 0 ? Math.Min(Environment.ProcessorCount, 4) : _options.IntraOpThreads;
            _compiled = new CompiledModel(model, [1, 3, Size, Size], threads);
            using (IOcrSession probe = OcrSessionFactory.Create(_compiled, OcrBackend.Cpu))
            {
                probe.Reshape([1, 3, Size, Size]);
                if (probe.OutputShape.ElementCount != 2)
                    throw new ArgumentException("Table classification needs a model with two output classes (wired, wireless).", nameof(model));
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

    /// <summary>
    /// Classifies a table image. <paramref name="stride"/> 0 means tightly packed rows. Equal scores keep
    /// <see cref="PaddleOcrTableType.Wired"/> (the usual argmax).
    /// </summary>
    public PaddleOcrTableClassification Classify(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrTableClassifier));
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        stride = ImagePixels.ResolveStride(width, stride, format);
        if ((long)width * height > _options.MaxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        IOcrSession session = _pool.Rent();
        try
        {
            session.Reshape([1, 3, Size, Size]);
            PPOCRPreprocess.DocumentOrientation(source, width, height, stride, session.InputData, session.InputIsNhwc, format);
            ReadOnlySpan<float> scores = session.RunInternal(session.InputData);
            if (scores.Length != 2) throw new InvalidDataException("Expected two table classification scores.");
            if (!MathCompat.IsFinite(scores[0]) || !MathCompat.IsFinite(scores[1]))
                throw new InvalidDataException("Table classification score is not finite.");
            int label = scores[1] > scores[0] ? 1 : 0;
            return new PaddleOcrTableClassification((PaddleOcrTableType)label, scores[label]);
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
