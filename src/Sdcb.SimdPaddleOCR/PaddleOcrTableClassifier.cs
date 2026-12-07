using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Wired (ruled) / wireless (borderless) table classifier for PP-LCNet_x1_0_table_cls
/// (<c>Sdcb.SimdPaddleOCR.Models.TableClassification</c>). Feed it a table crop, e.g. a <c>table</c>
/// region from layout analysis (see <see cref="PaddleOcrLayoutRegion.SourceOffset"/>). Standalone stage, not part of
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
    private readonly ModelHost _host;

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
        _host = new ModelHost(nameof(PaddleOcrTableClassifier), model, ownsModel, options ?? new PaddleOcrTableClassifierOptions(),
            // fp32 GPU activations: this PP-LCNet amplifies fp16 storage rounding ~1.4x per layer (1e-3 after the
            // stem, ~40% at the head on Adreno 750 and RTX 3080 Ti alike), which moves the score by up to 0.04;
            // fp32 storage is exact and costs ~0.2-0.4 ms per image
            threads => new CompiledModel(model, [1, 3, Size, Size], threads, exactStorage: true),
            compiled =>
            {
                using IOcrSession probe = ModelHost.Probe(compiled);
                probe.Reshape([1, 3, Size, Size]);
                if (probe.OutputShape.ElementCount != 2)
                    throw new ArgumentException("Table classification needs a model with two output classes (wired, wireless).", nameof(model));
            });
    }

    /// <summary>
    /// Classifies a table image. <paramref name="stride"/> 0 means tightly packed rows. Equal scores keep
    /// <see cref="PaddleOcrTableType.Wired"/> (the usual argmax).
    /// </summary>
    public PaddleOcrTableClassification Classify(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        stride = _host.ValidateSource(source, width, height, stride, format);
        IOcrSession session = _host.Rent();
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
            _host.Pool.Return(session);
        }
    }

    /// <summary>Releases the compiled model and pooled sessions (and the model when this instance loaded it).</summary>
    public void Dispose() => _host.Dispose();
}
