using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Four-way whole-page orientation classifier (0 / 90 / 180 / 270 degrees clockwise) for
/// PP-LCNet_x1_0_doc_ori, run before OCR. It is a standalone stage, not part of
/// <see cref="PaddleOcrAll"/>:
/// <code>
/// var o = classifier.Classify(pixels, width, height);
/// (int w, int h) = PaddleOcrDocumentRotation.RotatedSize(width, height, o.OrientationDegrees);
/// byte[] upright = new byte[w * h * 3];
/// PaddleOcrDocumentRotation.Rotate(pixels, width, height, 0, ImagePixelFormat.Bgr24, o.OrientationDegrees, upright);
/// PaddleOcrResult r = ocr.Run(upright, w, h);
/// // optional: lines back in source-image coordinates
/// var lines = r.Lines.Select(l => PaddleOcrDocumentRotation.ToSource(l, width, height, o.OrientationDegrees));
/// </code>
/// Thread-safe: one shared <see cref="CompiledModel"/>, pooled per-call sessions.
/// </summary>
public sealed class PaddleOcrDocumentOrientationClassifier : IDisposable
{
    private const int Size = PPOCRPreprocess.DocumentOrientationSize;
    private readonly ModelHost _host;

    /// <summary>Uses a loaded four-class model; the caller owns <paramref name="model"/>.</summary>
    public PaddleOcrDocumentOrientationClassifier(Model model, PaddleOcrDocumentOrientationOptions? options = null)
        : this(model, options, ownsModel: false)
    {
    }

    /// <summary>
    /// Loads the model from the current position of <paramref name="model"/> (read forward once, e.g.
    /// <c>DocumentOrientationModel.OpenRead()</c>). The caller still disposes the stream.
    /// </summary>
    public PaddleOcrDocumentOrientationClassifier(Stream model, PaddleOcrDocumentOrientationOptions? options = null)
        : this(Model.Load(model ?? throw new ArgumentNullException(nameof(model))), options, ownsModel: true)
    {
    }

    private PaddleOcrDocumentOrientationClassifier(Model model, PaddleOcrDocumentOrientationOptions? options, bool ownsModel)
    {
        PaddleOcrDocumentOrientationOptions o = options ?? new PaddleOcrDocumentOrientationOptions();
        _host = new ModelHost(nameof(PaddleOcrDocumentOrientationClassifier), model, ownsModel,
            o.Backend, o.IntraOpThreads, o.MaxPooledSessions, o.MaxImagePixels,
            threads => new CompiledModel(model, [1, 3, Size, Size], threads),
            compiled =>
            {
                // the two-class text-line model (0 / 180) cannot correct a page; reject it up front
                using IOcrSession probe = ModelHost.Probe(compiled);
                probe.Reshape([1, 3, Size, Size]);
                if (probe.OutputShape.ElementCount != 4)
                    throw new ArgumentException("Document orientation needs a model with four output classes (0, 90, 180, 270).", nameof(model));
            });
    }

    /// <summary>
    /// Classifies the page orientation. <paramref name="stride"/> 0 means tightly packed rows.
    /// Equal scores keep the lower class (the usual argmax).
    /// </summary>
    public PaddleOcrDocumentOrientationResult Classify(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        stride = _host.ValidateSource(source, width, height, stride, format);
        IOcrSession session = _host.Rent();
        try
        {
            session.Reshape([1, 3, Size, Size]);
            bool profile = PipelineProfiler.Enabled;
            long started = profile ? PipelineProfiler.Now() : 0;
            PPOCRPreprocess.DocumentOrientation(source, width, height, stride, session.InputData, session.InputIsNhwc, format);
            if (profile) PipelineProfiler.Add(PipelineProfiler.DocumentPreprocess, started);
            started = profile ? PipelineProfiler.Now() : 0;
            ReadOnlySpan<float> scores = session.RunInternal(session.InputData);
            if (profile) PipelineProfiler.Add(PipelineProfiler.DocumentGraph, started);
            if (scores.Length != 4) throw new InvalidDataException("Expected four document orientation scores.");
            int label = 0;
            for (int i = 0; i < 4; i++)
            {
                if (!MathCompat.IsFinite(scores[i])) throw new InvalidDataException("Document orientation score is not finite.");
                if (scores[i] > scores[label]) label = i;
            }
            return new PaddleOcrDocumentOrientationResult((uint)label, scores[label]);
        }
        finally
        {
            _host.Pool.Return(session);
        }
    }

    /// <summary>Releases the compiled model and pooled sessions (and the model when this instance loaded it).</summary>
    public void Dispose() => _host.Dispose();
}
