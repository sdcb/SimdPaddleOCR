using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Seal (stamp) text detector for PP-OCRv4_mobile_seal_det (<c>Sdcb.SimdPaddleOCR.Models.SealDetection</c>):
/// a DB detector whose regions are polygons, so the curved text around a round or oval stamp comes out as
/// one outline per arc. <see cref="PaddleOcrSealRecognition"/> straightens and reads them. Standalone
/// stage, not part of <see cref="PaddleOcrAll"/>:
/// <code>
/// using var detector = new PaddleOcrSealDetector(SealDetectionModel.OpenRead());
/// PaddleOcrSealRegion[] regions = detector.Detect(bgr, width, height);
/// </code>
/// Feed it the stamp itself (e.g. a <c>seal</c> region from layout analysis) rather than a whole page.
/// Thread-safe: one shared compiled model, pooled per-call sessions.
/// </summary>
public sealed class PaddleOcrSealDetector : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly OcrSessionPool _pool;
    private readonly PaddleOcrSealDetectorOptions _options;
    private readonly bool _ownsModel;
    private readonly int _threads;
    private bool _disposed;

    /// <summary>Uses a loaded seal detection model; the caller owns <paramref name="model"/>.</summary>
    public PaddleOcrSealDetector(Model model, PaddleOcrSealDetectorOptions? options = null)
        : this(model, options, ownsModel: false)
    {
    }

    /// <summary>
    /// Loads the model from the current position of <paramref name="model"/> (read forward once, e.g.
    /// <c>SealDetectionModel.OpenRead()</c>). The caller still disposes the stream.
    /// </summary>
    public PaddleOcrSealDetector(Stream model, PaddleOcrSealDetectorOptions? options = null)
        : this(Model.Load(model ?? throw new ArgumentNullException(nameof(model))), options, ownsModel: true)
    {
    }

    private PaddleOcrSealDetector(Model model, PaddleOcrSealDetectorOptions? options, bool ownsModel)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        _options = options ?? new PaddleOcrSealDetectorOptions();
        _ownsModel = ownsModel;
        try
        {
            if (_options.IntraOpThreads is < 0 or > 16 || _options.MaxPooledSessions < 0 || _options.MaxImagePixels < 1 ||
                _options.LimitSideLength < 32 || _options.MaxSideLimit < _options.LimitSideLength ||
                !(_options.Threshold is > 0 and < 1) || !(_options.BoxThreshold is >= 0 and <= 1) || !(_options.UnclipRatio >= 0))
                throw new ArgumentOutOfRangeException(nameof(options));
            _threads = _options.IntraOpThreads == 0 ? Math.Min(Environment.ProcessorCount, 4) : _options.IntraOpThreads;
            // TODO(fp32): the seal model's neck reaches activations in the thousands; fp16 GPU storage
            // (Vulkan fp16 / Metal) moves the probability map by up to ~0.5 at a few border pixels.
            // Request fp32 storage here once SimdOnnx exposes a per-model switch.
            _compiled = new CompiledModel(model, _threads, releaseInput: true);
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
    /// Detects seal text regions; polygons are in source-image pixels. <paramref name="stride"/> 0 means
    /// tightly packed rows.
    /// </summary>
    public PaddleOcrSealRegion[] Detect(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrSealDetector));
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        stride = ImagePixels.ResolveStride(width, stride, format);
        if ((long)width * height > _options.MaxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        if (source.Length < (long)stride * (height - 1) + (long)width * ImagePixels.BytesPerPixel(format))
            throw new ArgumentException("Source buffer is too small.", nameof(source));

        (int rw, int rh) = SealPostprocess.ComputeSize(width, height, _options.LimitSideLength, _options.MaxSideLimit);
        IOcrSession session = _pool.Rent();
        try
        {
            session.Reshape([1, 3, rh, rw]);
            PPOCRPreprocessV3.SealDetection(source, width, height, stride, format, rw, rh,
                session.InputData, session.InputIsNhwc, _threads);
            ReadOnlySpan<float> map = session.RunInternal(session.InputData);
            int[] dims = session.OutputShape.Dimensions;
            int mapH = dims[^2], mapW = dims[^1];
            if (map.Length < (long)mapW * mapH) throw new InvalidDataException("Unexpected seal detection output.");
            return SealPostprocess.Run(map, mapW, mapH, width, height,
                _options.Threshold, _options.BoxThreshold, _options.UnclipRatio);
        }
        finally
        {
            _pool.Return(session);
        }
    }

    /// <summary>
    /// Cuts one detected region out of the source image as an upright text-line image (BGR24, tightly
    /// packed): a rotated rectangle when the outline is nearly rectangular, otherwise the curved text
    /// unrolled segment by segment (PaddleX <c>AutoRectifier</c>).
    /// </summary>
    public static byte[] Rectify(ReadOnlySpan<byte> source, int width, int height, PaddleOcrSealRegion region,
        out int lineWidth, out int lineHeight, int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        if (region is null) throw new ArgumentNullException(nameof(region));
        stride = ImagePixels.ResolveStride(width, stride, format);
        return SealRectifier.Crop(source, width, height, stride, format, region.Polygon, out lineWidth, out lineHeight);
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
