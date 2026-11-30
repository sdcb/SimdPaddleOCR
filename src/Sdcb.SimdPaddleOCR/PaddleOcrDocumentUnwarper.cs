using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Document unwarping (dewarping) for UVDoc (<c>Sdcb.SimdPaddleOCR.Models.DocumentUnwarping</c>): flattens a
/// photographed page that is curved, creased or seen in perspective. The output has the input's size.
/// With page orientation it forms the phone-capture preprocessing (orientation, then unwarping, then OCR);
/// a standalone stage, not part of <see cref="PaddleOcrAll"/>:
/// <code>
/// using var unwarper = new PaddleOcrDocumentUnwarper(DocumentUnwarpingModel.OpenRead());
/// byte[] flat = unwarper.Unwarp(bgr, width, height);   // same size and pixel format, tightly packed
/// PaddleOcrResult r = ocr.Run(flat, width, height);
/// </code>
/// Thread-safe: one shared compiled model, pooled per-call sessions (one plan per image size).
/// </summary>
public sealed class PaddleOcrDocumentUnwarper : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly OcrSessionPool _pool;
    private readonly PaddleOcrDocumentUnwarperOptions _options;
    private readonly bool _ownsModel;
    private readonly int _threads;
    private bool _disposed;

    /// <summary>Uses a loaded UVDoc model; the caller owns <paramref name="model"/>.</summary>
    public PaddleOcrDocumentUnwarper(Model model, PaddleOcrDocumentUnwarperOptions? options = null)
        : this(model, options, ownsModel: false)
    {
    }

    /// <summary>
    /// Loads the model from the current position of <paramref name="model"/> (read forward once, e.g.
    /// <c>DocumentUnwarpingModel.OpenRead()</c>). The caller still disposes the stream.
    /// </summary>
    public PaddleOcrDocumentUnwarper(Stream model, PaddleOcrDocumentUnwarperOptions? options = null)
        : this(Model.Load(model ?? throw new ArgumentNullException(nameof(model))), options, ownsModel: true)
    {
    }

    private PaddleOcrDocumentUnwarper(Model model, PaddleOcrDocumentUnwarperOptions? options, bool ownsModel)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        _options = options ?? new PaddleOcrDocumentUnwarperOptions();
        _ownsModel = ownsModel;
        try
        {
            if (_options.IntraOpThreads is < 0 or > 16 || _options.MaxPooledSessions < 0 || _options.MaxImagePixels < 1)
                throw new ArgumentOutOfRangeException(nameof(options));
            _threads = _options.IntraOpThreads == 0 ? Math.Min(Environment.ProcessorCount, 4) : _options.IntraOpThreads;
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

    /// <summary>Unwarps the page into a new tightly packed buffer of the same size and pixel format.</summary>
    public byte[] Unwarp(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        byte[] destination = new byte[checked((long)width * height * ImagePixels.BytesPerPixel(format))];
        Unwarp(source, width, height, stride, format, destination);
        return destination;
    }

    /// <summary>
    /// Unwarps the page into <paramref name="destination"/> (same size and pixel format as the source;
    /// <paramref name="destinationStride"/> 0 means tightly packed). Source and destination must not overlap.
    /// </summary>
    public void Unwarp(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        Span<byte> destination, int destinationStride = 0)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrDocumentUnwarper));
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        stride = ImagePixels.ResolveStride(width, stride, format);
        destinationStride = ImagePixels.ResolveStride(width, destinationStride, format);
        if ((long)width * height > _options.MaxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        long rowBytes = (long)width * ImagePixels.BytesPerPixel(format);
        if (source.Length < (long)stride * (height - 1) + rowBytes)
            throw new ArgumentException("Source buffer is too small.", nameof(source));
        if (destination.Length < (long)destinationStride * (height - 1) + rowBytes)
            throw new ArgumentException("Destination buffer is too small.", nameof(destination));

        IOcrSession session = _pool.Rent();
        try
        {
            session.Reshape([1, 3, height, width]);
            PPOCRPreprocessV3.Unwarp(source, width, height, stride, format, session.InputData, session.InputIsNhwc, _threads);
            ReadOnlySpan<float> image = session.RunInternal(session.InputData);
            int[] dims = session.OutputShape.Dimensions;
            if (dims.Length != 4 || dims[1] != 3 || dims[2] != height || dims[3] != width)
                throw new InvalidDataException($"Unexpected unwarping output [{string.Join(",", dims)}].");
            PPOCRPreprocessV3.UnwarpOutput(image, nhwc: false, width, height, destination, destinationStride, format);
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
