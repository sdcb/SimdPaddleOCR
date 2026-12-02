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
    private readonly ModelHost _host;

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
        _host = new ModelHost(nameof(PaddleOcrDocumentUnwarper), model, ownsModel, options ?? new PaddleOcrDocumentUnwarperOptions(),
            threads => new CompiledModel(model, threads, releaseInput: true));
    }

    /// <summary>Unwarps the page into a new tightly packed buffer of the same size and pixel format.</summary>
    public byte[] Unwarp(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        _host.ValidateSource(source, width, height, stride, format);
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
        stride = _host.ValidateSource(source, width, height, stride, format);
        destinationStride = ImagePixels.ValidateSource(destination, width, height, destinationStride, format, nameof(destination));

        IOcrSession session = _host.Rent();
        try
        {
            session.Reshape([1, 3, height, width]);
            PPOCRPreprocessDocument.Unwarp(source, width, height, stride, format, session.InputData, session.InputIsNhwc, _host.Threads);
            ReadOnlySpan<float> image = session.RunInternal(session.InputData);
            int[] dims = session.OutputShape.Dimensions;
            if (dims.Length != 4 || dims[1] != 3 || dims[2] != height || dims[3] != width)
                throw new InvalidDataException($"Unexpected unwarping output [{string.Join(",", dims)}].");
            PPOCRPreprocessDocument.UnwarpOutput(image, nhwc: false, width, height, destination, destinationStride, format);
        }
        finally
        {
            _host.Pool.Return(session);
        }
    }

    /// <summary>Releases the compiled model and pooled sessions (and the model when this instance loaded it).</summary>
    public void Dispose() => _host.Dispose();
}
