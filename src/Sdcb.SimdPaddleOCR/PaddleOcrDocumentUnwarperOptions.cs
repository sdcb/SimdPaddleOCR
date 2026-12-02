namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Options for <see cref="PaddleOcrDocumentUnwarper"/>. UVDoc runs on the full-resolution image (its
/// output has the input's size), so memory grows with the pixel count;
/// <see cref="PaddleOcrModelOptions.MaxImagePixels"/> defaults to 16 megapixels here.
/// </summary>
public sealed class PaddleOcrDocumentUnwarperOptions : PaddleOcrModelOptions
{
    /// <summary>Default options (16-megapixel limit).</summary>
    public PaddleOcrDocumentUnwarperOptions()
    {
        MaxImagePixels = 16_000_000;
    }
}
