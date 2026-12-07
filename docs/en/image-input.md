# Image input

[中文](../cn/image-input.md) | **English**

The core API takes interleaved pixels and does not decode images, so SimdCodecs, SkiaSharp, or OpenCvSharp are not required.

- Pixel format: `ImagePixelFormat.Bgr24` by default; `Rgb24` / `Bgra32` / `Rgba32` are accepted as they are. Other layouts are swizzled in place during resize / crop, never converted into an intermediate BGR image.
- `stride`: bytes per row; `0` means tightly packed (`width *` bytes per pixel).
- Do not release, unlock, or dispose the source until `Run` returns.

The samples below assume `ocr` is already loaded:

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default);
```

## SimdCodecs (recommended)

Pure managed image decoding (JPEG / PNG / WebP / BMP / GIF / TIFF and more), no native dependencies. Needs `Sdcb.SimdCodecs` 2.0 or later.

```csharp
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;

byte[] data = await File.ReadAllBytesAsync("sample.jpg");
using PixelBuffer image = ImageCodecs.Decode(data, PixelFormat.Bgr24, new DecodeOptions { ApplyOrientation = true });
PaddleOcrResult result = ocr.Run(image.Pixels, image.Width, image.Height, image.Stride);
```

`ImageCodecs.Decode` decodes straight to tightly packed BGR24 in one call (`PixelBuffer.Stride` is the row size in bytes), with no extra conversion or copy. `ApplyOrientation = true` rotates the pixels by the EXIF orientation, so phone photos need no manual handling. It throws `NotSupportedException` when the format cannot be decoded and `InvalidDataException`, with the codec's specific reason, when the file is corrupt.

## SkiaSharp

```csharp
using SkiaSharp;

SKBitmap bitmap = SKBitmap.Decode("sample.jpg")
    ?? throw new InvalidDataException("Failed to read image");
if (bitmap.ColorType != SKColorType.Bgra8888)
    bitmap = bitmap.Copy(SKColorType.Bgra8888)
        ?? throw new InvalidDataException("Failed to convert to BGRA");
int stride = bitmap.RowBytes;
unsafe
{
    PaddleOcrResult result = ocr.Run(new ReadOnlySpan<byte>((byte*)bitmap.GetPixels(), stride * bitmap.Height),
        bitmap.Width, bitmap.Height, stride, ImagePixelFormat.Bgra32);
}
```

## OpenCvSharp5

```csharp
using OpenCvSharp;

using Mat image = Cv2.ImRead("sample.jpg", ImreadModes.Color);
if (image.Empty()) throw new InvalidDataException("Failed to read image");
int stride = (int)image.Step();
unsafe
{
    PaddleOcrResult result = ocr.Run(new ReadOnlySpan<byte>((byte*)image.Data, stride * image.Height),
        image.Width, image.Height, stride, ImagePixelFormat.Bgr24);
}
```

## System.Drawing (Bitmap)

```csharp
using System.Drawing;
using System.Drawing.Imaging;

using Bitmap bitmap = new("sample.jpg");
Rectangle rectangle = new(0, 0, bitmap.Width, bitmap.Height);
BitmapData data = bitmap.LockBits(rectangle, ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
try
{
    unsafe
    {
        PaddleOcrResult result = ocr.Run(new ReadOnlySpan<byte>((byte*)data.Scan0, data.Stride * bitmap.Height),
            bitmap.Width, bitmap.Height, data.Stride, ImagePixelFormat.Bgra32);
    }
}
finally
{
    bitmap.UnlockBits(data);
}
```
