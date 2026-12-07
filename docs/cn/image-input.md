# 图片输入

**中文** | [English](../en/image-input.md)

核心 API 接收交错像素内存，不负责图片解码，因此不会强制引入 SimdCodecs、SkiaSharp 或 OpenCvSharp。

- 像素格式：默认 `ImagePixelFormat.Bgr24`，也可直接传 `Rgb24` / `Bgra32` / `Rgba32`。其它布局在 resize / crop 里就地 swizzle，不会先转成一张中间 BGR 图。
- `stride`：每行字节数；`0` 表示紧密排列（`width *` 每像素字节数）。
- 整段 `Run` 期间不要释放、Unlock 或 Dispose 源图。

下面的例子都假设已经加载好 `ocr`：

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default);
```

## SimdCodecs（推荐）

纯托管图片解码（JPEG / PNG / WebP / BMP / GIF / TIFF 等），无原生依赖。需要 `Sdcb.SimdCodecs` 2.0 及以上。

```csharp
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;

byte[] data = await File.ReadAllBytesAsync("sample.jpg");
using PixelBuffer image = ImageCodecs.Decode(data, PixelFormat.Bgr24, new DecodeOptions { ApplyOrientation = true });
PaddleOcrResult result = ocr.Run(image.Pixels, image.Width, image.Height, image.Stride);
```

`ImageCodecs.Decode` 一次调用直接解码成紧密排列的 BGR24（`PixelBuffer.Stride` 即行字节数），无需额外转换或拷贝。`ApplyOrientation = true` 会按 EXIF 方向旋转像素，手机照片无需再手动处理。文件不是可解码格式时抛 `NotSupportedException`，文件损坏时抛带具体原因的 `InvalidDataException`。

## SkiaSharp

```csharp
using SkiaSharp;

SKBitmap bitmap = SKBitmap.Decode("sample.jpg")
    ?? throw new InvalidDataException("无法读取图片");
if (bitmap.ColorType != SKColorType.Bgra8888)
    bitmap = bitmap.Copy(SKColorType.Bgra8888)
        ?? throw new InvalidDataException("无法转换到 BGRA");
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
if (image.Empty()) throw new InvalidDataException("无法读取图片");
int stride = (int)image.Step();
unsafe
{
    PaddleOcrResult result = ocr.Run(new ReadOnlySpan<byte>((byte*)image.Data, stride * image.Height),
        image.Width, image.Height, stride, ImagePixelFormat.Bgr24);
}
```

## System.Drawing（Bitmap）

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
