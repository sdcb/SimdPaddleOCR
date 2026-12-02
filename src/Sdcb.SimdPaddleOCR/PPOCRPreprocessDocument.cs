using Sdcb.SimdOnnx.Imaging;
using Sdcb.SimdPaddleOCR.Kernels;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// PaddleX 3.7 preprocessing of the 3.0 models. Normalizations are evaluated the way PaddleX does in
/// float32: <c>v * (float)(scale / std) + (float)(-mean / std)</c>.
/// </summary>
internal static class PPOCRPreprocessDocument
{
    private static readonly double[] ImageNetMean = [0.485, 0.456, 0.406], ImageNetStd = [0.229, 0.224, 0.225];

    /// <summary>ImageNet mean / std applied in B, G, R tensor order (PaddleX NormalizeImage on a BGR image).</summary>
    internal static readonly PixelNormalization ImageNetBgr = PixelNormalization.FromFunction(
        (c, value) => value * (float)(1.0 / 255 / ImageNetStd[c]) + (float)(-ImageNetMean[c] / ImageNetStd[c]),
        ChannelOrder.Bgr);

    /// <summary><c>v / 255</c> as PaddleX <c>Normalize(scale=1/255, mean=0, std=1)</c> computes it.</summary>
    internal static float Unit(byte value) => value * (float)(1.0 / 255) + -0.0f;

    internal static readonly PixelNormalization UnitBgr = PixelNormalization.FromFunction((_, v) => Unit((byte)v), ChannelOrder.Bgr);

    // ---------------------------------------------------------------- PP-DocLayoutV3
    internal const int LayoutSize = 800;

    /// <summary>
    /// PP-DocLayoutV3: RGB, <c>cv2.resize</c> to 800 x 800 with INTER_CUBIC (no aspect ratio), <c>/255</c>,
    /// NCHW.
    /// </summary>
    internal static void Layout(ReadOnlySpan<byte> source, int width, int height, int stride,
        ImagePixelFormat format, Span<float> output, bool nhwc, int threads = 1)
    {
        const int size = LayoutSize, plane = size * size;
        if (output.Length != 3 * plane) throw new ArgumentException("Invalid layout input size.", nameof(output));
        byte[] rgb = new byte[plane * 3];
        ResizeCubic.Resize(source, width, height, stride, format, size, size, rgb, rgb: true, threads);
        if (nhwc)
            for (int i = 0; i < rgb.Length; i++) output[i] = Unit(rgb[i]);
        else
            for (int i = 0; i < plane; i++)
            {
                output[i] = Unit(rgb[i * 3]);
                output[plane + i] = Unit(rgb[i * 3 + 1]);
                output[2 * plane + i] = Unit(rgb[i * 3 + 2]);
            }
    }

    /// <summary>The layout model's <c>scale_factor</c> input: <c>[800 / h, 800 / w]</c>.</summary>
    internal static (float ScaleY, float ScaleX) LayoutScale(int width, int height) =>
        ((float)((double)LayoutSize / height), (float)((double)LayoutSize / width));

    // ---------------------------------------------------------------- SLANet_plus
    /// <summary>
    /// SLANet_plus: <c>ResizeByLong(488)</c> (INTER_LINEAR, sizes rounded half-to-even), ImageNet mean / std
    /// on BGR, zero padding at the bottom / right to 488 x 488. Returns the resized size.
    /// </summary>
    internal static (int Width, int Height) TableStructure(ReadOnlySpan<byte> source, int width, int height, int stride,
        ImagePixelFormat format, Span<float> output, bool nhwc)
    {
        const int size = TableStructurePostprocess.InputSize, plane = size * size;
        if (output.Length != 3 * plane) throw new ArgumentException("Invalid table structure input size.", nameof(output));
        double scale = (double)size / Math.Max(width, height);
        int rw = Math.Max(1, (int)Math.Round(width * scale, MidpointRounding.ToEven));
        int rh = Math.Max(1, (int)Math.Round(height * scale, MidpointRounding.ToEven));
        rw = Math.Min(rw, size); rh = Math.Min(rh, size);
        output.Clear();
        if (nhwc)
        {
            // rows are contiguous in NHWC: resize straight into the padded tensor
            ImageTensor.ResizeLinear(source, width, height, stride, (PixelFormat)format, rw, rh,
                output, TensorLayout.Nhwc, ImageNetBgr, tensorWidth: size);
        }
        else
        {
            float[] tmp = new float[3 * rh * size];
            ImageTensor.ResizeLinear(source, width, height, stride, (PixelFormat)format, rw, rh,
                tmp, TensorLayout.Nchw, ImageNetBgr, tensorWidth: size);
            for (int c = 0; c < 3; c++)
                tmp.AsSpan(c * rh * size, rh * size).CopyTo(output.Slice(c * plane, rh * size));
        }
        return (rw, rh);
    }

    // ---------------------------------------------------------------- PP-OCRv4_mobile_seal_det
    /// <summary>Seal detection: resize to <see cref="SealPostprocess.ComputeSize"/>, ImageNet mean / std on BGR.</summary>
    internal static void SealDetection(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        int resizedWidth, int resizedHeight, Span<float> output, bool nhwc, int threads = 1)
    {
        if (output.Length != checked(3 * resizedWidth * resizedHeight)) throw new ArgumentException("Invalid seal input size.", nameof(output));
        ImageTensor.ResizeLinear(source, width, height, stride, (PixelFormat)format, resizedWidth, resizedHeight,
            output, nhwc ? TensorLayout.Nhwc : TensorLayout.Nchw, ImageNetBgr, threads: threads);
    }

    // ---------------------------------------------------------------- UVDoc
    /// <summary>UVDoc: the whole image, BGR, <c>/255</c>, no resize.</summary>
    internal static void Unwarp(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        Span<float> output, bool nhwc, int threads = 1)
    {
        if (output.Length != checked(3 * width * height)) throw new ArgumentException("Invalid unwarp input size.", nameof(output));
        ImageTensor.FromPixels(source, width, height, stride, (PixelFormat)format, output,
            nhwc ? TensorLayout.Nhwc : TensorLayout.Nchw, UnitBgr, threads: threads);
    }

    /// <summary>
    /// UVDoc output (BGR, <c>[3, H, W]</c> or <c>[H, W, 3]</c>, 0..1) to 8-bit pixels as PaddleX
    /// <c>DocTrPostProcess</c> does (<c>v * 255</c> truncated), written in <paramref name="format"/>.
    /// </summary>
    internal static void UnwarpOutput(ReadOnlySpan<float> tensor, bool nhwc, int width, int height,
        Span<byte> destination, int stride, ImagePixelFormat format)
    {
        int plane = checked(width * height);
        if (tensor.Length < 3 * plane) throw new ArgumentException("Tensor is too small.", nameof(tensor));
        int bpp = ImagePixels.BytesPerPixel(format);
        bool swap = ImagePixels.SwapRedBlue(format);
        for (int y = 0; y < height; y++)
        {
            int o = y * stride;
            for (int x = 0; x < width; x++, o += bpp)
            {
                int i = y * width + x;
                float b, g, r;
                if (nhwc) { b = tensor[i * 3]; g = tensor[i * 3 + 1]; r = tensor[i * 3 + 2]; }
                else { b = tensor[i]; g = tensor[plane + i]; r = tensor[2 * plane + i]; }
                destination[o + (swap ? 2 : 0)] = ToByte(b);
                destination[o + 1] = ToByte(g);
                destination[o + (swap ? 0 : 2)] = ToByte(r);
                if (bpp == 4) destination[o + 3] = 255;
            }
        }
    }

    private static byte ToByte(float v)
    {
        float s = v * 255f;
        return s <= 0 || float.IsNaN(s) ? (byte)0 : s >= 255 ? (byte)255 : (byte)s;
    }
}
