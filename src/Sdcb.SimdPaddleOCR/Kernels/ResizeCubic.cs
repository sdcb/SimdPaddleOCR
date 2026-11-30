using System.Threading.Tasks;

namespace Sdcb.SimdPaddleOCR.Kernels;

/// <summary>
/// <c>cv2.resize(..., INTER_CUBIC)</c> on 8-bit images: A = -0.75 coefficients quantized to 11 bits,
/// integer horizontal pass with replicated borders, vertical pass in float with round-half-even
/// (OpenCV's SIMD <c>VResizeCubicVec_32s8u</c>). Output is 3 bytes per pixel in B, G, R order, or
/// R, G, B when <paramref name="rgb"/> is set.
/// </summary>
internal static class ResizeCubic
{
    private const int CoefScale = 2048;

    public static void Resize(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        int outWidth, int outHeight, Span<byte> destination, bool rgb, int threads = 1)
    {
        if (outWidth <= 0 || outHeight <= 0) throw new ArgumentOutOfRangeException(nameof(outWidth));
        if (destination.Length < checked(outWidth * outHeight * 3)) throw new ArgumentException("Destination is too small.", nameof(destination));
        int bpp = ImagePixels.BytesPerPixel(format);
        bool swap = ImagePixels.SwapRedBlue(format) != rgb;
        double scaleX = (double)width / outWidth, scaleY = (double)height / outHeight;

        int[] xofs = new int[outWidth * 4];
        short[] alpha = new short[outWidth * 4];
        Span<float> c = stackalloc float[4];
        for (int dx = 0; dx < outWidth; dx++)
        {
            float fx = (float)((dx + 0.5) * scaleX - 0.5);
            int sx = (int)Math.Floor(fx);
            fx -= sx;
            Coefficients(fx, c);
            for (int k = 0; k < 4; k++)
            {
                xofs[dx * 4 + k] = MathCompat.Clamp(sx - 1 + k, 0, width - 1);
                alpha[dx * 4 + k] = SaturateShort(c[k] * CoefScale);
            }
        }
        int[] yofs = new int[outHeight * 4];
        float[] beta = new float[outHeight * 4];
        const float scale = 1f / (CoefScale * CoefScale);
        for (int dy = 0; dy < outHeight; dy++)
        {
            float fy = (float)((dy + 0.5) * scaleY - 0.5);
            int sy = (int)Math.Floor(fy);
            fy -= sy;
            Coefficients(fy, c);
            for (int k = 0; k < 4; k++)
            {
                yofs[dy * 4 + k] = MathCompat.Clamp(sy - 1 + k, 0, height - 1);
                beta[dy * 4 + k] = SaturateShort(c[k] * CoefScale) * scale;
            }
        }

        // horizontal pass, cached per source row
        byte[] src = source.Slice(0, (height - 1) * stride + width * bpp).ToArray();
        int[][] rows = new int[height][];
        int[] HRow(int sy)
        {
            int[]? r = Volatile.Read(ref rows[sy]);
            if (r is not null) return r;
            r = new int[outWidth * 3];
            int o = sy * stride;
            for (int dx = 0; dx < outWidth; dx++)
            {
                int s0 = 0, s1 = 0, s2 = 0;
                for (int k = 0; k < 4; k++)
                {
                    int p = o + xofs[dx * 4 + k] * bpp;
                    int a = alpha[dx * 4 + k];
                    s0 += src[p] * a; s1 += src[p + 1] * a; s2 += src[p + 2] * a;
                }
                if (swap) (s0, s2) = (s2, s0);
                r[dx * 3] = s0; r[dx * 3 + 1] = s1; r[dx * 3 + 2] = s2;
            }
            Interlocked.CompareExchange(ref rows[sy], r, null);
            return rows[sy];
        }

        byte[] dst = new byte[outWidth * outHeight * 3];
        void Row(int dy)
        {
            int[] r0 = HRow(yofs[dy * 4]), r1 = HRow(yofs[dy * 4 + 1]), r2 = HRow(yofs[dy * 4 + 2]), r3 = HRow(yofs[dy * 4 + 3]);
            float b0 = beta[dy * 4], b1 = beta[dy * 4 + 1], b2 = beta[dy * 4 + 2], b3 = beta[dy * 4 + 3];
            int o = dy * outWidth * 3;
            for (int i = 0; i < outWidth * 3; i++)
            {
                float v = r0[i] * b0 + (r1[i] * b1 + (r2[i] * b2 + r3[i] * b3));
                int iv = (int)Math.Round(v, MidpointRounding.ToEven);
                dst[o + i] = (byte)(iv < 0 ? 0 : iv > 255 ? 255 : iv);
            }
        }
        if (threads > 1 && outHeight >= 64) Parallel.For(0, outHeight, new ParallelOptions { MaxDegreeOfParallelism = threads }, Row);
        else for (int dy = 0; dy < outHeight; dy++) Row(dy);
        dst.AsSpan().CopyTo(destination);
    }

    private static void Coefficients(float x, Span<float> c)
    {
        const float A = -0.75f;
        c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
        c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
        c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
        c[3] = 1f - c[0] - c[1] - c[2];
    }

    private static short SaturateShort(float v)
    {
        int r = (int)Math.Round(v, MidpointRounding.ToEven);
        return (short)(r < short.MinValue ? short.MinValue : r > short.MaxValue ? short.MaxValue : r);
    }
}
