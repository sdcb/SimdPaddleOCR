using System.Threading.Tasks;

namespace Sdcb.SimdPaddleOCR.Kernels;

/// <summary>
/// <c>cv2.resize(..., INTER_CUBIC)</c> on 8-bit images: A = -0.75 coefficients quantized to 11 bits,
/// integer horizontal pass with replicated borders, vertical pass in float with round-half-even
/// (OpenCV's SIMD <c>VResizeCubicVec_32s8u</c>). Output is 3 bytes per pixel in B, G, R order, or
/// R, G, B when <c>rgb</c> is set.
/// </summary>
internal static class ResizeCubic
{
    private const int CoefScale = 2048;

    public static unsafe void Resize(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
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

        if (source.Length < (long)(height - 1) * stride + (long)width * bpp)
            throw new ArgumentException("Source buffer is too small.", nameof(source));

        // Output rows run in contiguous chunks (one per thread). A chunk walks its rows top-down, so the
        // source rows it needs advance monotonically: 4 cached horizontal rows are enough (a few rows at
        // chunk edges are computed twice). Integer math, so the result does not depend on the split.
        int chunks = threads > 1 && outHeight >= 64 ? Math.Min(threads, outHeight / 16) : 1;
        int rowLength = outWidth * 3;
        fixed (byte* sp = source)
        fixed (byte* dp = destination)
        {
            nint srcAddress = (nint)sp, dstAddress = (nint)dp;
            void Chunk(int chunk)
            {
                byte* src = (byte*)srcAddress, dst = (byte*)dstAddress;
                int y0 = (int)((long)outHeight * chunk / chunks), y1 = (int)((long)outHeight * (chunk + 1) / chunks);
                int[][] cache = [new int[rowLength], new int[rowLength], new int[rowLength], new int[rowLength]];
                int[] cached = [-1, -1, -1, -1];
                int[] HRow(int sy, int dy)
                {
                    for (int k = 0; k < 4; k++)
                        if (cached[k] == sy) return cache[k];
                    // evict a slot this output row does not read
                    int slot = 0;
                    for (int k = 0; k < 4; k++)
                    {
                        int key = cached[k];
                        if (key != yofs[dy * 4] && key != yofs[dy * 4 + 1] && key != yofs[dy * 4 + 2] && key != yofs[dy * 4 + 3])
                        {
                            slot = k;
                            break;
                        }
                    }
                    int[] r = cache[slot];
                    byte* row = src + (long)sy * stride;
                    for (int dx = 0; dx < outWidth; dx++)
                    {
                        int s0 = 0, s1 = 0, s2 = 0;
                        for (int k = 0; k < 4; k++)
                        {
                            byte* q = row + xofs[dx * 4 + k] * bpp;
                            int w = alpha[dx * 4 + k];
                            s0 += q[0] * w; s1 += q[1] * w; s2 += q[2] * w;
                        }
                        if (swap) (s0, s2) = (s2, s0);
                        r[dx * 3] = s0; r[dx * 3 + 1] = s1; r[dx * 3 + 2] = s2;
                    }
                    cached[slot] = sy;
                    return r;
                }
                for (int dy = y0; dy < y1; dy++)
                {
                    int[] r0 = HRow(yofs[dy * 4], dy), r1 = HRow(yofs[dy * 4 + 1], dy),
                        r2 = HRow(yofs[dy * 4 + 2], dy), r3 = HRow(yofs[dy * 4 + 3], dy);
                    float b0 = beta[dy * 4], b1 = beta[dy * 4 + 1], b2 = beta[dy * 4 + 2], b3 = beta[dy * 4 + 3];
                    byte* o = dst + (long)dy * rowLength;
                    for (int i = 0; i < rowLength; i++)
                    {
                        float v = r0[i] * b0 + (r1[i] * b1 + (r2[i] * b2 + r3[i] * b3));
                        int iv = (int)Math.Round(v, MidpointRounding.ToEven);
                        o[i] = (byte)(iv < 0 ? 0 : iv > 255 ? 255 : iv);
                    }
                }
            }
            if (chunks > 1) Parallel.For(0, chunks, new ParallelOptions { MaxDegreeOfParallelism = threads }, Chunk);
            else Chunk(0);
        }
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
