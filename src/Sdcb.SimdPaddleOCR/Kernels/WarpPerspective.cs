namespace Sdcb.SimdPaddleOCR.Kernels;

/// <summary>
/// <c>cv2.warpPerspective(src, M, size, INTER_LINEAR, BORDER_CONSTANT, value)</c> for 8-bit pixels,
/// ported from OpenCV 4.10 <c>imgwarp.cpp</c> (IPP is disabled there for warps): the inverse by
/// cofactors, source coordinates computed per block and rounded to 1/32 pixel, bilinear weights in
/// 1/32768, so the output matches OpenCV bit for bit. BGR24 output.
/// </summary>
internal static class WarpPerspective
{
    private const int InterBits = 5, InterTabSize = 1 << InterBits, CoefBits = 15, BlockSize = 32;

    // matrix: row-major 3x3 map from source pixels to output pixels (inverted here, as OpenCV does)
    public static byte[] Linear(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        double[] matrix, int outWidth, int outHeight, byte border)
    {
        byte[] output = new byte[checked(outWidth * outHeight * 3)];
        if (outWidth <= 0 || outHeight <= 0) return output;
        double[] m = Invert(matrix);
        int bpp = ImagePixels.BytesPerPixel(format);
        bool swap = ImagePixels.SwapRedBlue(format);
        int c0 = swap ? 2 : 0, c2 = swap ? 0 : 2;
        // WarpPerspectiveInvoker's block width: X0 is evaluated at the block's first column
        int bh0 = Math.Min(BlockSize / 2, outHeight);
        int bw0 = Math.Min(BlockSize * BlockSize / bh0, outWidth);
        for (int y = 0; y < outHeight; y++)
            for (int xb = 0; xb < outWidth; xb += bw0)
            {
                int bw = Math.Min(bw0, outWidth - xb);
                double x0 = m[0] * xb + m[1] * y + m[2], y0 = m[3] * xb + m[4] * y + m[5], w0 = m[6] * xb + m[7] * y + m[8];
                for (int x1 = 0; x1 < bw; x1++)
                {
                    double w = w0 + m[6] * x1;
                    w = w != 0 ? InterTabSize / w : 0;
                    double fx = Math.Max(int.MinValue, Math.Min(int.MaxValue, (x0 + m[0] * x1) * w));
                    double fy = Math.Max(int.MinValue, Math.Min(int.MaxValue, (y0 + m[3] * x1) * w));
                    int ix = (int)Math.Round(fx, MidpointRounding.ToEven), iy = (int)Math.Round(fy, MidpointRounding.ToEven);
                    int sx = Math.Max(short.MinValue, Math.Min(short.MaxValue, ix >> InterBits));
                    int sy = Math.Max(short.MinValue, Math.Min(short.MaxValue, iy >> InterBits));
                    int ax = ix & (InterTabSize - 1), ay = iy & (InterTabSize - 1);
                    int o = (y * outWidth + xb + x1) * 3;
                    if (sx >= width || sx + 1 < 0 || sy >= height || sy + 1 < 0)
                    {
                        output[o] = output[o + 1] = output[o + 2] = border;
                        continue;
                    }
                    // (1 - a)(1 - b) in 1/32768, exact for 1/32 steps; OpenCV saturates the a = b = 0
                    // weight to 32767 (its sum correction is overwritten), which rounds to the same bytes
                    int w00 = (InterTabSize - ax) * (InterTabSize - ay) * (1 << (CoefBits - 2 * InterBits));
                    int w01 = ax * (InterTabSize - ay) * (1 << (CoefBits - 2 * InterBits));
                    int w10 = (InterTabSize - ax) * ay * (1 << (CoefBits - 2 * InterBits));
                    int w11 = ax * ay * (1 << (CoefBits - 2 * InterBits));
                    if (w00 > short.MaxValue) w00 = short.MaxValue;
                    bool x0In = sx >= 0 && sx < width, x1In = sx + 1 >= 0 && sx + 1 < width;
                    bool y0In = sy >= 0 && sy < height, y1In = sy + 1 >= 0 && sy + 1 < height;
                    int p00 = y0In && x0In ? sy * stride + sx * bpp : -1, p01 = y0In && x1In ? sy * stride + (sx + 1) * bpp : -1;
                    int p10 = y1In && x0In ? (sy + 1) * stride + sx * bpp : -1, p11 = y1In && x1In ? (sy + 1) * stride + (sx + 1) * bpp : -1;
                    for (int c = 0; c < 3; c++)
                    {
                        int ch = c == 0 ? c0 : c == 1 ? 1 : c2;
                        int v = w00 * (p00 < 0 ? border : source[p00 + ch]) + w01 * (p01 < 0 ? border : source[p01 + ch])
                            + w10 * (p10 < 0 ? border : source[p10 + ch]) + w11 * (p11 < 0 ? border : source[p11 + ch]);
                        v = (v + (1 << (CoefBits - 1))) >> CoefBits;
                        output[o + c] = (byte)(v < 0 ? 0 : v > 255 ? 255 : v);
                    }
                }
            }
        return output;
    }

    // cv::invert(DECOMP_LU) of a 3x3 double matrix (lapack.cpp: det3, then cofactors)
    private static double[] Invert(double[] s)
    {
        double d = s[0] * (s[4] * s[8] - s[5] * s[7]) - s[1] * (s[3] * s[8] - s[5] * s[6]) + s[2] * (s[3] * s[7] - s[4] * s[6]);
        if (d == 0) return new double[9]; // OpenCV leaves a zero matrix: every pixel samples (0, 0)
        d = 1.0 / d;
        return
        [
            (s[4] * s[8] - s[5] * s[7]) * d, (s[2] * s[7] - s[1] * s[8]) * d, (s[1] * s[5] - s[2] * s[4]) * d,
            (s[5] * s[6] - s[3] * s[8]) * d, (s[0] * s[8] - s[2] * s[6]) * d, (s[2] * s[3] - s[0] * s[5]) * d,
            (s[3] * s[7] - s[4] * s[6]) * d, (s[1] * s[6] - s[0] * s[7]) * d, (s[0] * s[4] - s[1] * s[3]) * d,
        ];
    }
}
