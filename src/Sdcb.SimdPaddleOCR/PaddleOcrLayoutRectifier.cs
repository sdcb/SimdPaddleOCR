using Sdcb.SimdPaddleOCR.Geometry;

namespace Sdcb.SimdPaddleOCR;

/// <summary>How <see cref="PaddleOcrLayoutRectifier"/> corrects the regions of one page.</summary>
public enum PaddleOcrPageCorrectionKind
{
    /// <summary>Plain crops: the deformation is below the gates, unsure, or not predicted (PP-DocLayoutV3).</summary>
    None,
    /// <summary>The page is a quarter turn off: each crop is rotated losslessly (no resampling).</summary>
    QuarterTurn,
    /// <summary>Each crop is resampled through one page homography (rotation, shear and keystone).</summary>
    Homography,
}

/// <summary>Gates of <see cref="PaddleOcrLayoutRectifier"/>; the defaults are PaddleOCR-VL's.</summary>
public sealed class PaddleOcrLayoutRectifierOptions
{
    /// <summary>Below this <see cref="PaddleOcrPageDeformation.QuadrantConfidence"/> nothing is corrected (0.9).</summary>
    public float ConfidenceThreshold { get; init; } = 0.9f;
    /// <summary>Residual rotation (beyond the quarter turns) that is worth a resampling, in degrees (2).</summary>
    public float MinRollDegrees { get; init; } = 2f;
    /// <summary>Shear that is worth a resampling, in degrees (2).</summary>
    public float MinShearDegrees { get; init; } = 2f;
    /// <summary>Keystone, as the tilt it gives the page border, that is worth a resampling, in degrees (2).</summary>
    public float MinKeystoneDegrees { get; init; } = 2f;
}

/// <summary>
/// Cuts layout regions out of a page and straightens them with the page deformation PP-DocLayoutV4
/// predicts (<see cref="PaddleOcrLayoutResult.Deformation"/>), as PaddleOCR-VL does before
/// recognition (PaddleX 3.8 <c>page_rectify</c> + <c>CropByBoxes</c>, <c>use_layout_deform</c>):
/// <code>
/// PaddleOcrLayoutResult page = layout.Analyze(bgr, width, height);
/// var rectifier = new PaddleOcrLayoutRectifier(page.Deformation, width, height);
/// foreach (PaddleOcrLayoutRegion r in page.Regions)
/// {
///     PaddleOcrImage crop = rectifier.Crop(bgr, 0, r);
///     // run recognition / table structure / ... on crop.Pixels (BGR24, crop.Width x crop.Height)
/// }
/// </code>
/// One plan per page (<see cref="Kind"/>): an unsure or negligible deformation gives plain crops; a
/// page that is only a quarter turn off gets each crop rotated losslessly; otherwise every region is
/// resampled through one page homography, framed by its own outline and scaled to keep its pixel
/// count. Outside the outline the crop is white. Regions keep their coordinates in the original page.
/// Stateless after construction, so one instance can serve concurrent calls.
/// </summary>
public sealed class PaddleOcrLayoutRectifier
{
    private const double MinDenominator = 0.15, MaxTilt = 1.5, MaxScale = 4.0;
    private const int MinCropSize = 2;
    private const byte White = 255;

    private readonly int _width, _height;
    private readonly double[]? _homography;

    /// <summary>
    /// Plans the correction of a <paramref name="width"/> x <paramref name="height"/> page (the image the
    /// layout model ran on). A null <paramref name="deformation"/> (PP-DocLayoutV3) gives plain crops.
    /// </summary>
    public PaddleOcrLayoutRectifier(PaddleOcrPageDeformation? deformation, int width, int height,
        PaddleOcrLayoutRectifierOptions? options = null)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(width <= 0 ? nameof(width) : nameof(height), "The page size must be positive.");
        PaddleOcrLayoutRectifierOptions o = options ?? new PaddleOcrLayoutRectifierOptions();
        (_width, _height) = (width, height);
        if (deformation is not { } d) return;

        // plan_page_correction
        double roll = d.RollDegrees, conf = d.QuadrantConfidence, shear = d.ShearDegrees, kx = d.KeystoneX, ky = d.KeystoneY;
        if (!(MathCompat.IsFinite(roll) && MathCompat.IsFinite(conf) && MathCompat.IsFinite(shear)
            && MathCompat.IsFinite(kx) && MathCompat.IsFinite(ky))) return;
        if (conf < o.ConfidenceThreshold) return;
        int turns = (int)Math.Round(roll / 90, MidpointRounding.ToEven);
        int quadrant = ((turns % 4) + 4) % 4;
        double residual = roll - 90.0 * turns;
        bool significant = Math.Abs(residual) >= o.MinRollDegrees || Math.Abs(shear) >= o.MinShearDegrees
            || KeystoneDegrees(width, height, kx, ky) >= o.MinKeystoneDegrees;
        if (significant && BuildHomography(width, height, roll, shear, kx, ky) is { } h)
        {
            _homography = h;
            Kind = PaddleOcrPageCorrectionKind.Homography;
        }
        else if (quadrant != 0)
        {
            QuarterTurns = (4 - quadrant) % 4;
            Kind = PaddleOcrPageCorrectionKind.QuarterTurn;
        }
    }

    /// <summary>The planned correction.</summary>
    public PaddleOcrPageCorrectionKind Kind { get; }

    /// <summary>
    /// For <see cref="PaddleOcrPageCorrectionKind.QuarterTurn"/>: counterclockwise quarter turns applied
    /// to each crop (1 to 3; NumPy's <c>rot90</c> k); 0 otherwise.
    /// </summary>
    public int QuarterTurns { get; }

    /// <summary>
    /// For <see cref="PaddleOcrPageCorrectionKind.Homography"/>: a copy of the row-major 3x3 page
    /// homography (original pixels to rectified pixels, up to the per-region translation and scale);
    /// null otherwise.
    /// </summary>
    public double[]? Homography => _homography is null ? null : (double[])_homography.Clone();

    /// <summary>
    /// Cuts <paramref name="region"/> out of the page and corrects it. <paramref name="source"/> is the
    /// page this rectifier was planned for; <paramref name="stride"/> 0 means tightly packed rows.
    /// Returns BGR24 pixels; <see cref="PaddleOcrImage.IsEmpty"/> when the region has no area.
    /// </summary>
    public PaddleOcrImage Crop(ReadOnlySpan<byte> source, int stride, PaddleOcrLayoutRegion region,
        ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        if (region is null) throw new ArgumentNullException(nameof(region));
        stride = ImagePixels.ValidateSource(source, _width, _height, stride, format);
        PointD[] outline = Outline(region);
        if (_homography is not null && RectifiedCrop(source, stride, format, outline) is { } rectified) return rectified;
        PaddleOcrImage plain = PlainCrop(source, stride, format, region, outline);
        return QuarterTurns == 0 || plain.IsEmpty ? plain : Rotate(plain, QuarterTurns);
    }

    private static PointD[] Outline(PaddleOcrLayoutRegion region)
    {
        // CropByBoxes._region_shape: the mask polygon / quad, else the box corners
        if (region.Polygon is { Length: >= 3 } p)
        {
            PointD[] r = new PointD[p.Length];
            for (int i = 0; i < p.Length; i++) r[i] = new(p[i].X, p[i].Y);
            return r;
        }
        return [new(region.X1, region.Y1), new(region.X2, region.Y1), new(region.X2, region.Y2), new(region.X1, region.Y2)];
    }

    // the plain path: the box, whited out outside the outline (cv2.fillPoly of the int32-truncated points)
    private PaddleOcrImage PlainCrop(ReadOnlySpan<byte> source, int stride, ImagePixelFormat format,
        PaddleOcrLayoutRegion region, PointD[] outline)
    {
        int x1 = Math.Max(0, region.X1), y1 = Math.Max(0, region.Y1);
        int x2 = Math.Min(_width, region.X2), y2 = Math.Min(_height, region.Y2);
        int w = x2 - x1, h = y2 - y1;
        if (w <= 0 || h <= 0) return PaddleOcrImage.Empty;
        IntPoint[] poly = new IntPoint[outline.Length];
        for (int i = 0; i < outline.Length; i++) poly[i] = new((int)outline[i].X - x1, (int)outline[i].Y - y1);
        bool[] mask = Polygons.FillMask(poly, w, h);
        int bpp = ImagePixels.BytesPerPixel(format);
        bool swap = ImagePixels.SwapRedBlue(format);
        byte[] pixels = new byte[checked(w * h * 3)];
        for (int y = 0; y < h; y++)
        {
            int s = (y1 + y) * stride + x1 * bpp, d = y * w * 3;
            for (int x = 0; x < w; x++, s += bpp, d += 3)
            {
                if (!mask[y * w + x])
                {
                    pixels[d] = pixels[d + 1] = pixels[d + 2] = White;
                    continue;
                }
                pixels[d] = source[s + (swap ? 2 : 0)];
                pixels[d + 1] = source[s + 1];
                pixels[d + 2] = source[s + (swap ? 0 : 2)];
            }
        }
        return new PaddleOcrImage(pixels, w, h);
    }

    // np.rot90(crop, k): counterclockwise
    private static PaddleOcrImage Rotate(PaddleOcrImage image, int k)
    {
        byte[] px = image.Pixels;
        int w = image.Width, h = image.Height;
        for (int step = 0; step < k; step++)
        {
            byte[] r = new byte[px.Length];
            // out (nw = h, nh = w): out[i][j] = in[j][w - 1 - i]
            for (int i = 0; i < w; i++)
                for (int j = 0; j < h; j++)
                {
                    int s = (j * w + (w - 1 - i)) * 3, d = (i * h + j) * 3;
                    r[d] = px[s]; r[d + 1] = px[s + 1]; r[d + 2] = px[s + 2];
                }
            px = r;
            (w, h) = (h, w);
        }
        return new PaddleOcrImage(px, w, h);
    }

    // rectify_shape_crop: the outline through the page homography, framed by its bounding box and
    // scaled so it covers as many pixels as before (at most MaxScale times larger); null if degenerate
    private PaddleOcrImage? RectifiedCrop(ReadOnlySpan<byte> source, int stride, ImagePixelFormat format, PointD[] outline)
    {
        double[] h = _homography!;
        PointD[] warped = new PointD[outline.Length];
        for (int i = 0; i < outline.Length; i++) warped[i] = Apply(h, outline[i]);
        double areaSrc = Math.Abs(ShoelaceF32(outline)), areaDst = Math.Abs(ShoelaceF32(warped));
        double scale = areaSrc > 0 && areaDst > 0 ? Math.Sqrt(areaSrc / areaDst) : 1.0;
        (double inW, double inH) = Extent(outline);
        (double outW, double outH) = Extent(warped);
        double[] inSides = [Math.Max(inW, 1.0), Math.Max(inH, 1.0)];
        double[] outSides = [outW * scale, outH * scale];
        Array.Sort(inSides);
        Array.Sort(outSides);
        double grow = Math.Max(outSides[0] / inSides[0], outSides[1] / inSides[1]);
        if (grow > MaxScale) scale *= MaxScale / grow;

        double minX = double.MaxValue, minY = double.MaxValue, maxX = double.MinValue, maxY = double.MinValue;
        for (int i = 0; i < warped.Length; i++)
        {
            warped[i] = new(warped[i].X * scale, warped[i].Y * scale);
            minX = Math.Min(minX, warped[i].X); minY = Math.Min(minY, warped[i].Y);
            maxX = Math.Max(maxX, warped[i].X); maxY = Math.Max(maxY, warped[i].Y);
        }
        double rw = Math.Round(maxX - minX, MidpointRounding.ToEven), rh = Math.Round(maxY - minY, MidpointRounding.ToEven);
        if (!(rw >= MinCropSize && rh >= MinCropSize) || rw > int.MaxValue / 4 || rh > int.MaxValue / 4) return null;
        int width = (int)rw, height = (int)rh;
        if ((long)width * height * 3 > int.MaxValue) return null;

        // [[s, 0, -tx], [0, s, -ty], [0, 0, 1]] @ H
        double[] m = new double[9];
        double[] t = [scale, 0, -minX, 0, scale, -minY, 0, 0, 1];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                m[r * 3 + c] = t[r * 3] * h[c] + t[r * 3 + 1] * h[3 + c] + t[r * 3 + 2] * h[6 + c];
        byte[] pixels = Kernels.WarpPerspective.Linear(source, _width, _height, stride, format, m, width, height, White);

        // white outside the transformed outline (np.round, then cv2.fillPoly)
        IntPoint[] poly = new IntPoint[outline.Length];
        for (int i = 0; i < outline.Length; i++)
        {
            PointD q = Apply(m, outline[i]);
            poly[i] = new((int)Math.Round(q.X, MidpointRounding.ToEven), (int)Math.Round(q.Y, MidpointRounding.ToEven));
        }
        bool[] mask = Polygons.FillMask(poly, width, height);
        for (int i = 0; i < mask.Length; i++)
            if (!mask[i]) pixels[i * 3] = pixels[i * 3 + 1] = pixels[i * 3 + 2] = White;
        return new PaddleOcrImage(pixels, width, height);
    }

    private static PointD Apply(double[] m, PointD p)
    {
        double w = m[6] * p.X + m[7] * p.Y + m[8];
        double s = w != 0 ? 1 / w : 0;
        return new((m[0] * p.X + m[1] * p.Y + m[2]) * s, (m[3] * p.X + m[4] * p.Y + m[5]) * s);
    }

    private static (double W, double H) Extent(PointD[] p)
    {
        double minX = p[0].X, maxX = p[0].X, minY = p[0].Y, maxY = p[0].Y;
        foreach (PointD q in p)
        {
            minX = Math.Min(minX, q.X); maxX = Math.Max(maxX, q.X);
            minY = Math.Min(minY, q.Y); maxY = Math.Max(maxY, q.Y);
        }
        return (maxX - minX, maxY - minY);
    }

    // cv2.contourArea of the float32 points
    private static double ShoelaceF32(PointD[] p)
    {
        double a = 0;
        for (int i = 0, j = p.Length - 1; i < p.Length; j = i++)
            a += (double)(float)p[j].X * (float)p[i].Y - (double)(float)p[i].X * (float)p[j].Y;
        return a / 2;
    }

    // keystone_deg: how far correcting the keystone turns the page border
    private static double KeystoneDegrees(int width, int height, double kx, double ky) =>
        Math.Max(Math.Atan(Math.Abs(kx) * height / (2.0 * width)), Math.Atan(Math.Abs(ky) * width / (2.0 * height))) * 180 / Math.PI;

    // build_page_homography(min_roll = min_shear = min_tilt = 0):
    // S_out^-1 T(+c) U(shear) R(roll) P(kx, ky) T(-c) S_in on the square network input
    private static double[]? BuildHomography(int w, int h, double roll, double shear, double kx, double ky)
    {
        double side = Math.Max(w, h);
        double[] m = Identity();
        if (Math.Max(Math.Abs(kx), Math.Abs(ky)) <= MaxTilt)
        {
            double half = 0.5 * (Math.Abs(kx) + Math.Abs(ky));
            if (1.0 - half < MinDenominator && half > 1e-12)
            {
                double s = (1.0 - MinDenominator) / half;
                kx *= s;
                ky *= s;
            }
            m = [1, 0, 0, 0, 1, 0, kx / side, ky / side, 1];
        }
        double a = roll * Math.PI / 180, c = Math.Cos(a), sn = Math.Sin(a);
        m = Mul([c, -sn, 0, sn, c, 0, 0, 0, 1], m);
        m = Mul([1, Math.Tan(shear * Math.PI / 180), 0, 0, 1, 0, 0, 0, 1], m);
        bool identity = true;
        double[] eye = Identity();
        for (int i = 0; i < 9; i++) if (!(Math.Abs(m[i] - eye[i]) <= 1e-8 + 1e-5 * Math.Abs(eye[i]))) identity = false;
        if (identity) return null;

        bool oddQuadrant = ((int)Math.Round(roll / 90.0, MidpointRounding.ToEven) % 2 + 2) % 2 == 1;
        (double outW, double outH) = oddQuadrant ? ((double)h, (double)w) : (w, h);
        double[] sqIn = [side / w, 0, 0, 0, side / h, 0, 0, 0, 1];
        double[] sqOutInv = [outW / side, 0, 0, 0, outH / side, 0, 0, 0, 1];
        double[] ctr = [1, 0, -side / 2, 0, 1, -side / 2, 0, 0, 1];
        double[] ctrInv = [1, 0, side / 2, 0, 1, side / 2, 0, 0, 1];
        return Mul(Mul(Mul(Mul(sqOutInv, ctrInv), m), ctr), sqIn);
    }

    private static double[] Identity() => [1, 0, 0, 0, 1, 0, 0, 0, 1];

    private static double[] Mul(double[] a, double[] b)
    {
        double[] r = new double[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        return r;
    }
}
