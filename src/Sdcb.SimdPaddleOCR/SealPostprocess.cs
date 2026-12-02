using System.Numerics;
using Sdcb.SimdPaddleOCR.Geometry;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// PP-OCRv4 seal text detection post-processing: PaddleX <c>DBPostProcess</c> with
/// <c>box_type="poly"</c> (contours -> approxPolyDP -> score -> unclip), and the preprocessing size
/// rule of <c>DetResizeForTest</c>.
/// </summary>
internal static class SealPostprocess
{
    private const double ContourEpsilonRatio = 0.002;   // approxPolyDP epsilon / contour length
    private const int MinSize = 3;                      // DB min_size (PaddleX keeps boxes with side >= min_size + 2)

    /// <summary>
    /// PaddleX <c>DetResizeForTest</c> as the seal model gets it (<c>limit_side_len=736</c>,
    /// <c>limit_type="min"</c>, <c>max_side_limit=4000</c>): the short side is raised to 736, then both
    /// sides are rounded (half-to-even) to a multiple of 32.
    /// </summary>
    public static (int Width, int Height) ComputeSize(int width, int height, int limitSideLength = 736, int maxSideLimit = 4000)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        double ratio = Math.Min(width, height) < limitSideLength ? (double)limitSideLength / Math.Min(width, height) : 1.0;
        int h = (int)(height * ratio), w = (int)(width * ratio);
        if (Math.Max(h, w) > maxSideLimit)
        {
            ratio = (double)maxSideLimit / Math.Max(h, w);
            h = (int)(h * ratio); w = (int)(w * ratio);
        }
        h = Math.Max((int)Math.Round(h / 32.0, MidpointRounding.ToEven) * 32, 32);
        w = Math.Max((int)Math.Round(w / 32.0, MidpointRounding.ToEven) * 32, 32);
        return (w, h);
    }

    public static PaddleOcrSealRegion[] Run(ReadOnlySpan<float> map, int mapWidth, int mapHeight,
        int imageWidth, int imageHeight, float threshold = 0.2f, float boxThreshold = 0.6f,
        float unclipRatio = 0.5f, int maxCandidates = 1000)
    {
        int pixels = checked(mapWidth * mapHeight);
        if (map.Length < pixels) throw new ArgumentException("Map is too small.", nameof(map));
        byte[] bitmap = new byte[pixels];
        for (int i = 0; i < pixels; i++) bitmap[i] = map[i] > threshold ? (byte)1 : (byte)0;
        double scaleX = (double)imageWidth / mapWidth, scaleY = (double)imageHeight / mapHeight;

        List<IntPoint[]> contours = Contours.Find(bitmap, mapWidth, mapHeight, externalOnly: false);
        List<PaddleOcrSealRegion> result = [];
        for (int c = 0; c < Math.Min(contours.Count, maxCandidates); c++)
        {
            IntPoint[] contour = contours[c];
            double epsilon = ContourEpsilonRatio * Contours.ArcLength(contour, true);
            IntPoint[] points = Contours.ApproxPolyClosed(contour, epsilon);
            if (points.Length < 4) continue;
            float score = Polygons.MeanInPolygon(map, mapWidth, mapHeight, points);
            if (boxThreshold > score) continue;

            PointD[] poly = Polygons.ToPointD(points);
            double area = Polygons.Area(poly), length = Polygons.Perimeter(poly);
            if (length <= 0) continue;
            PointD[] expanded = Offset(poly, area * unclipRatio / length);
            if (expanded.Length < 3) continue;
            if (Polygons.MiniBox(expanded).ShortSide < MinSize + 2) continue;

            Vector2[] outline = new Vector2[expanded.Length];
            for (int i = 0; i < expanded.Length; i++)
            {
                double x = Math.Round(expanded[i].X * scaleX, MidpointRounding.ToEven);
                double y = Math.Round(expanded[i].Y * scaleY, MidpointRounding.ToEven);
                outline[i] = new((float)MathCompat.Clamp(x, 0, imageWidth), (float)MathCompat.Clamp(y, 0, imageHeight));
            }
            result.Add(new PaddleOcrSealRegion { Polygon = outline, Score = score });
        }
        return result.ToArray();
    }

    /// <summary>
    /// Outward offset of a simple polygon with round joins (pyclipper <c>JT_ROUND</c>, arc tolerance
    /// 0.25), integer output. Concave corners take the miter point, so the result needs no union.
    /// </summary>
    internal static PointD[] Offset(PointD[] polygon, double delta)
    {
        List<PointD> pts = [];
        foreach (PointD p in polygon)
            if (pts.Count == 0 || pts[^1] != p) pts.Add(p);
        if (pts.Count > 1 && pts[0] == pts[^1]) pts.RemoveAt(pts.Count - 1);
        int n = pts.Count;
        if (n < 3 || !(delta > 0)) return [];
        // y-down image coordinates: make the ring counter-clockwise in a y-up frame (positive area)
        if (Polygons.SignedArea(pts.ToArray()) < 0) pts.Reverse();

        PointD[] normals = new PointD[n];
        for (int i = 0; i < n; i++)
        {
            PointD d = pts[(i + 1) % n] - pts[i];
            double len = d.Norm;
            normals[i] = len > 0 ? new(d.Y / len, -d.X / len) : default;
        }
        List<DbPostprocess.Point> raw = [];
        for (int i = 0; i < n; i++)
        {
            int prev = (i - 1 + n) % n;
            PointD p = pts[i], a = normals[prev], b = normals[i];
            double cross = a.X * b.Y - b.X * a.Y;
            if (cross >= 0)
            {
                DbPostprocess.AddRounded(raw, p.X + a.X * delta, p.Y + a.Y * delta);
                if (b.X * a.X + b.Y * a.Y < 0.985)
                {
                    double start = Math.Atan2(a.Y, a.X), end = Math.Atan2(b.Y, b.X);
                    if (end < start) end += Math.PI * 2;
                    DbPostprocess.AddArc(raw, p.X, p.Y, start, end, delta);
                }
                DbPostprocess.AddRounded(raw, p.X + b.X * delta, p.Y + b.Y * delta);
            }
            else
            {
                // concave: intersection of the two offset edges (miter)
                double denom = 1 + a.X * b.X + a.Y * b.Y;
                PointD m = denom > 1e-9 ? (a + b) * (delta / denom) : a * delta;
                DbPostprocess.AddRounded(raw, p.X + m.X, p.Y + m.Y);
            }
        }
        List<PointD> result = new(raw.Count);
        foreach (DbPostprocess.Point q in raw)
        {
            PointD v = new(q.X, q.Y);
            if (result.Count == 0 || result[^1] != v) result.Add(v);
        }
        if (result.Count > 1 && result[0] == result[^1]) result.RemoveAt(result.Count - 1);
        return result.ToArray();
    }
}

/// <summary>
/// PaddleX seal-recognition crop (<c>CropByPolys(det_box_type="poly").get_poly_rect_crop</c>): a
/// near-rectangular polygon is cut out along its minimum-area rectangle; a curved one is resampled
/// into 15 top / 15 bottom points and unrolled segment by segment with homographies
/// (<c>AutoRectifier</c>, mode "homography").
/// </summary>
internal static class SealRectifier
{
    // PaddleX AutoRectifier constants
    private const double RectangleIoU = 0.7;      // outlines this close to their min-area box are cut as a box
    private const int CurvePoints = 15;           // points per resampled top / bottom curve
    private const double HeadTailOrientation = 2.0;

    public static PaddleOcrImage Crop(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        ReadOnlySpan<Vector2> polygon)
    {
        if (polygon.Length < 3) return PaddleOcrImage.Empty;
        PointD[] pts = new PointD[polygon.Length];
        for (int i = 0; i < pts.Length; i++) pts[i] = new((int)polygon[i].X, (int)polygon[i].Y);

        (PointD[] box, double shortSide) = Polygons.MiniBox(pts);
        if (!(shortSide >= 1)) return PaddleOcrImage.Empty;   // collinear / collapsed outline
        bool rectangular = pts.Length < 4 || !Polygons.IsSimple(pts) ||
            Polygons.IntersectionArea(pts, box) / (Union(pts, box) + 1e-10) >= RectangleIoU;
        PaddleOcrImage? curved = rectangular ? null : TryCurvedCrop(source, width, height, stride, format, pts);
        if (curved is { IsEmpty: false }) return curved;
        try
        {
            return MinAreaCrop(source, width, height, stride, format, box);
        }
        catch (InvalidDataException)
        {
            return PaddleOcrImage.Empty;   // the box collapses after clipping to the image
        }
    }

    /// <summary>The curved text unrolled segment by segment, or null when the outline does not split into two curves.</summary>
    private static PaddleOcrImage? TryCurvedCrop(ReadOnlySpan<byte> source, int width, int height, int stride,
        ImagePixelFormat format, PointD[] pts)
    {
        PointD[] sample = SampleGroups(pts);
        for (int i = 0; i < sample.Length; i++) sample[i] = new((int)sample[i].X, (int)sample[i].Y);
        if (sample.Length < 4) return null;

        (int[] head, int[] tail) = FindHeadTail(sample, HeadTailOrientation);
        PointD[] pad = [.. sample, .. sample];
        int t1 = tail[1] < 1 ? sample.Length : tail[1];
        PointD[] top = Sub(pad, head[1], t1);
        PointD[] bottom = Sub(pad, t1, head[1] + sample.Length);
        if (top.Length < 2 || bottom.Length < 2) return null;
        PointD[] topLine = Resample(top, CurvePoints), bottomLine = Resample(bottom, CurvePoints);
        if (Mean(topLine).Y - Mean(bottomLine).Y > 0) (topLine, bottomLine) = (bottomLine, topLine);
        PointD[] points = [.. topLine, .. bottomLine];
        for (int i = 0; i < points.Length; i++) points[i] = new((float)points[i].X, (float)points[i].Y);
        if (points.Length < 10 || points.Length % 2 != 0) return null;
        try
        {
            return Homography(source, width, height, stride, format, points);
        }
        catch (InvalidOperationException)
        {
            return null;
        }
    }

    private static PointD[] Sub(PointD[] a, int start, int end)
    {
        if (end <= start) return [];
        PointD[] r = new PointD[end - start];
        Array.Copy(a, start, r, 0, r.Length);
        return r;
    }

    private static double Union(PointD[] a, PointD[] b) =>
        Polygons.Area(a) + Polygons.Area(b) - Polygons.IntersectionArea(a, b);

    private static PointD Mean(PointD[] p)
    {
        double x = 0, y = 0;
        foreach (PointD q in p) { x += q.X; y += q.Y; }
        return new(x / p.Length, y / p.Length);
    }

    private static PaddleOcrImage MinAreaCrop(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        PointD[] box)
    {
        PaddleOcrDetectionBox b = new((float)box[0].X, (float)box[0].Y, (float)box[1].X, (float)box[1].Y,
            (float)box[2].X, (float)box[2].Y, (float)box[3].X, (float)box[3].Y, 1);
        byte[] pixels = PPOCRCrop.Extract(source, width, height, stride, b, out int w, out int h, format);
        return new PaddleOcrImage(pixels, w, h);
    }

    // sample_points_on_bbox: merge runs of short edges into their mean point
    private static PointD[] SampleGroups(PointD[] line)
    {
        int n = line.Length;
        double[] lengths = new double[n - 1];
        double total = 0;
        for (int i = 0; i < n - 1; i++) total += lengths[i] = (line[i + 1] - line[i]).Norm;
        double mean = total / (lengths.Length + 1e-8);
        List<List<int>> groups = [[0]];
        List<int> g = groups[0];
        for (int i = 0; i < lengths.Length; i++)
        {
            int id = i + 1;
            if (lengths[i] < 0.9 * mean)
            {
                // Python's loop variable `g` ends on the group searched last
                foreach (List<int> gg in groups)
                {
                    g = gg;
                    if (gg.Contains(i)) { gg.Add(id); break; }
                }
            }
            else
            {
                g = [id];
                groups.Add(g);
            }
        }
        if ((line[0] - line[n - 1]).Norm < 0.9 * mean)
        {
            groups[0].AddRange(g.ToArray());
            groups.Remove(g);
        }
        PointD[] r = new PointD[groups.Count];
        for (int k = 0; k < groups.Count; k++)
        {
            double x = 0, y = 0;
            foreach (int i in groups[k]) { x += line[i].X; y += line[i].Y; }
            r[k] = new(x / groups[k].Count, y / groups[k].Count);
        }
        return r;
    }

    // sample_points_on_bbox_bp: n points evenly along the polyline (first and last kept)
    private static PointD[] Resample(PointD[] line, int n)
    {
        double[] lengths = new double[line.Length - 1];
        double total = 0;
        for (int i = 0; i < lengths.Length; i++) total += lengths[i] = (line[i + 1] - line[i]).Norm;
        double[] cum = new double[lengths.Length + 1];
        for (int i = 0; i < lengths.Length; i++) cum[i + 1] = cum[i] + lengths[i];
        double delta = total / (n + 1e-8);
        int edge = 0;
        List<PointD> r = [line[0]];
        for (int i = 1; i < n; i++)
        {
            double cur = i * delta;
            while (edge + 1 < cum.Length && cur >= cum[edge + 1]) edge++;
            if (edge >= lengths.Length) break;
            double ratio = (cur - cum[edge]) / lengths[edge];
            r.Add(line[edge] + (line[edge + 1] - line[edge]) * ratio);
        }
        r.Add(line[^1]);
        return r.ToArray();
    }

    private static double Angle(PointD a, PointD b)
    {
        PointD ua = a * (1 / (a.Norm + 1e-8)), ub = b * (1 / (b.Norm + 1e-8));
        return Math.Acos(MathCompat.Clamp(ua.X * ub.X + ua.Y * ub.Y, -1.0, 1.0));
    }

    private static double Slope(PointD v) => Math.Abs(v.Y / (v.X + 1e-8));

    // find_head_tail(points, orientation_thr)
    private static (int[] Head, int[] Tail) FindHeadTail(PointD[] points, double orientationThreshold)
    {
        int n = points.Length;
        if (n > 4)
        {
            PointD[] edges = new PointD[n];
            for (int i = 0; i < n; i++) edges[i] = points[(i + 1) % n] - points[i];
            double[] thetaSum = new double[n], adjacent = new double[n], edgeDist = new double[n];
            PointD center = Mean(points);
            double maxDist = 0;
            for (int i = 0; i < n; i++)
            {
                PointD prev = edges[(i - 1 + n) % n], next = edges[(i + 1) % n];
                thetaSum[i] = Angle(edges[i], prev) + Angle(edges[i], next);
                adjacent[i] = Angle(prev, next);
                edgeDist[i] = Math.Max((points[(i + 1) % n] - center).Norm, (points[i] - center).Norm);
                maxDist = Math.Max(maxDist, edgeDist[i]);
            }
            double[] score = new double[n];
            for (int i = 0; i < n; i++)
                score[i] = 0.5 * thetaSum[i] / Math.PI + 0.15 * adjacent[i] / Math.PI + 0.35 * edgeDist[i] / maxDist;
            if (n % 2 == 0)
            {
                score[n / 2 - 1] += 0.1;
                score[n - 1] += 0.1;
            }
            int cols = n - 3;
            double[] gaussian = new double[cols];
            double gmax = 0;
            for (int k = 0; k < cols; k++)
            {
                double x = cols == 1 ? double.NaN : k / (double)(n - 4);
                gaussian[k] = 1.0 / (Math.Sqrt(2.0 * Math.PI) * 0.5) * Math.Exp(-Math.Pow((x - 0.5) / 0.5, 2.0) / 2);
                gmax = Math.Max(gmax, gaussian[k]);
            }
            for (int k = 0; k < cols; k++) gaussian[k] /= gmax;
            int bestI = 0, bestK = 0;
            double best = double.NegativeInfinity;
            for (int i = 0; i < n; i++)
                for (int k = 0; k < cols; k++)
                {
                    double v = score[i] + score[(i + 2 + k) % n] * gaussian[k] * 0.3;
                    if (v > best) { best = v; bestI = i; bestK = k; }
                }
            int headStart = bestI, tailStart = (bestI + bestK + 2) % n;
            int headEnd = (headStart + 1) % n, tailEnd = (tailStart + 1) % n;
            if (headEnd > tailEnd)
            {
                (headStart, tailStart) = (tailStart, headStart);
                (headEnd, tailEnd) = (tailEnd, headEnd);
            }
            return ([headStart, headEnd], [tailStart, tailEnd]);
        }

        int[][] horizontal, vertical;
        if (Slope(points[1] - points[0]) + Slope(points[3] - points[2]) < Slope(points[2] - points[1]) + Slope(points[0] - points[3]))
        {
            horizontal = [[0, 1], [2, 3]];
            vertical = [[3, 0], [1, 2]];
        }
        else
        {
            horizontal = [[3, 0], [1, 2]];
            vertical = [[0, 1], [2, 3]];
        }
        double vLen = (points[vertical[0][0]] - points[vertical[0][1]]).Norm + (points[vertical[1][0]] - points[vertical[1][1]]).Norm;
        double hLen = (points[horizontal[0][0]] - points[horizontal[0][1]]).Norm + (points[horizontal[1][0]] - points[horizontal[1][1]]).Norm;
        return vLen > hLen * orientationThreshold ? (horizontal[0], horizontal[1]) : (vertical[0], vertical[1]);
    }

    // CurveTextRectifier(mode="homography"): horizontal_text_process / vertical_text_process + dc_homo
    private static PaddleOcrImage Homography(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        PointD[] points)
    {
        double xmin = points.Min(p => (int)p.X), xmax = points.Max(p => (int)p.X);
        double ymin = points.Min(p => (int)p.Y), ymax = points.Max(p => (int)p.Y);
        bool horizontal = !((ymax - ymin) / (xmax - xmin) > 1.5);
        PointD[] image = points;
        if (!horizontal)
        {
            // start the ring at the second point; distances are unchanged by the 90° turn
            image = [.. Sub(points, 1, points.Length), points[0]];
        }

        int m = image.Length;
        double[] dx = new double[m - 1];
        for (int i = 1; i < m; i++) dx[i - 1] = (image[i] - image[i - 1]).Norm;
        double[] dy = new double[m / 2];
        for (int i = 0; i < m / 2; i++) dy[i] = (image[i] - image[m - 1 - i]).Norm;
        double[] segment = new double[dx.Length / 2];
        for (int i = 0; i < segment.Length; i++) segment[i] = (dx[i] + dx[dx.Length - 1 - i]) / 2;
        double segmentHeight = Math.Round(dy.Average(), MidpointRounding.ToEven);

        int pieces = m / 2 - 1;
        List<(byte[] Pixels, int W, int H)> parts = new(pieces);
        for (int i = 0; i < pieces; i++)
        {
            float ww = (float)Math.Abs(segment[i]);
            float wh = (float)segmentHeight;
            PointD[] quad = [image[i], image[i + 1], image[m - 2 - i], image[m - 1 - i]];
            for (int k = 0; k < 4; k++) quad[k] = new((float)quad[k].X, (float)quad[k].Y);
            int cw = (int)ww, ch = (int)wh;
            PointD[] dst = [new(0, 0), new(ww, 0), new(ww, wh), new(0, wh)];
            parts.Add((WarpLinear(source, width, height, stride, format, quad, dst, cw, ch), cw, ch));
        }
        int totalW = parts.Sum(p => p.W), maxH = parts.Max(p => p.H);
        if (totalW <= 0 || maxH <= 0) return PaddleOcrImage.Empty;
        byte[] stitched = new byte[checked(totalW * maxH * 3)];
        int st = 0;
        foreach ((byte[] px, int w, int h) in parts)
        {
            for (int y = 0; y < h; y++) Buffer.BlockCopy(px, y * w * 3, stitched, (y * totalW + st) * 3, w * 3);
            st += w;
        }
        if (horizontal) return new PaddleOcrImage(stitched, totalW, maxH);
        // np.rot90(image, 3): 90° clockwise
        int outWidth = maxH;
        byte[] rotated = new byte[stitched.Length];
        for (int y = 0; y < maxH; y++)
            for (int x = 0; x < totalW; x++)
            {
                int s0 = (y * totalW + x) * 3, d0 = (x * outWidth + maxH - 1 - y) * 3;
                rotated[d0] = stitched[s0];
                rotated[d0 + 1] = stitched[s0 + 1];
                rotated[d0 + 2] = stitched[s0 + 2];
            }
        return new PaddleOcrImage(rotated, outWidth, totalW);
    }

    /// <summary><c>cv2.warpPerspective(INTER_LINEAR, BORDER_CONSTANT=0)</c> of the <paramref name="src"/> quad onto <paramref name="dst"/>; BGR output.</summary>
    internal static byte[] WarpLinear(ReadOnlySpan<byte> source, int width, int height, int stride, ImagePixelFormat format,
        PointD[] src, PointD[] dst, int outWidth, int outHeight)
    {
        byte[] output = new byte[checked(Math.Max(0, outWidth) * Math.Max(0, outHeight) * 3)];
        if (outWidth <= 0 || outHeight <= 0) return output;
        double[] inv = Polygons.Invert3x3(Polygons.PerspectiveTransform(src, dst));
        int bpp = ImagePixels.BytesPerPixel(format);
        bool swap = ImagePixels.SwapRedBlue(format);
        Span<double> px = stackalloc double[3];
        for (int y = 0; y < outHeight; y++)
            for (int x = 0; x < outWidth; x++)
            {
                double w = inv[6] * x + inv[7] * y + inv[8];
                if (w == 0) continue;
                double sx = (inv[0] * x + inv[1] * y + inv[2]) / w, sy = (inv[3] * x + inv[4] * y + inv[5]) / w;
                int x0 = (int)Math.Floor(sx), y0 = (int)Math.Floor(sy);
                double fx = sx - x0, fy = sy - y0;
                px.Clear();
                for (int k = 0; k < 4; k++)
                {
                    int xx = x0 + (k & 1), yy = y0 + (k >> 1);
                    double wk = ((k & 1) != 0 ? fx : 1 - fx) * ((k >> 1) != 0 ? fy : 1 - fy);
                    if (wk == 0 || xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
                    int o = yy * stride + xx * bpp;
                    px[0] += wk * source[o + (swap ? 2 : 0)];
                    px[1] += wk * source[o + 1];
                    px[2] += wk * source[o + (swap ? 0 : 2)];
                }
                int d = (y * outWidth + x) * 3;
                for (int c = 0; c < 3; c++) output[d + c] = (byte)MathCompat.Clamp((int)Math.Round(px[c], MidpointRounding.ToEven), 0, 255);
            }
        return output;
    }
}
