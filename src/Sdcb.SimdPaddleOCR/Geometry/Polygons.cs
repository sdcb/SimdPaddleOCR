namespace Sdcb.SimdPaddleOCR.Geometry;

internal readonly record struct PointD(double X, double Y)
{
    public static PointD operator +(PointD a, PointD b) => new(a.X + b.X, a.Y + b.Y);
    public static PointD operator -(PointD a, PointD b) => new(a.X - b.X, a.Y - b.Y);
    public static PointD operator *(PointD a, double s) => new(a.X * s, a.Y * s);
    public double Norm => Math.Sqrt(X * X + Y * Y);
}

/// <summary>Rotated rectangle as <c>cv2.minAreaRect</c> returns it (size is width, height).</summary>
internal readonly record struct RotatedRect(PointD Center, double Width, double Height, PointD AxisU, PointD AxisV)
{
    /// <summary>The four corners (<c>cv2.boxPoints</c>; order is not significant for the callers).</summary>
    public PointD[] Corners()
    {
        PointD u = AxisU * (Width / 2), v = AxisV * (Height / 2);
        return [Center - u - v, Center + u - v, Center + u + v, Center - u + v];
    }
}

/// <summary>Polygon helpers used by the 3.0 post-processing (Shapely / OpenCV equivalents).</summary>
internal static class Polygons
{
    public static PointD[] ToPointD(ReadOnlySpan<IntPoint> p)
    {
        PointD[] r = new PointD[p.Length];
        for (int i = 0; i < p.Length; i++) r[i] = new(p[i].X, p[i].Y);
        return r;
    }

    /// <summary>Signed shoelace area (positive = counter-clockwise in a y-up frame).</summary>
    public static double SignedArea(ReadOnlySpan<PointD> p)
    {
        int n = p.Length;
        if (n < 3) return 0;
        double a = 0;
        PointD prev = p[n - 1];
        for (int i = 0; i < n; i++)
        {
            a += prev.X * p[i].Y - prev.Y * p[i].X;
            prev = p[i];
        }
        return a * 0.5;
    }

    public static double Area(ReadOnlySpan<PointD> p) => Math.Abs(SignedArea(p));

    public static double Perimeter(ReadOnlySpan<PointD> p)
    {
        double sum = 0;
        for (int i = 0; i < p.Length; i++) sum += (p[(i + 1) % p.Length] - p[i]).Norm;
        return sum;
    }

    /// <summary>Andrew's monotone chain; counter-clockwise (y-up), no collinear points.</summary>
    public static PointD[] ConvexHull(ReadOnlySpan<PointD> points)
    {
        PointD[] p = points.ToArray();
        Array.Sort(p, static (a, b) => a.X != b.X ? a.X.CompareTo(b.X) : a.Y.CompareTo(b.Y));
        int n = p.Length;
        if (n < 3) return p;
        PointD[] h = new PointD[2 * n];
        int k = 0;
        for (int i = 0; i < n; i++)
        {
            while (k >= 2 && Cross(h[k - 2], h[k - 1], p[i]) <= 0) k--;
            h[k++] = p[i];
        }
        for (int i = n - 2, t = k + 1; i >= 0; i--)
        {
            while (k >= t && Cross(h[k - 2], h[k - 1], p[i]) <= 0) k--;
            h[k++] = p[i];
        }
        Array.Resize(ref h, Math.Max(1, k - 1));
        return h;
    }

    public static double Cross(PointD o, PointD a, PointD b) => (a.X - o.X) * (b.Y - o.Y) - (a.Y - o.Y) * (b.X - o.X);

    /// <summary><c>cv2.minAreaRect</c>: minimum-area enclosing rectangle (rotating calipers over the hull edges).</summary>
    public static RotatedRect MinAreaRect(ReadOnlySpan<PointD> points)
    {
        PointD[] hull = ConvexHull(points);
        if (hull.Length == 0) return default;
        if (hull.Length == 1) return new(hull[0], 0, 0, new(1, 0), new(0, 1));
        double best = double.MaxValue;
        RotatedRect result = default;
        for (int i = 0; i < hull.Length; i++)
        {
            PointD e = hull[(i + 1) % hull.Length] - hull[i];
            double len = e.Norm;
            if (len == 0) continue;
            PointD u = e * (1 / len), v = new(-u.Y, u.X);
            double minU = double.MaxValue, maxU = double.MinValue, minV = double.MaxValue, maxV = double.MinValue;
            foreach (PointD q in hull)
            {
                double pu = q.X * u.X + q.Y * u.Y, pv = q.X * v.X + q.Y * v.Y;
                if (pu < minU) minU = pu;
                if (pu > maxU) maxU = pu;
                if (pv < minV) minV = pv;
                if (pv > maxV) maxV = pv;
            }
            double area = (maxU - minU) * (maxV - minV);
            if (area < best - 1e-9)
            {
                best = area;
                double cu = (minU + maxU) / 2, cv = (minV + maxV) / 2;
                PointD c = new(u.X * cu + v.X * cv, u.Y * cu + v.Y * cv);
                result = new(c, maxU - minU, maxV - minV, u, v);
            }
        }
        return result;
    }

    /// <summary>
    /// PaddleOCR <c>get_mini_boxes</c> ordering of the <c>minAreaRect</c> corners: top-left, top-right,
    /// bottom-right, bottom-left (sorted by x, then split by y), plus the shorter side.
    /// </summary>
    public static (PointD[] Box, double ShortSide) MiniBox(ReadOnlySpan<PointD> points)
    {
        RotatedRect r = MinAreaRect(points);
        PointD[] c = r.Corners();
        Array.Sort(c, static (a, b) => a.X.CompareTo(b.X));
        int i1, i2, i3, i4;
        if (c[1].Y > c[0].Y) { i1 = 0; i4 = 1; } else { i1 = 1; i4 = 0; }
        if (c[3].Y > c[2].Y) { i2 = 2; i3 = 3; } else { i2 = 3; i3 = 2; }
        return ([c[i1], c[i2], c[i3], c[i4]], Math.Min(r.Width, r.Height));
    }

    /// <summary>
    /// Area of the intersection of two simple polygons. Exact when <paramref name="clip"/> is convex
    /// (Sutherland–Hodgman); otherwise the convex hull of <paramref name="clip"/> is used.
    /// </summary>
    public static double IntersectionArea(ReadOnlySpan<PointD> subject, ReadOnlySpan<PointD> clip)
    {
        if (subject.Length < 3 || clip.Length < 3) return 0;
        PointD[] c = IsConvex(clip) ? clip.ToArray() : ConvexHull(clip);
        if (c.Length < 3) return 0;
        if (SignedArea(c) < 0) Array.Reverse(c);
        List<PointD> output = new(subject.ToArray()), input = new();
        for (int i = 0; i < c.Length && output.Count > 0; i++)
        {
            (input, output) = (output, input);
            output.Clear();
            PointD a = c[i], b = c[(i + 1) % c.Length];
            for (int j = 0; j < input.Count; j++)
            {
                PointD p = input[j], q = input[(j + 1) % input.Count];
                bool pIn = Cross(a, b, p) >= 0, qIn = Cross(a, b, q) >= 0;
                if (pIn)
                {
                    output.Add(p);
                    if (!qIn) output.Add(Intersect(a, b, p, q));
                }
                else if (qIn) output.Add(Intersect(a, b, p, q));
            }
        }
        return output.Count < 3 ? 0 : Area(output.ToArray());
    }

    private static PointD Intersect(PointD a, PointD b, PointD p, PointD q)
    {
        double a1 = Cross(a, b, p), a2 = Cross(a, b, q);
        double t = a1 / (a1 - a2);
        return p + (q - p) * t;
    }

    public static bool IsConvex(ReadOnlySpan<PointD> p)
    {
        int n = p.Length;
        if (n < 3) return false;
        int sign = 0;
        for (int i = 0; i < n; i++)
        {
            double c = Cross(p[i], p[(i + 1) % n], p[(i + 2) % n]);
            if (c == 0) continue;
            int s = c > 0 ? 1 : -1;
            if (sign == 0) sign = s;
            else if (s != sign) return false;
        }
        return true;
    }

    /// <summary>Shapely-like overlap ratio of two polygons: intersection over union / smaller / larger area.</summary>
    public static double OverlapRatio(ReadOnlySpan<PointD> a, ReadOnlySpan<PointD> b, OverlapMode mode)
    {
        // clip by the convex one when there is one
        double inter = IsConvex(b) ? IntersectionArea(a, b) : IsConvex(a) ? IntersectionArea(b, a) : IntersectionArea(a, b);
        double areaA = Area(a), areaB = Area(b);
        double denominator = mode switch
        {
            OverlapMode.Union => areaA + areaB - inter,
            OverlapMode.Small => Math.Min(areaA, areaB),
            _ => Math.Max(areaA, areaB),
        };
        return denominator <= 0 ? 0 : inter / denominator;
    }

    /// <summary>True when no two non-adjacent edges cross (Shapely <c>is_valid</c> for a single ring).</summary>
    public static bool IsSimple(ReadOnlySpan<PointD> p)
    {
        int n = p.Length;
        if (n < 3) return false;
        if (Area(p) == 0) return false;
        for (int i = 0; i < n; i++)
        {
            PointD a = p[i], b = p[(i + 1) % n];
            for (int j = i + 1; j < n; j++)
            {
                if (j == i || (j + 1) % n == i || (i + 1) % n == j) continue;
                PointD c = p[j], d = p[(j + 1) % n];
                if (SegmentsIntersect(a, b, c, d)) return false;
            }
        }
        return true;
    }

    private static bool SegmentsIntersect(PointD a, PointD b, PointD c, PointD d)
    {
        double d1 = Cross(c, d, a), d2 = Cross(c, d, b), d3 = Cross(a, b, c), d4 = Cross(a, b, d);
        if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
        return (d1 == 0 && OnSegment(c, d, a)) || (d2 == 0 && OnSegment(c, d, b)) ||
            (d3 == 0 && OnSegment(a, b, c)) || (d4 == 0 && OnSegment(a, b, d));
    }

    private static bool OnSegment(PointD a, PointD b, PointD p) =>
        Math.Min(a.X, b.X) <= p.X && p.X <= Math.Max(a.X, b.X) && Math.Min(a.Y, b.Y) <= p.Y && p.Y <= Math.Max(a.Y, b.Y);

    /// <summary>
    /// Mean of <paramref name="map"/> over the pixels covered by the polygon (PaddleOCR
    /// <c>box_score_fast</c>: bounding box of the points, <c>cv2.fillPoly</c> mask, <c>cv2.mean</c>).
    /// </summary>
    public static float MeanInPolygon(ReadOnlySpan<float> map, int width, int height, ReadOnlySpan<IntPoint> poly)
    {
        int xmin = int.MaxValue, xmax = int.MinValue, ymin = int.MaxValue, ymax = int.MinValue;
        foreach (IntPoint q in poly)
        {
            if (q.X < xmin) xmin = q.X;
            if (q.X > xmax) xmax = q.X;
            if (q.Y < ymin) ymin = q.Y;
            if (q.Y > ymax) ymax = q.Y;
        }
        xmin = MathCompat.Clamp(xmin, 0, width - 1); xmax = MathCompat.Clamp(xmax, 0, width - 1);
        ymin = MathCompat.Clamp(ymin, 0, height - 1); ymax = MathCompat.Clamp(ymax, 0, height - 1);
        double sum = 0;
        long count = 0;
        List<double> xs = new();
        bool[] seen = new bool[xmax - xmin + 1];
        for (int y = ymin; y <= ymax; y++)
        {
            int row = y * width;
            ScanRow(poly, y, xmin, xmax, seen, xs);
            for (int x = xmin; x <= xmax; x++)
            {
                if (!seen[x - xmin]) continue;
                sum += map[row + x];
                count++;
            }
        }
        return count == 0 ? 0 : (float)(sum / count);
    }

    /// <summary>
    /// <c>cv2.fillPoly(mask, [poly], 1)</c> (8-connected, no shift) onto a <paramref name="width"/> x
    /// <paramref name="height"/> mask, ported from OpenCV 4.10 <c>drawing.cpp</c> (the version PaddleX
    /// runs with): the outline drawn with <c>Line</c>, then the scanline fill of
    /// <c>FillEdgeCollection</c>, both in OpenCV's 16.16 fixed point. true = covered.
    /// </summary>
    public static bool[] FillMask(ReadOnlySpan<IntPoint> poly, int width, int height)
    {
        const int Shift = 16;
        const long Half = 1L << (Shift - 1);
        bool[] mask = new bool[checked(width * height)];
        int n = poly.Length;
        if (n == 0 || width <= 0 || height <= 0) return mask;

        // CollectPolyEdges
        var edges = new List<(int Y0, int Y1, long X, long Dx)>(n);
        IntPoint p0 = poly[n - 1];
        for (int i = 0; i < n; p0 = poly[i], i++)
        {
            IntPoint p1 = poly[i];
            long t0x = p0.X, t0y = p0.Y, t1x = p1.X, t1y = p1.Y;
            DrawLine(mask, width, height, t0x, t0y, t1x, t1y);
            long c0x = ((long)p0.X << Shift) + Half, c0y = p0.Y, c1x = ((long)p1.X << Shift) + Half, c1y = p1.Y;
            if ((ulong)t0x >= (ulong)width || (ulong)t1x >= (ulong)width || (ulong)t0y >= (ulong)height || (ulong)t1y >= (ulong)height)
            {
                // the clipped endpoints make a more accurate edge (and, in 4.10, lose the half-pixel offset)
                c0x = (long)p0.X << Shift; c1x = (long)p1.X << Shift;
                ClipLine(width, height, ref t0x, ref t0y, ref t1x, ref t1y);
                t0x = (int)t0x; t0y = (int)t0y; t1x = (int)t1x; t1y = (int)t1y;
                if (t0y != t1y)
                {
                    c0y = t0y; c1y = t1y;
                    c0x = t0x << Shift; c1x = t1x << Shift;
                }
            }
            if (p0.Y == p1.Y) continue;
            long dx = (c1x - c0x) / (c1y - c0y);
            edges.Add(p0.Y < p1.Y
                ? (p0.Y, p1.Y, c0x + (p0.Y - c0y) * dx, dx)
                : (p1.Y, p0.Y, c1x + (p1.Y - c1y) * dx, dx));
        }

        // FillEdgeCollection (delta 0 for non-antialiased lines in 4.10): span floor(left)..floor(right)
        if (edges.Count < 2) return mask;
        int yMin = int.MaxValue, yMax = int.MinValue;
        long xMin = long.MaxValue, xMax = long.MinValue;
        foreach (var e in edges)
        {
            long xEnd = e.X + (e.Y1 - e.Y0) * e.Dx;
            yMin = Math.Min(yMin, e.Y0); yMax = Math.Max(yMax, e.Y1);
            xMin = Math.Min(xMin, Math.Min(e.X, xEnd)); xMax = Math.Max(xMax, Math.Max(e.X, xEnd));
        }
        if (yMax < 0 || yMin >= height || xMax < 0 || xMin >= ((long)width << Shift)) return mask;
        yMax = Math.Min(yMax, height);
        List<long> xs = new(edges.Count);
        for (int y = Math.Max(yMin, 0); y < yMax; y++)
        {
            xs.Clear();
            foreach (var e in edges)
                if (e.Y0 <= y && y < e.Y1) xs.Add(e.X + (y - e.Y0) * e.Dx);
            xs.Sort();
            for (int k = 0; k + 1 < xs.Count; k += 2)
            {
                long x1 = xs[k] >> Shift, x2 = xs[k + 1] >> Shift;
                if (x1 >= width || x2 < 0) continue;
                x1 = Math.Max(x1, 0); x2 = Math.Min(x2, width - 1);
                for (long x = x1; x <= x2; x++) mask[y * width + x] = true;
            }
        }
        return mask;
    }

    // cv::Line via LineIterator (8-connected, left to right, clipped to the image)
    private static void DrawLine(bool[] mask, int width, int height, long x1, long y1, long x2, long y2)
    {
        if ((ulong)x1 >= (ulong)width || (ulong)x2 >= (ulong)width || (ulong)y1 >= (ulong)height || (ulong)y2 >= (ulong)height)
        {
            if (!ClipLine(width, height, ref x1, ref y1, ref x2, ref y2)) return;
            x1 = (int)x1; y1 = (int)y1; x2 = (int)x2; y2 = (int)y2;
        }
        long dx = x2 - x1, dy = y2 - y1, deltaX = 1, deltaY = 1;
        if (dx < 0)
        {
            dx = -dx; dy = -dy;
            x1 = x2; y1 = y2;
        }
        if (dy < 0) { dy = -dy; deltaY = -1; }
        bool vert = dy > dx;
        if (vert) { (dx, dy) = (dy, dx); (deltaX, deltaY) = (deltaY, deltaX); }
        long err = dx - (dy + dy), plusDelta = dx + dx, minusDelta = -(dy + dy);
        // per step: always move along the major axis, and along the minor one when err < 0
        long minorX = vert ? deltaY : 0, minorY = vert ? 0 : deltaY, majorX = vert ? 0 : deltaX, majorY = vert ? deltaX : 0;
        long x = x1, y = y1;
        for (long i = 0, count = dx + 1; i < count; i++)
        {
            mask[y * width + x] = true;
            bool minor = err < 0;
            err += minusDelta + (minor ? plusDelta : 0);
            x += majorX + (minor ? minorX : 0);
            y += majorY + (minor ? minorY : 0);
        }
    }

    // cv::clipLine(Size2l, ...): moves the endpoints onto the image; false when the line misses it
    private static bool ClipLine(long width, long height, ref long x1, ref long y1, ref long x2, ref long y2)
    {
        long right = width - 1, bottom = height - 1;
        int c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0) + (y1 < 0 ? 4 : 0) + (y1 > bottom ? 8 : 0);
        int c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0) + (y2 < 0 ? 4 : 0) + (y2 > bottom ? 8 : 0);
        if ((c1 & c2) == 0 && (c1 | c2) != 0)
        {
            long a;
            if ((c1 & 12) != 0)
            {
                a = c1 < 8 ? 0 : bottom;
                x1 += (long)((double)(a - y1) * (x2 - x1) / (y2 - y1));
                y1 = a;
                c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0);
            }
            if ((c2 & 12) != 0)
            {
                a = c2 < 8 ? 0 : bottom;
                x2 += (long)((double)(a - y2) * (x2 - x1) / (y2 - y1));
                y2 = a;
                c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0);
            }
            if ((c1 & c2) == 0 && (c1 | c2) != 0)
            {
                if (c1 != 0)
                {
                    a = c1 == 1 ? 0 : right;
                    y1 += (long)((double)(a - x1) * (y2 - y1) / (x2 - x1));
                    x1 = a;
                    c1 = 0;
                }
                if (c2 != 0)
                {
                    a = c2 == 1 ? 0 : right;
                    y2 += (long)((double)(a - x2) * (y2 - y1) / (x2 - x1));
                    x2 = a;
                    c2 = 0;
                }
            }
        }
        return (c1 | c2) == 0;
    }

    /// <summary>
    /// Pixels <paramref name="xmin"/>..<paramref name="xmax"/> of row <paramref name="y"/> covered by the
    /// polygon (into <c>seen[x - xmin]</c>): the scanline spans plus the outline, inclusive like
    /// <c>cv2.fillPoly</c>.
    /// </summary>
    private static void ScanRow(ReadOnlySpan<IntPoint> poly, int y, int xmin, int xmax, bool[] seen, List<double> xs)
    {
        int n = poly.Length;
        xs.Clear();
        for (int i = 0; i < n; i++)
        {
            IntPoint a = poly[i], b = poly[(i + 1) % n];
            if (a.Y == b.Y) continue;
            if ((y >= Math.Min(a.Y, b.Y)) && (y < Math.Max(a.Y, b.Y)))
                xs.Add(a.X + (double)(y - a.Y) * (b.X - a.X) / (b.Y - a.Y));
        }
        xs.Sort();
        Array.Clear(seen, 0, xmax - xmin + 1);
        for (int k = 0; k + 1 < xs.Count; k += 2)
        {
            int x0 = Math.Max(xmin, (int)Math.Round(xs[k])), x1 = Math.Min(xmax, (int)Math.Round(xs[k + 1]));
            for (int x = x0; x <= x1; x++) seen[x - xmin] = true;
        }
        // boundary pixels (the polygon outline) are filled too
        for (int i = 0; i < n; i++)
        {
            IntPoint a = poly[i], b = poly[(i + 1) % n];
            if (y < Math.Min(a.Y, b.Y) || y > Math.Max(a.Y, b.Y)) continue;
            if (a.Y == b.Y)
            {
                for (int x = Math.Max(xmin, Math.Min(a.X, b.X)); x <= Math.Min(xmax, Math.Max(a.X, b.X)); x++) seen[x - xmin] = true;
            }
            else
            {
                int x = (int)Math.Round(a.X + (double)(y - a.Y) * (b.X - a.X) / (b.Y - a.Y));
                if (x >= xmin && x <= xmax) seen[x - xmin] = true;
            }
        }
    }

    /// <summary>
    /// <c>cv2.getPerspectiveTransform(src, dst)</c>: the 3x3 homography (row-major, h22 = 1) mapping
    /// the four <paramref name="src"/> points to <paramref name="dst"/>.
    /// </summary>
    public static double[] PerspectiveTransform(ReadOnlySpan<PointD> src, ReadOnlySpan<PointD> dst)
    {
        double[,] a = new double[8, 9];
        for (int i = 0; i < 4; i++)
        {
            a[i, 0] = a[i + 4, 3] = src[i].X;
            a[i, 1] = a[i + 4, 4] = src[i].Y;
            a[i, 2] = a[i + 4, 5] = 1;
            a[i, 6] = -src[i].X * dst[i].X;
            a[i, 7] = -src[i].Y * dst[i].X;
            a[i + 4, 6] = -src[i].X * dst[i].Y;
            a[i + 4, 7] = -src[i].Y * dst[i].Y;
            a[i, 8] = dst[i].X;
            a[i + 4, 8] = dst[i].Y;
        }
        for (int c = 0; c < 8; c++)
        {
            int pivot = c;
            for (int r = c + 1; r < 8; r++) if (Math.Abs(a[r, c]) > Math.Abs(a[pivot, c])) pivot = r;
            if (a[pivot, c] == 0) throw new InvalidOperationException("Degenerate perspective transform.");
            if (pivot != c) for (int k = 0; k < 9; k++) (a[c, k], a[pivot, k]) = (a[pivot, k], a[c, k]);
            for (int r = 0; r < 8; r++)
            {
                if (r == c) continue;
                double f = a[r, c] / a[c, c];
                if (f == 0) continue;
                for (int k = c; k < 9; k++) a[r, k] -= f * a[c, k];
            }
        }
        double[] m = new double[9];
        for (int i = 0; i < 8; i++) m[i] = a[i, 8] / a[i, i];
        m[8] = 1;
        return m;
    }

    public static double[] Invert3x3(double[] m)
    {
        double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
        double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
        double det = a * A + b * B + c * C;
        if (det == 0) throw new InvalidOperationException("Singular transform.");
        double s = 1 / det;
        return
        [
            A * s, -(b * i - c * h) * s, (b * f - c * e) * s,
            B * s, (a * i - c * g) * s, -(a * f - c * d) * s,
            C * s, -(a * h - b * g) * s, (a * e - b * d) * s,
        ];
    }
}

internal enum OverlapMode { Union, Small, Large }
