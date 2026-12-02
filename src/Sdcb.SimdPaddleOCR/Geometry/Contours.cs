namespace Sdcb.SimdPaddleOCR.Geometry;

/// <summary>Integer pixel position on a contour.</summary>
internal readonly record struct IntPoint(int X, int Y);

/// <summary>
/// Port of the parts of OpenCV's contour code the PaddleX post-processing relies on:
/// <c>cv2.findContours(..., RETR_EXTERNAL | RETR_LIST, CHAIN_APPROX_SIMPLE)</c> (Suzuki–Abe border
/// following as in <c>cvFindNextContour</c> / <c>icvFetchContour</c>, 8-bit path), <c>approxPolyDP</c>
/// (closed), <c>arcLength</c> and <c>contourArea</c>. Contours are returned in the order OpenCV
/// returns them (reverse discovery order).
/// </summary>
internal static class Contours
{
    // CV_INIT_3X3_DELTAS order: 0 right, 1 up-right, 2 up, 3 up-left, 4 left, 5 down-left, 6 down, 7 down-right.
    private static readonly int[] CodeDx = [1, 1, 0, -1, -1, -1, 0, 1];
    private static readonly int[] CodeDy = [0, -1, -1, -1, 0, 1, 1, 1];

    /// <summary>
    /// Finds contours of the non-zero pixels of <paramref name="mask"/> (<paramref name="width"/> x
    /// <paramref name="height"/>, row-major). <paramref name="externalOnly"/> = <c>RETR_EXTERNAL</c>,
    /// otherwise <c>RETR_LIST</c> (outer borders and holes).
    /// </summary>
    public static List<IntPoint[]> Find(ReadOnlySpan<byte> mask, int width, int height, bool externalOnly)
    {
        if (mask.Length < (long)width * height) throw new ArgumentException("Mask is too small.", nameof(mask));
        // findContours pads the image with a 1-pixel zero border (copyMakeBorder) and offsets by -1.
        int w = width + 2, h = height + 2;
        sbyte[] img = new sbyte[checked(w * h)];
        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<byte> row = mask.Slice(y * width, width);
            int o = (y + 1) * w + 1;
            for (int x = 0; x < width; x++) img[o + x] = row[x] != 0 ? (sbyte)1 : (sbyte)0;
        }

        int[] deltas = new int[16];
        int[] d8 = [1, -w + 1, -w, -w - 1, -1, w - 1, w, w + 1];
        for (int i = 0; i < 16; i++) deltas[i] = d8[i & 7];

        List<IntPoint[]> found = [];
        List<IntPoint> points = [];
        for (int y = 1; y < h - 1; y++)
        {
            int lnbdX = 0, lnbdY = y;
            int prev = 0;
            int rowStart = y * w;
            for (int x = 1; x < w - 1; x++)
            {
                int p = img[rowStart + x];
                if (p == prev) continue;

                bool isHole = false;
                bool start = true;
                if (!(prev == 0 && p == 1))
                {
                    // hole border: a zero right after a non-negative object pixel
                    if (p != 0 || prev < 1) start = false;
                    else isHole = true;
                }
                if (start && externalOnly && (isHole || img[lnbdY * w + lnbdX] > 0)) start = false;

                if (start)
                {
                    int ox = x - (isHole ? 1 : 0);
                    points.Clear();
                    Fetch(img, rowStart + ox, ox, y, deltas, isHole, points);
                    IntPoint[] contour = new IntPoint[points.Count];
                    for (int i = 0; i < contour.Length; i++) contour[i] = new(points[i].X - 1, points[i].Y - 1);
                    found.Add(contour);
                    // like cvFindNextContour: lnbd is left alone, scanning resumes at x + 1 with
                    // prev re-read from the (now marked) image
                    prev = img[rowStart + x];
                    continue;
                }
                prev = p;
                if ((prev & -2) != 0) { lnbdX = x; lnbdY = y; }
            }
        }
        found.Reverse();
        return found;
    }

    private static void Fetch(sbyte[] img, int i0, int x, int y, int[] deltas, bool isHole, List<IntPoint> output)
    {
        const sbyte nbd = 2;
        const sbyte rightBound = unchecked((sbyte)(2 | -128));
        int s, sEnd;
        sEnd = s = isHole ? 0 : 4;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + deltas[s];
        }
        while (img[i1] == 0 && s != sEnd);

        if (s == sEnd)
        {
            img[i0] = rightBound;
            output.Add(new(x, y));
            return;
        }

        int i3 = i0, i4;
        int prevS = s ^ 4;
        while (true)
        {
            sEnd = s;
            while (true)
            {
                i4 = i3 + deltas[++s];
                if (img[i4] != 0 || s >= 15) break;
            }
            s &= 7;
            if ((uint)(s - 1) < (uint)sEnd) img[i3] = rightBound;
            else if (img[i3] == 1) img[i3] = nbd;

            if (s != prevS)
            {
                output.Add(new(x, y));
                prevS = s;
            }
            x += CodeDx[s];
            y += CodeDy[s];

            if (i4 == i0 && i3 == i1) break;
            i3 = i4;
            s = (s + 4) & 7;
        }
    }

    /// <summary><c>cv2.arcLength(points, closed)</c>.</summary>
    public static double ArcLength(ReadOnlySpan<IntPoint> points, bool closed = true)
    {
        int n = points.Length;
        if (n <= 1) return 0;
        double sum = 0;
        int last = closed ? n - 1 : 0;
        float px = points[last].X, py = points[last].Y;
        for (int i = closed ? 0 : 1; i < n; i++)
        {
            float dx = points[i].X - px, dy = points[i].Y - py;
            sum += MathF.Sqrt(dx * dx + dy * dy);
            px = points[i].X; py = points[i].Y;
        }
        return sum;
    }

    /// <summary><c>cv2.contourArea(points)</c> (absolute value).</summary>
    public static double Area(ReadOnlySpan<IntPoint> points)
    {
        int n = points.Length;
        if (n < 3) return 0;
        double a = 0;
        IntPoint prev = points[n - 1];
        for (int i = 0; i < n; i++)
        {
            a += (double)prev.X * points[i].Y - (double)prev.Y * points[i].X;
            prev = points[i];
        }
        return Math.Abs(a * 0.5);
    }

    /// <summary><c>cv2.approxPolyDP(points, epsilon, closed=True)</c>, OpenCV's iterative Douglas–Peucker.</summary>
    public static IntPoint[] ApproxPolyClosed(ReadOnlySpan<IntPoint> src, double eps)
    {
        int count = src.Length;
        if (count == 0) return [];
        IntPoint[] dst = new IntPoint[count];
        Stack<(int Start, int End)> stack = new();
        const int initIters = 3;
        int pos = 0, newCount = 0;
        (int Start, int End) slice = (0, 0), rightSlice = (0, 0);
        IntPoint startPt = new(-1000000, -1000000), endPt, pt;
        bool leEps = false;
        eps *= eps;

        IntPoint Read(ReadOnlySpan<IntPoint> a, ref int p, int c) { IntPoint v = a[p]; if (++p >= c) p = 0; return v; }

        rightSlice.Start = 0;
        for (int i = 0; i < initIters; i++)
        {
            double maxDist = 0;
            pos = (pos + rightSlice.Start) % count;
            startPt = Read(src, ref pos, count);
            for (int j = 1; j < count; j++)
            {
                pt = Read(src, ref pos, count);
                double dx = pt.X - startPt.X, dy = pt.Y - startPt.Y;
                double dist = dx * dx + dy * dy;
                if (dist > maxDist) { maxDist = dist; rightSlice.Start = j; }
            }
            leEps = maxDist <= eps;
        }

        if (!leEps)
        {
            rightSlice.End = slice.Start = pos % count;
            slice.End = rightSlice.Start = (rightSlice.Start + slice.Start) % count;
            stack.Push(rightSlice);
            stack.Push(slice);
        }
        else dst[newCount++] = startPt;

        while (stack.Count > 0)
        {
            slice = stack.Pop();
            endPt = src[slice.End];
            pos = slice.Start;
            startPt = Read(src, ref pos, count);
            if (pos != slice.End)
            {
                double dx = endPt.X - startPt.X, dy = endPt.Y - startPt.Y, maxDist = 0;
                while (pos != slice.End)
                {
                    pt = Read(src, ref pos, count);
                    double dist = Math.Abs((pt.Y - startPt.Y) * dx - (pt.X - startPt.X) * dy);
                    if (dist > maxDist)
                    {
                        maxDist = dist;
                        rightSlice.Start = (pos + count - 1) % count;
                    }
                }
                leEps = maxDist * maxDist <= eps * (dx * dx + dy * dy);
            }
            else
            {
                leEps = true;
                startPt = src[slice.Start];
            }

            if (leEps) dst[newCount++] = startPt;
            else
            {
                rightSlice.End = slice.End;
                slice.End = rightSlice.Start;
                stack.Push(rightSlice);
                stack.Push(slice);
            }
        }

        // final clean-up: drop points on (almost) straight lines
        count = newCount;
        pos = count - 1;
        startPt = Read(dst, ref pos, count);
        int wpos = pos;
        pt = Read(dst, ref pos, count);
        for (int i = 0; i < count && newCount > 2; i++)
        {
            endPt = Read(dst, ref pos, count);
            double dx = endPt.X - startPt.X, dy = endPt.Y - startPt.Y;
            double dist = Math.Abs((pt.X - startPt.X) * dy - (pt.Y - startPt.Y) * dx);
            double successive = (pt.X - startPt.X) * (double)(endPt.X - pt.X) + (pt.Y - startPt.Y) * (double)(endPt.Y - pt.Y);
            if (dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0 && dy != 0 && successive >= 0)
            {
                newCount--;
                dst[wpos] = startPt = endPt;
                if (++wpos >= count) wpos = 0;
                pt = Read(dst, ref pos, count);
                i++;
                continue;
            }
            dst[wpos] = startPt = pt;
            if (++wpos >= count) wpos = 0;
            pt = endPt;
        }
        Array.Resize(ref dst, newCount);
        return dst;
    }
}
