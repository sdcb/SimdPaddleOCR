using Sdcb.SimdPaddleOCR;

namespace SimdPaddleOCR.Server.Inference;

/// <summary>
/// Deals the lines of one whole-page OCR run out to the layout regions, as PP-StructureV3 does
/// (<c>get_sub_regions_ocr_res</c>): text is detected on the page, where the detector sees it at the scale it
/// was trained on, instead of on each region crop, where a one-line region becomes a thin strip the detector
/// misreads. Each line goes to the region covering most of it (at least <see cref="MinCoverage"/>); lines in
/// no region are not part of the document.
/// </summary>
internal static class DocumentLines
{
    /// <summary>Share of a line that must lie inside a region for the line to belong to it.</summary>
    public const double MinCoverage = 0.4;

    // sample points across a line quad: 5 along the text, 3 across it
    private static readonly float[] Along = [0.1f, 0.3f, 0.5f, 0.7f, 0.9f];
    private static readonly float[] Across = [0.25f, 0.5f, 0.75f];

    /// <summary>
    /// The lines of each region that received any, in reading order within the region. The outlines and the
    /// lines are in the same coordinates.
    /// </summary>
    public static Dictionary<PaddleOcrLayoutRegion, List<PaddleOcrLine>> Assign(
        IEnumerable<(PaddleOcrLayoutRegion Region, (float X, float Y)[] Outline)> regions, IEnumerable<PaddleOcrLine> lines)
    {
        (PaddleOcrLayoutRegion Region, (float X, float Y)[] Outline, double Area)[] outlines =
            [.. regions.Select(r => (r.Region, r.Outline, Math.Abs(Area(r.Outline))))];
        Dictionary<PaddleOcrLayoutRegion, List<PaddleOcrLine>> result = [];
        foreach (PaddleOcrLine line in lines)
        {
            if (line.Text.Length == 0) continue;
            (float X, float Y)[] samples = Samples(line.Box);
            PaddleOcrLayoutRegion? best = null;
            double bestCoverage = 0, bestArea = 0;
            foreach (var (region, outline, area) in outlines)
            {
                double coverage = (double)samples.Count(p => Contains(outline, p.X, p.Y)) / samples.Length;
                // a tie (nested or overlapping regions) goes to the smaller, more specific region
                if (coverage > bestCoverage || (coverage == bestCoverage && coverage > 0 && area < bestArea))
                    (best, bestCoverage, bestArea) = (region, coverage, area);
            }
            if (best is null || bestCoverage < MinCoverage) continue;
            if (!result.TryGetValue(best, out List<PaddleOcrLine>? list)) result[best] = list = [];
            list.Add(line);
        }
        foreach (List<PaddleOcrLine> list in result.Values)
        {
            List<PaddleOcrLine> ordered = ReadingOrder(list);
            list.Clear();
            list.AddRange(ordered);
        }
        return result;
    }

    /// <summary>
    /// Rows along the lines' own direction (so a tilted photo keeps its rows), top to bottom, each row in
    /// text direction. Lines start a new row when they sit more than half a line height below the row's first line.
    /// </summary>
    public static List<PaddleOcrLine> ReadingOrder(IReadOnlyList<PaddleOcrLine> lines)
    {
        if (lines.Count < 2) return [.. lines];
        double angle = Median(lines.Select(l => Math.Atan2(
            (l.Box.Y2 - l.Box.Y1 + l.Box.Y3 - l.Box.Y4) / 2.0, (l.Box.X2 - l.Box.X1 + l.Box.X3 - l.Box.X4) / 2.0)));
        double height = Median(lines.Select(l => (Distance(l.Box.X1, l.Box.Y1, l.Box.X4, l.Box.Y4)
            + Distance(l.Box.X2, l.Box.Y2, l.Box.X3, l.Box.Y3)) / 2.0));
        double cos = Math.Cos(angle), sin = Math.Sin(angle);
        var keyed = lines.Select(l =>
        {
            double cx = (l.Box.X1 + l.Box.X2 + l.Box.X3 + l.Box.X4) / 4.0, cy = (l.Box.Y1 + l.Box.Y2 + l.Box.Y3 + l.Box.Y4) / 4.0;
            return (Line: l, Along: cos * cx + sin * cy, Across: -sin * cx + cos * cy);
        }).OrderBy(x => x.Across).ToList();

        List<PaddleOcrLine> ordered = new(lines.Count);
        int start = 0;
        for (int i = 1; i <= keyed.Count; i++)
        {
            if (i < keyed.Count && keyed[i].Across - keyed[start].Across <= 0.5 * height) continue;
            ordered.AddRange(keyed.GetRange(start, i - start).OrderBy(x => x.Along).Select(x => x.Line));
            start = i;
        }
        return ordered;
    }

    /// <summary>The region's mask polygon / quad, else its box corners (as the layout rectifier cuts it out).</summary>
    public static (float X, float Y)[] Outline(PaddleOcrLayoutRegion r) => r.Polygon is { Length: >= 3 } p
        ? [.. p.Select(v => (v.X, v.Y))]
        : [(r.X1, r.Y1), (r.X2, r.Y1), (r.X2, r.Y2), (r.X1, r.Y2)];

    private static (float X, float Y)[] Samples(PaddleOcrDetectionBox b)
    {
        (float X, float Y)[] r = new (float, float)[Along.Length * Across.Length];
        int k = 0;
        foreach (float v in Across)
        {
            // left and right ends of the sample row: p1 -> p4 and p2 -> p3 at v
            float lx = b.X1 + (b.X4 - b.X1) * v, ly = b.Y1 + (b.Y4 - b.Y1) * v;
            float rx = b.X2 + (b.X3 - b.X2) * v, ry = b.Y2 + (b.Y3 - b.Y2) * v;
            foreach (float u in Along) r[k++] = (lx + (rx - lx) * u, ly + (ry - ly) * u);
        }
        return r;
    }

    // even-odd ray casting
    private static bool Contains((float X, float Y)[] poly, float x, float y)
    {
        bool inside = false;
        for (int i = 0, j = poly.Length - 1; i < poly.Length; j = i++)
        {
            if ((poly[i].Y > y) != (poly[j].Y > y)
                && x < (poly[j].X - poly[i].X) * (y - poly[i].Y) / (poly[j].Y - poly[i].Y) + poly[i].X)
                inside = !inside;
        }
        return inside;
    }

    private static double Area((float X, float Y)[] p)
    {
        double a = 0;
        for (int i = 0, j = p.Length - 1; i < p.Length; j = i++) a += (double)p[j].X * p[i].Y - (double)p[i].X * p[j].Y;
        return a / 2;
    }

    private static double Distance(float x1, float y1, float x2, float y2) => Math.Sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));

    private static double Median(IEnumerable<double> values)
    {
        double[] v = [.. values.OrderBy(x => x)];
        return v[v.Length / 2];
    }
}

/// <summary>
/// The page as document OCR reads it: turned upright by whole quarter turns when PP-DocLayoutV4 finds it sideways
/// or upside down (a quarter turn the text-line pipeline cannot undo on its own, and tables cannot be read sideways),
/// otherwise the page itself (it then holds no pixels: pass the page to <see cref="Pixels"/>). Results found on
/// it map back with <see cref="ToPage(float, float)"/>.
/// </summary>
internal sealed class UprightPage
{
    private readonly int _pageWidth, _pageHeight;
    private readonly byte[]? _turned;

    private UprightPage(byte[]? turned, int width, int height, int stride, ImagePixelFormat format, int degrees, int pageWidth, int pageHeight)
    {
        (_turned, Width, Height, Stride, Format, Degrees) = (turned, width, height, stride, format, degrees);
        (_pageWidth, _pageHeight) = (pageWidth, pageHeight);
    }

    /// <summary>The upright pixels: the turned copy, or <paramref name="page"/> when the page needed no turn.</summary>
    public ReadOnlySpan<byte> Pixels(ReadOnlySpan<byte> page) => _turned is null ? page : _turned;
    public int Width { get; }
    public int Height { get; }
    public int Stride { get; }
    public ImagePixelFormat Format { get; }
    /// <summary>Counterclockwise rotation applied to the page: 0, 90, 180 or 270.</summary>
    public int Degrees { get; }

    /// <summary>
    /// The quarter turns PP-DocLayoutV4 found, gated as <see cref="PaddleOcrLayoutRectifier"/> plans them: none when
    /// the rectifier plans no correction, otherwise the rotation rounded to quarter turns.
    /// </summary>
    public static int Turns(PaddleOcrLayoutResult layout, PaddleOcrLayoutRectifier rectifier)
    {
        if (rectifier.Kind == PaddleOcrPageCorrectionKind.QuarterTurn) return rectifier.QuarterTurns * 90;
        if (rectifier.Kind != PaddleOcrPageCorrectionKind.Homography || layout.Deformation is not { } d) return 0;
        int turns = (int)Math.Round(d.RollDegrees / 90, MidpointRounding.ToEven);
        int quadrant = ((turns % 4) + 4) % 4;
        return (4 - quadrant) % 4 * 90;
    }

    public static UprightPage Create(ReadOnlySpan<byte> pixels, int width, int height, int stride, ImagePixelFormat format, int degrees)
    {
        if (degrees == 0) return new(null, width, height, stride, format, 0, width, height);
        (int w, int h) = PaddleOcrDocumentRotation.RotatedSize(width, height, degrees);
        int bpp = BytesPerPixel(format);
        byte[] turned = new byte[checked(w * h * bpp)];
        PaddleOcrDocumentRotation.Rotate(pixels, width, height, stride, format, degrees, turned);
        return new(turned, w, h, w * bpp, format, degrees, width, height);
    }

    private static int BytesPerPixel(ImagePixelFormat format) =>
        format is ImagePixelFormat.Bgra32 or ImagePixelFormat.Rgba32 ? 4 : 3;

    /// <summary>A point of the page on this upright page.</summary>
    public (float X, float Y) FromPage(float x, float y) => Degrees switch
    {
        90 => (y, _pageWidth - 1 - x),
        180 => (_pageWidth - 1 - x, _pageHeight - 1 - y),
        270 => (_pageHeight - 1 - y, x),
        _ => (x, y),
    };

    /// <summary>A point of this upright page on the page (<see cref="PaddleOcrDocumentRotation"/>'s convention).</summary>
    public (float X, float Y) ToPage(float x, float y) => Degrees switch
    {
        90 => (_pageWidth - 1 - y, x),
        180 => (_pageWidth - 1 - x, _pageHeight - 1 - y),
        270 => (y, _pageHeight - 1 - x),
        _ => (x, y),
    };

    public PaddleOcrLine ToPage(PaddleOcrLine line) =>
        Degrees == 0 ? line : PaddleOcrDocumentRotation.ToSource(line, _pageWidth, _pageHeight, Degrees);

    /// <summary>The region's outline on this upright page.</summary>
    public (float X, float Y)[] Outline(PaddleOcrLayoutRegion region) =>
        [.. DocumentLines.Outline(region).Select(p => FromPage(p.X, p.Y))];

    /// <summary>
    /// The bounding box of <paramref name="outline"/> cut out of this page (<paramref name="page"/> as for
    /// <see cref="Pixels"/>), in its pixel format, with its top-left corner; null when it has no area.
    /// </summary>
    public (byte[] Pixels, int Width, int Height, int Stride, int X, int Y)? Crop(ReadOnlySpan<byte> page, (float X, float Y)[] outline)
    {
        ReadOnlySpan<byte> pixels = Pixels(page);
        int x1 = Math.Max(0, (int)outline.Min(p => p.X)), y1 = Math.Max(0, (int)outline.Min(p => p.Y));
        int x2 = Math.Min(Width, (int)Math.Ceiling(outline.Max(p => p.X))), y2 = Math.Min(Height, (int)Math.Ceiling(outline.Max(p => p.Y)));
        int w = x2 - x1, h = y2 - y1;
        if (w < 2 || h < 2) return null;
        int bpp = BytesPerPixel(Format), rowBytes = w * bpp;
        byte[] crop = new byte[checked(rowBytes * h)];
        for (int y = 0; y < h; y++) pixels.Slice((y1 + y) * Stride + x1 * bpp, rowBytes).CopyTo(crop.AsSpan(y * rowBytes));
        return (crop, w, h, rowBytes, x1, y1);
    }
}
