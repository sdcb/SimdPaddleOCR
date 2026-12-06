using System.Numerics;
using Sdcb.SimdPaddleOCR.Geometry;

namespace Sdcb.SimdPaddleOCR;

/// <summary>Mask of detection <c>index</c> (row of the model's <c>[N, 200, 200]</c> output); non-zero = inside.</summary>
internal delegate ReadOnlySpan<float> LayoutMaskSource(int index);

/// <summary>
/// The model's masks, either one dense <c>[N, S, S]</c> buffer (the detector reads the plan's output
/// directly) or a per-index source (the unit tests replay a golden by row).
/// </summary>
internal readonly ref struct LayoutMasks
{
    private readonly LayoutMaskSource? _perIndex;
    private readonly ReadOnlySpan<float> _dense;
    private readonly int _area;

    public LayoutMasks(LayoutMaskSource source)
    {
        _perIndex = source;
        _dense = default;
        _area = 0;
    }

    public LayoutMasks(ReadOnlySpan<float> dense, int area)
    {
        _perIndex = null;
        _dense = dense;
        _area = area;
    }

    public bool IsEmpty => _perIndex is null && _dense.Length == 0;

    public ReadOnlySpan<float> Get(int index) =>
        _perIndex is not null ? _perIndex(index) : _dense.Slice(index * _area, _area);
}

/// <summary>
/// PaddleX 3.7 <c>LayoutAnalysisProcess</c> for PP-DocLayoutV3 (V4: LayoutPostprocessV4.cs) with the module defaults
/// (<c>layout_shape_mode="auto"</c>, <c>filter_overlap_boxes=True</c>, no NMS / unclip / merge).
/// Input rows are <c>[class, score, x1, y1, x2, y2, order]</c> in source pixels.
/// </summary>
internal static partial class LayoutPostprocess
{
    /// <summary>PP-DocLayoutV3 <c>label_list</c> (inference.yml), in class-id order.</summary>
    internal static readonly string[] DocLayoutV3Labels =
    [
        "abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title",
        "figure_title", "footer", "footer_image", "footnote", "formula_number", "header", "header_image",
        "image", "inline_formula", "number", "paragraph_title", "reference", "reference_content", "seal",
        "table", "text", "vertical_text", "vision_footnote",
    ];

    internal static readonly string[] SkipOrderLabels =
    [
        "figure_title", "vision_footnote", "image", "chart", "table", "header", "header_image",
        "footer", "footer_image", "footnote", "aside_text",
    ];

    private sealed class Det
    {
        public int Index;
        public int ClassId;
        public float Score;
        public double X1, Y1, X2, Y2;
        public double Order;
        public PointD[]? Polygon;
        /// <summary>PP-DocLayoutV4: the predicted corners and the detection's query index.</summary>
        public PointD[]? Quad;
        public int Query;
        public string Label = "";
        public int[] Box = [];
    }

    public static PaddleOcrLayoutRegion[] Run(ReadOnlySpan<float> boxes, int rows, LayoutMaskSource? masks,
        int maskWidth, int maskHeight, int imageWidth, int imageHeight, IReadOnlyList<string> labels,
        Func<int, float> threshold) =>
        Run(boxes, rows, masks is null ? default : new LayoutMasks(masks), maskWidth, maskHeight,
            imageWidth, imageHeight, labels, threshold);

    /// <summary>Same, with the masks as one dense <c>[N, S, S]</c> buffer (row <c>i</c> at <c>i * maskArea</c>).</summary>
    public static PaddleOcrLayoutRegion[] Run(ReadOnlySpan<float> boxes, int rows, ReadOnlySpan<float> masks,
        int maskArea, int maskWidth, int maskHeight, int imageWidth, int imageHeight, IReadOnlyList<string> labels,
        Func<int, float> threshold) =>
        Run(boxes, rows, new LayoutMasks(masks, maskArea), maskWidth, maskHeight,
            imageWidth, imageHeight, labels, threshold);

    private static PaddleOcrLayoutRegion[] Run(ReadOnlySpan<float> boxes, int rows, LayoutMasks masks,
        int maskWidth, int maskHeight, int imageWidth, int imageHeight, IReadOnlyList<string> labels,
        Func<int, float> threshold)
    {
        if (boxes.Length < rows * 7) throw new ArgumentException("Expected [N, 7] detections.", nameof(boxes));
        // boxes[:, 2:6] = np.round(...); score > threshold and class > -1
        List<Det> dets = [];
        for (int i = 0; i < rows; i++)
        {
            ReadOnlySpan<float> r = boxes.Slice(i * 7, 7);
            int cls = (int)r[0];
            if (!(r[0] > -1) || cls >= labels.Count) continue;
            if (!(r[1] > threshold(cls))) continue;
            dets.Add(new Det
            {
                Index = i, ClassId = cls, Score = r[1],
                X1 = Math.Round(r[2], MidpointRounding.ToEven), Y1 = Math.Round(r[3], MidpointRounding.ToEven),
                X2 = Math.Round(r[4], MidpointRounding.ToEven), Y2 = Math.Round(r[5], MidpointRounding.ToEven),
                Order = r[6],
            });
        }

        // filter_large_image: an "image" region covering (almost) the whole page is dropped
        if (dets.Count > 1)
        {
            double areaThreshold = imageWidth > imageHeight ? LargeImageAreaLandscape : LargeImageAreaPortrait;
            int imageIndex = IndexOf(labels, "image");
            double imageArea = (double)imageWidth * imageHeight;
            List<Det> kept = [];
            foreach (Det d in dets)
            {
                if (d.ClassId == imageIndex)
                {
                    double x1 = Math.Max(0, d.X1), y1 = Math.Max(0, d.Y1), x2 = Math.Min(imageWidth, d.X2), y2 = Math.Min(imageHeight, d.Y2);
                    if ((x2 - x1) * (y2 - y1) <= areaThreshold * imageArea) kept.Add(d);
                }
                else kept.Add(d);
            }
            if (kept.Count > 0) dets = kept;
        }
        if (dets.Count == 0) return [];

        // reading order (7th column), stable
        dets = dets.OrderBy(d => d.Order).ToList();

        if (!masks.IsEmpty)
            ExtractPolygons(dets, masks, maskWidth, maskHeight, (double)maskWidth / imageWidth, (double)maskHeight / imageHeight);

        // restructured_boxes: clip to the image, drop empty boxes, order = position + 1
        List<Det> structured = [];
        foreach (Det d in dets)
        {
            int x1 = (int)Math.Max(0, d.X1), y1 = (int)Math.Max(0, d.Y1);
            int x2 = (int)Math.Min(imageWidth, d.X2), y2 = (int)Math.Min(imageHeight, d.Y2);
            if (x2 <= x1 || y2 <= y1) continue;
            d.Box = [x1, y1, x2, y2];
            d.Label = labels[d.ClassId];
            structured.Add(d);
        }

        List<Det> filtered = FilterBoxes(structured, polygons: !masks.IsEmpty);

        PaddleOcrLayoutRegion[] result = new PaddleOcrLayoutRegion[filtered.Count];
        int order = 1;
        for (int i = 0; i < filtered.Count; i++)
        {
            Det d = filtered[i];
            int? o = null;
            if (Array.IndexOf(SkipOrderLabels, d.Label) < 0) o = order++;
            PointD[] poly = d.Polygon ?? RectFromBox(d.X1, d.Y1, d.X2, d.Y2);
            Vector2[] pts = new Vector2[poly.Length];
            for (int k = 0; k < poly.Length; k++) pts[k] = new((float)poly[k].X, (float)poly[k].Y);
            result[i] = new PaddleOcrLayoutRegion
            {
                Label = d.Label, ClassId = d.ClassId, Score = d.Score,
                X1 = d.Box[0], Y1 = d.Box[1], X2 = d.Box[2], Y2 = d.Box[3],
                Polygon = pts, Order = o,
            };
        }
        return result;
    }

    private static int IndexOf(IReadOnlyList<string> labels, string label)
    {
        for (int i = 0; i < labels.Count; i++) if (labels[i] == label) return i;
        return -1;
    }

    private static PointD[] RectFromBox(double x1, double y1, double x2, double y2)
    {
        int a = (int)x1, b = (int)y1, c = (int)x2, d = (int)y2;
        return [new(a, b), new(c, b), new(c, d), new(a, d)];
    }

    // extract_polygon_points_by_masks + _normalize_layout_polygon("auto")
    private static void ExtractPolygons(List<Det> dets, LayoutMasks masks, int maskWidth, int maskHeight,
        double scaleW, double scaleH)
    {
        // scaleW / scaleH map source pixels to mask pixels: PaddleX's scale_ratio / 4 for its 800 -> 200 masks
        // PaddleX takes max(boxes[:, 4] - boxes[:, 3]), i.e. x2 - y1 (sic), as the reference width.
        double maxBoxW = dets.Max(d => d.X2 - d.Y1);
        PointD[]? previous = null;
        foreach (Det d in dets)
        {
            int xMin = (int)d.X1, yMin = (int)d.Y1, xMax = (int)d.X2, yMax = (int)d.Y2;
            int boxW = xMax - xMin, boxH = yMax - yMin;
            PointD[] rect = RectFromBox(d.X1, d.Y1, d.X2, d.Y2);
            PointD[] chosen;
            if (boxW <= 0 || boxH <= 0) chosen = rect;
            else
            {
                int xs0 = MathCompat.Clamp((int)Math.Round(xMin * scaleW, MidpointRounding.ToEven), 0, maskWidth);
                int xs1 = MathCompat.Clamp((int)Math.Round(xMax * scaleW, MidpointRounding.ToEven), 0, maskWidth);
                int ys0 = MathCompat.Clamp((int)Math.Round(yMin * scaleH, MidpointRounding.ToEven), 0, maskHeight);
                int ys1 = MathCompat.Clamp((int)Math.Round(yMax * scaleH, MidpointRounding.ToEven), 0, maskHeight);
                int cw = xs1 - xs0, ch = ys1 - ys0;
                ReadOnlySpan<float> mask = masks.Get(d.Index);
                bool any = false;
                if (cw > 0 && ch > 0)
                {
                    for (int y = ys0; y < ys1 && !any; y++)
                        for (int x = xs0; x < xs1; x++)
                            if (mask[y * maskWidth + x] != 0) { any = true; break; }
                }
                if (!any) chosen = rect;
                else
                {
                    // cv2.resize(INTER_NEAREST) of the crop to the box size
                    byte[] resized = new byte[boxW * boxH];
                    double fx = (double)cw / boxW, fy = (double)ch / boxH;
                    for (int y = 0; y < boxH; y++)
                    {
                        int sy = Math.Min((int)Math.Floor(y * fy), ch - 1) + ys0;
                        for (int x = 0; x < boxW; x++)
                        {
                            int sx = Math.Min((int)Math.Floor(x * fx), cw - 1) + xs0;
                            resized[y * boxW + x] = mask[sy * maskWidth + sx] != 0 ? (byte)1 : (byte)0;
                        }
                    }
                    double maxAllowed = boxW > maxBoxW * 0.6 ? boxW : maxBoxW;
                    PointD[]? polygon = MaskToPolygon(resized, boxW, boxH, maxAllowed);
                    if (polygon is not null)
                        for (int k = 0; k < polygon.Length; k++) polygon[k] = new(polygon[k].X + xMin, polygon[k].Y + yMin);
                    chosen = Normalize(rect, polygon, previous);
                }
            }
            d.Polygon = chosen;
            previous = chosen;
        }
    }

    private static PointD[]? MaskToPolygon(byte[] mask, int w, int h, double maxAllowedDist)
    {
        List<IntPoint[]> contours = Contours.Find(mask, w, h, externalOnly: true);
        if (contours.Count == 0) return null;
        IntPoint[] best = contours[0];
        double bestArea = Contours.Area(best);
        for (int i = 1; i < contours.Count; i++)
        {
            double a = Contours.Area(contours[i]);
            if (a > bestArea) { bestArea = a; best = contours[i]; }
        }
        double epsilon = MaskEpsilonRatio * Contours.ArcLength(best, true);
        IntPoint[] approx = Contours.ApproxPolyClosed(best, epsilon);
        return ExtractCustomVertices(Polygons.ToPointD(approx), maxAllowedDist);
    }

    // extract_custom_vertices(polygon, max_allowed_dist, sharp_angle_thresh=45, max_dist_ratio=0.3)
    private static PointD[] ExtractCustomVertices(PointD[] poly, double maxAllowedDist)
    {
        int n = poly.Length;
        maxAllowedDist *= 0.3;
        bool[] convex = new bool[n];
        double[] angle = new double[n];
        PointD[] v1s = new PointD[n], v2s = new PointD[n];
        for (int i = 0; i < n; i++)
        {
            PointD prev = poly[(i - 1 + n) % n], cur = poly[i], next = poly[(i + 1) % n];
            PointD v1 = prev - cur, v2 = next - cur;
            PointD a = cur - prev, b = next - cur;
            convex[i] = a.X * b.Y - a.Y * b.X < 0;
            double dot = (v1.X * v2.X + v1.Y * v2.Y) / (v1.Norm * v2.Norm);
            angle[i] = Math.Acos(MathCompat.Clamp(dot, -1.0, 1.0)) * 180 / Math.PI;
            v1s[i] = v1; v2s[i] = v2;
        }

        List<int> concave = [];
        for (int i = 0; i < n; i++) if (!convex[i]) concave.Add(i);
        HashSet<int> preserve = [];
        if (concave.Count > 0)
        {
            List<int> groups = [];
            List<int> current = [concave[0]];
            for (int i = 1; i < concave.Count; i++)
            {
                if (concave[i] - concave[i - 1] == 1 || (concave[i - 1] == n - 1 && concave[i] == 0)) current.Add(concave[i]);
                else
                {
                    if (current.Count >= 2) groups.AddRange(current);
                    current = [concave[i]];
                }
            }
            if (current.Count >= 2) groups.AddRange(current);
            if (concave.Count >= 2 && concave[0] == 0 && concave[^1] == n - 1)
            {
                if (groups.Contains(0) && groups.Contains(n - 1)) preserve.UnionWith(groups);
            }
            else preserve.UnionWith(groups);
        }

        List<int> kept = [];
        for (int i = 0; i < n; i++) if (convex[i] || (preserve.Contains(i) && angle[i] >= 120)) kept.Add(i);

        List<int> final = [];
        for (int k = 0; k < kept.Count; k++)
        {
            int cur = kept[k], next = kept[(k + 1) % kept.Count];
            final.Add(cur);
            double dist = (poly[cur] - poly[next]).Norm;
            if (dist > maxAllowedDist)
            {
                List<int> intermediate = [];
                if (next > cur) for (int i = cur + 1; i < next; i++) intermediate.Add(i);
                else
                {
                    for (int i = cur + 1; i < n; i++) intermediate.Add(i);
                    for (int i = 0; i < next; i++) intermediate.Add(i);
                }
                if (intermediate.Count > 0)
                {
                    int needed = (int)Math.Ceiling(dist / maxAllowedDist) - 1;
                    if (intermediate.Count <= needed) final.AddRange(intermediate);
                    else
                    {
                        double step = (double)intermediate.Count / needed;
                        for (int i = 0; i < needed; i++) final.Add(intermediate[(int)(i * step)]);
                    }
                }
            }
        }

        int[] sorted = final.Distinct().OrderBy(i => i).ToArray();
        PointD[] result = new PointD[sorted.Length];
        for (int k = 0; k < sorted.Length; k++)
        {
            int i = sorted[k];
            PointD cur = poly[i];
            if (convex[i] && Math.Abs(angle[i] - 45) < 1)
            {
                PointD u1 = v1s[i] * (1 / v1s[i].Norm), u2 = v2s[i] * (1 / v2s[i].Norm);
                PointD dir = u1 + u2;
                dir = dir * (1 / dir.Norm);
                double dd = (v1s[i].Norm + v2s[i].Norm) / 2;
                result[k] = cur + dir * dd;
            }
            else result[k] = cur;
        }
        return result;
    }

    private static PointD[] Normalize(PointD[] rect, PointD[]? polygon, PointD[]? previous)
    {
        if (polygon is null || polygon.Length < 4) return rect;
        // PaddleX keeps the polygon as float32
        for (int i = 0; i < polygon.Length; i++) polygon[i] = new((float)polygon[i].X, (float)polygon[i].Y);
        PointD[]? quad = PolygonToQuad(polygon);
        if (quad is not null)
        {
            if (Polygons.OverlapRatio(rect, quad, OverlapMode.Union) >= 0.95) return rect;
            double polyQuad = Polygons.OverlapRatio(polygon, quad, OverlapMode.Union);
            double pre = previous is null ? 0 : Polygons.OverlapRatio(previous, rect, OverlapMode.Small);
            if (polyQuad >= 0.8 && pre < 0.01) return quad;
        }
        return polygon;
    }

    // convert_polygon_to_quad: minAreaRect corners sorted by angle around the center, rolled so the
    // corner with the smallest x + y comes first
    private static PointD[]? PolygonToQuad(PointD[] polygon)
    {
        if (polygon.Length < 3) return null;
        PointD[] q = Polygons.MinAreaRect(polygon).Corners();
        for (int i = 0; i < 4; i++) q[i] = new((float)q[i].X, (float)q[i].Y);
        double cx = (q[0].X + q[1].X + q[2].X + q[3].X) / 4, cy = (q[0].Y + q[1].Y + q[2].Y + q[3].Y) / 4;
        q = q.OrderBy(p => Math.Atan2(p.Y - cy, p.X - cx)).ToArray();
        int tl = 0;
        for (int i = 1; i < 4; i++) if (q[i].X + q[i].Y < q[tl].X + q[tl].Y) tl = i;
        PointD[] rolled = new PointD[4];
        for (int i = 0; i < 4; i++) rolled[i] = q[(i + tl) % 4];
        return rolled;
    }

    // PaddleX constants
    private const double LargeImageAreaLandscape = 0.82, LargeImageAreaPortrait = 0.93;   // filter_large_image
    private const double MaskEpsilonRatio = 0.004;   // approxPolyDP epsilon / mask contour length
    private const int MinBoxSide = 6;                // filter_boxes drops boxes narrower / lower than this
    private static readonly HashSet<string> VisualLabels = ["image", "table", "seal", "chart"];

    // filter_boxes(boxes, layout_shape_mode="auto"); with quads on every box (PP-DocLayoutV4) the
    // overlap is the quads' and the larger box is the one with the larger quad
    private static List<Det> FilterBoxes(List<Det> src, bool polygons)
    {
        List<Det> boxes = src.Where(b => b.Label != "reference").ToList();
        bool quads = boxes.Count > 0 && boxes.All(b => b.Quad is not null);
        HashSet<int> dropped = [];
        for (int i = 0; i < boxes.Count; i++)
        {
            int[] bi = boxes[i].Box;
            if (bi[2] - bi[0] < MinBoxSide || bi[3] - bi[1] < MinBoxSide) dropped.Add(i);
            for (int j = i + 1; j < boxes.Count; j++)
            {
                if (dropped.Contains(i) || dropped.Contains(j)) continue;
                double overlap = quads ? QuadOverlapSmall(boxes[i].Quad!, boxes[j].Quad!) : BoxOverlapSmall(bi, boxes[j].Box);
                string li = boxes[i].Label, lj = boxes[j].Label;
                if (li == "inline_formula" || lj == "inline_formula")
                {
                    if (overlap > 0.5)
                    {
                        if (li == "inline_formula") dropped.Add(i);
                        if (lj == "inline_formula") dropped.Add(j);
                        continue;
                    }
                }
                if (overlap > 0.7)
                {
                    if (polygons && boxes[i].Polygon is { } pi && boxes[j].Polygon is { } pj)
                    {
                        if (Polygons.OverlapRatio(pi, pj, OverlapMode.Small) < 0.7) continue;
                    }
                    double areaI = quads ? QuadArea(boxes[i].Quad!) : BoxArea(bi);
                    double areaJ = quads ? QuadArea(boxes[j].Quad!) : BoxArea(boxes[j].Box);
                    // PaddleX: two different visual classes (image / table / seal / chart) both stay
                    bool visual = VisualLabels.Contains(li) || VisualLabels.Contains(lj);
                    if (visual && li != lj)
                    {
                        bool bothVisual = VisualLabels.Contains(li) && VisualLabels.Contains(lj);
                        if ((li != "table" && lj != "table") || bothVisual) continue;
                    }
                    if (areaI >= areaJ) dropped.Add(j);
                    else dropped.Add(i);
                }
            }
        }
        List<Det> result = [];
        for (int i = 0; i < boxes.Count; i++) if (!dropped.Contains(i)) result.Add(boxes[i]);
        return result;
    }

    private static double BoxArea(int[] b) => Math.Abs((double)(b[2] - b[0]) * (b[3] - b[1]));

    private static double BoxOverlapSmall(int[] a, int[] b)
    {
        double iw = Math.Max(0, Math.Min(a[2], b[2]) - Math.Max(a[0], b[0]));
        double ih = Math.Max(0, Math.Min(a[3], b[3]) - Math.Max(a[1], b[1]));
        double inter = iw * ih;
        double reference = Math.Min(BoxArea(a), BoxArea(b));
        return reference == 0 ? 0 : inter / reference;
    }
}
