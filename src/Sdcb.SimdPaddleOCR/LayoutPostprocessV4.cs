using System.Numerics;
using Sdcb.SimdPaddleOCR.Geometry;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// PaddleX 3.8 <c>LayoutAnalysisProcess</c> for PP-DocLayoutV4 with the module defaults
/// (<c>layout_shape_mode="auto"</c>, <c>filter_overlap_boxes=True</c>, no NMS / unclip / merge /
/// formula split). Input rows are <c>[class, score, x1, y1, x2, y2, x3, y3, x4, y4]</c> (a quad in
/// source pixels); the reading order is decoded here from the query indices and the two relation
/// matrices (D²RO, <c>compute_reading_order</c>).
/// </summary>
internal static partial class LayoutPostprocess
{
    public const int V4RowLength = 10;

    /// <param name="boxes">The <c>[N, 10]</c> detections.</param>
    /// <param name="rows">Detections to read (the model's count).</param>
    /// <param name="queryIndex">Query index of each detection row (<c>[N]</c>).</param>
    /// <param name="relative">Global precedence logits, <c>[Q, Q]</c> row-major.</param>
    /// <param name="successor">Direct successor logits, <c>[Q, Q]</c> row-major.</param>
    /// <param name="queries">Q.</param>
    /// <param name="imageWidth">Source image width (boxes are clamped to it).</param>
    /// <param name="imageHeight">Source image height.</param>
    /// <param name="labels">Class names in class-id order.</param>
    /// <param name="threshold">Score threshold per class id.</param>
    public static PaddleOcrLayoutRegion[] RunV4(ReadOnlySpan<float> boxes, int rows, ReadOnlySpan<float> queryIndex,
        ReadOnlySpan<float> relative, ReadOnlySpan<float> successor, int queries,
        int imageWidth, int imageHeight, IReadOnlyList<string> labels, Func<int, float> threshold)
    {
        if (boxes.Length < (long)rows * V4RowLength) throw new ArgumentException("Expected [N, 10] detections.", nameof(boxes));
        if (queryIndex.Length < rows) throw new ArgumentException("Expected one query index per detection.", nameof(queryIndex));
        long q2 = (long)queries * queries;
        if (relative.Length < q2 || successor.Length < q2) throw new ArgumentException("Expected [Q, Q] relation matrices.");

        // _split_quad (axis-aligned box of the quad), np.round, then score > threshold and class > -1
        List<Det> dets = [];
        for (int i = 0; i < rows; i++)
        {
            ReadOnlySpan<float> r = boxes.Slice(i * V4RowLength, V4RowLength);
            int cls = (int)r[0];
            if (!(r[0] > -1) || cls >= labels.Count) continue;
            if (!(r[1] > threshold(cls))) continue;
            PointD[] quad = new PointD[4];
            float minX = r[2], minY = r[3], maxX = r[2], maxY = r[3];
            for (int k = 0; k < 4; k++)
            {
                float x = r[2 + 2 * k], y = r[3 + 2 * k];
                quad[k] = new(x, y);
                minX = Math.Min(minX, x); minY = Math.Min(minY, y);
                maxX = Math.Max(maxX, x); maxY = Math.Max(maxY, y);
            }
            int query = (int)queryIndex[i];
            if (query < 0 || query >= queries) throw new InvalidDataException($"Query index {query} is outside 0..{queries - 1}.");
            dets.Add(new Det
            {
                Index = i, ClassId = cls, Score = r[1],
                X1 = Math.Round(minX, MidpointRounding.ToEven), Y1 = Math.Round(minY, MidpointRounding.ToEven),
                X2 = Math.Round(maxX, MidpointRounding.ToEven), Y2 = Math.Round(maxY, MidpointRounding.ToEven),
                Query = query, Quad = quad,
            });
        }
        if (dets.Count == 0) return [];

        int[] order = ReadingOrder.Decode(dets.Select(d => d.Query).ToArray(), relative, successor, queries);
        for (int i = 0; i < dets.Count; i++) dets[i].Order = order[i];

        // filter_large_image on the quads' areas
        if (dets.Count > 1)
        {
            double areaThreshold = (imageWidth > imageHeight ? LargeImageAreaLandscape : LargeImageAreaPortrait) * imageWidth * imageHeight;
            int imageIndex = IndexOf(labels, "image");
            List<Det> kept = dets.Where(d => d.ClassId != imageIndex || QuadArea(d.Quad!) <= areaThreshold).ToList();
            if (kept.Count > 0) dets = kept;
        }

        // reading order, stable (a query detected under two classes has one rank)
        dets = dets.OrderBy(d => d.Order).ToList();

        // restructured_boxes: clip the box to the image, drop empty ones; the quad stays as predicted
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

        List<Det> filtered = FilterBoxes(structured, polygons: false);
        PaddleOcrLayoutRegion[] result = new PaddleOcrLayoutRegion[filtered.Count];
        int next = 1;
        for (int i = 0; i < filtered.Count; i++)
        {
            Det d = filtered[i];
            int? o = Array.IndexOf(SkipOrderLabels, d.Label) < 0 ? next++ : null;
            Vector2[] pts = new Vector2[4];
            for (int k = 0; k < 4; k++) pts[k] = new((float)d.Quad![k].X, (float)d.Quad[k].Y);
            result[i] = new PaddleOcrLayoutRegion
            {
                Label = d.Label, ClassId = d.ClassId, Score = d.Score,
                X1 = d.Box[0], Y1 = d.Box[1], X2 = d.Box[2], Y2 = d.Box[3],
                Polygon = pts, Order = o,
            };
        }
        return result;
    }

    /// <summary>Shoelace area of the four corners as predicted (PaddleX <c>quad_area</c>).</summary>
    private static double QuadArea(PointD[] q)
    {
        double a = 0;
        for (int i = 0; i < 4; i++)
        {
            int j = (i + 1) % 4;
            a += q[i].X * q[j].Y - q[j].X * q[i].Y;
        }
        return Math.Abs(a) / 2;
    }

    /// <summary>
    /// Intersection of two quads relative to the smaller one (PaddleX <c>_quad_intersection</c> over
    /// the smaller polygon area): 0 when their bounding boxes do not overlap.
    /// </summary>
    private static double QuadOverlapSmall(PointD[] a, PointD[] b)
    {
        double ax1 = a.Min(p => p.X), ay1 = a.Min(p => p.Y), ax2 = a.Max(p => p.X), ay2 = a.Max(p => p.Y);
        double bx1 = b.Min(p => p.X), by1 = b.Min(p => p.Y), bx2 = b.Max(p => p.X), by2 = b.Max(p => p.Y);
        double small = Math.Min(Polygons.Area(a), Polygons.Area(b));
        if (small <= 0) return 0;
        if (ax2 <= bx1 || bx2 <= ax1 || ay2 <= by1 || by2 <= ay1) return 0;
        return Polygons.OverlapRatio(a, b, OverlapMode.Small);
    }
}

/// <summary>
/// PP-DocLayoutV4 reading order (PaddleX 3.8 <c>layout_analysis/utils.py</c>): successor edges with a
/// positive logit form a graph, cycles are broken at their weakest edge, each connected component is
/// sorted topologically (ties: most global-precedence votes, then the lower index), and components
/// follow their mean votes. Ported step for step, including iteration orders, so ties resolve alike.
/// </summary>
internal static class ReadingOrder
{
    /// <summary>0-based rank of each detection, from its query index into the <c>[Q, Q]</c> logits.</summary>
    public static int[] Decode(int[] query, ReadOnlySpan<float> relative, ReadOnlySpan<float> successor, int queries)
    {
        int k = query.Length;
        if (k <= 1) return new int[k];
        int[] unique = query.Distinct().OrderBy(v => v).ToArray();
        int n = unique.Length;
        float[] rel = new float[n * n], roor = new float[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                rel[i * n + j] = relative[unique[i] * queries + unique[j]];
                roor[i * n + j] = successor[unique[i] * queries + unique[j]];
            }
        int[] pos = Single(roor, rel, n);
        int[] result = new int[k];
        for (int i = 0; i < k; i++) result[i] = pos[Array.BinarySearch(unique, query[i])];
        return result;
    }

    // _get_order_single_image
    private static int[] Single(float[] roor, float[] rel, int n)
    {
        // 1: candidate edges (dict in np.nonzero order: row-major)
        List<(int I, int J)> edges = [];
        Dictionary<(int, int), double> conf = [];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if (i != j && roor[i * n + j] > 0)
                {
                    edges.Add((i, j));
                    conf[(i, j)] = roor[i * n + j];
                }

        // 2: remove cycles greedily
        while (FindCycle(n, edges) is { } cycle)
        {
            (int, int)? weakest = null;
            double min = 1e8;
            for (int c = 0; c < cycle.Count; c++)
            {
                (int, int) e = (cycle[c], cycle[(c + 1) % cycle.Count]);
                if (conf.TryGetValue(e, out double v) && edges.Contains(e) && v < min)
                {
                    weakest = e;
                    min = v;
                }
            }
            if (weakest is null) break;
            edges.Remove(weakest.Value);
        }

        // 3: connected components (union-find, parent[ra] = rb), grouped by root in node order
        int[] parent = new int[n];
        for (int i = 0; i < n; i++) parent[i] = i;
        int Find(int x)
        {
            while (parent[x] != x)
            {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        }
        foreach ((int a, int b) in edges)
        {
            int ra = Find(a), rb = Find(b);
            if (ra != rb) parent[ra] = rb;
        }
        List<List<int>> components = [];
        Dictionary<int, int> byRoot = [];
        for (int i = 0; i < n; i++)
        {
            int r = Find(i);
            if (!byRoot.TryGetValue(r, out int c))
            {
                byRoot[r] = c = components.Count;
                components.Add([]);
            }
            components[c].Add(i);
        }

        // 4: votes from the relative scores (float32 sigmoid, diagonal 0, column sums)
        float[] scores = new float[n * n];
        for (int i = 0; i < n * n; i++)
        {
            float x = rel[i], e = MathF.Exp(-Math.Abs(x));
            scores[i] = x >= 0 ? 1f / (1f + e) : e / (1f + e);
        }
        for (int i = 0; i < n; i++) scores[i * n + i] = 0;
        float[] votes = new float[n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) votes[j] += scores[i * n + j];

        // 5: topological sort inside each component
        List<int>[] sequences = new List<int>[components.Count];
        for (int c = 0; c < components.Count; c++)
        {
            List<int> comp = components[c];   // ascending
            if (comp.Count == 1)
            {
                sequences[c] = [comp[0]];
                continue;
            }
            Dictionary<int, int> local = [];
            for (int i = 0; i < comp.Count; i++) local[comp[i]] = i;
            List<(int, int)> mapped = [];
            foreach ((int a, int b) in edges)
                if (local.TryGetValue(a, out int la) && local.TryGetValue(b, out int lb)) mapped.Add((la, lb));
            int m = comp.Count;
            float[] localScores = new float[m * m];
            for (int i = 0; i < m; i++)
                for (int j = 0; j < m; j++) localScores[i * m + j] = scores[comp[i] * n + comp[j]];
            sequences[c] = TopologicalSort(m, mapped, localScores).Select(i => comp[i]).ToList();
        }

        // 6: components by mean votes (stable)
        int[] byVotes = Enumerable.Range(0, components.Count).OrderBy(c =>
        {
            float sum = 0;
            foreach (int v in components[c]) sum += votes[v];
            return sum / components[c].Count;
        }).ToArray();

        // 7: rank of each node
        int[] pos = new int[n];
        int rank = 0;
        foreach (int c in byVotes)
            foreach (int node in sequences[c]) pos[node] = rank++;
        return pos;
    }

    // _find_cycle: DFS from each unvisited node, neighbours in edge order; the first back edge's cycle
    private static List<int>? FindCycle(int n, List<(int I, int J)> edges)
    {
        List<int>[] graph = new List<int>[n];
        for (int i = 0; i < n; i++) graph[i] = [];
        foreach ((int i, int j) in edges) graph[i].Add(j);
        bool[] visited = new bool[n], onStack = new bool[n];
        List<int> path = [];

        List<int>? Dfs(int v)
        {
            visited[v] = true;
            onStack[v] = true;
            path.Add(v);
            foreach (int next in graph[v])
            {
                if (!visited[next])
                {
                    if (Dfs(next) is { } found) return found;
                }
                else if (onStack[next])
                    return path.GetRange(path.IndexOf(next), path.Count - path.IndexOf(next));
            }
            path.RemoveAt(path.Count - 1);
            onStack[v] = false;
            return null;
        }

        for (int v = 0; v < n; v++)
        {
            if (visited[v]) continue;
            path.Clear();
            if (Dfs(v) is { Count: > 0 } cycle) return cycle;
        }
        return null;
    }

    // _topological_sort: Kahn's algorithm, picking the candidate with the highest Borda count
    private static List<int> TopologicalSort(int n, List<(int, int)> edges, float[] scores)
    {
        int[] inDegree = new int[n];
        List<int>[] graph = new List<int>[n];
        for (int i = 0; i < n; i++) graph[i] = [];
        foreach ((int i, int j) in edges)
        {
            graph[i].Add(j);
            inDegree[j]++;
        }
        List<int> candidates = [];
        for (int i = 0; i < n; i++) if (inDegree[i] == 0) candidates.Add(i);
        List<int> result = [];
        while (candidates.Count > 0)
        {
            int best;
            if (candidates.Count == 1) best = candidates[0];
            else
            {
                best = -1;
                float bestScore = -1f;
                foreach (int c in candidates)
                {
                    float score = 0;
                    foreach (int o in candidates) if (o != c) score += scores[c * n + o];
                    if (score > bestScore || (score == bestScore && (best < 0 || c < best)))
                    {
                        bestScore = score;
                        best = c;
                    }
                }
            }
            candidates.Remove(best);
            result.Add(best);
            foreach (int next in graph[best])
                if (--inDegree[next] == 0) candidates.Add(next);
        }
        return result;
    }
}
