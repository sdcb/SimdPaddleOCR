using System.Numerics;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// PaddleX <c>TableLabelDecode</c> for SLANet_plus: argmax over the structure-token probabilities up to
/// <c>eos</c>, one cell box per <c>&lt;td&gt;</c> token, wrapped in <c>&lt;html&gt;&lt;body&gt;&lt;table&gt;</c>.
/// </summary>
internal static class TableStructurePostprocess
{
    internal const int InputSize = 488;

    /// <summary>
    /// Builds the decoder vocabulary from the structure dictionary (<c>inference.yml</c>
    /// <c>character_dict</c>, one token per line): with <c>merge_no_span_structure</c>,
    /// <c>&lt;td&gt;&lt;/td&gt;</c> is appended and <c>&lt;td&gt;</c> removed; then <c>sos</c> + tokens + <c>eos</c>.
    /// </summary>
    public static string[] BuildVocabulary(IReadOnlyList<string> dictionary, bool mergeNoSpanStructure = true)
    {
        List<string> tokens = new(dictionary);
        if (mergeNoSpanStructure)
        {
            if (!tokens.Contains("<td></td>")) tokens.Add("<td></td>");
            tokens.Remove("<td>");
        }
        tokens.Insert(0, "sos");
        tokens.Add("eos");
        return tokens.ToArray();
    }

    /// <summary>
    /// Decodes one image. <paramref name="locations"/> is <c>[L, 8]</c> (cell corners relative to the
    /// padded 488 x 488 input), <paramref name="probabilities"/> is <c>[L, V]</c>.
    /// </summary>
    public static PaddleOcrTableStructure Decode(ReadOnlySpan<float> locations, ReadOnlySpan<float> probabilities,
        int steps, IReadOnlyList<string> vocabulary, int imageWidth, int imageHeight, int paddedSize = InputSize)
    {
        int v = vocabulary.Count;
        if (probabilities.Length < (long)steps * v) throw new ArgumentException("Probabilities are smaller than [L, V].", nameof(probabilities));
        if (!locations.IsEmpty && locations.Length < (long)steps * 8) throw new ArgumentException("Locations are smaller than [L, 8].", nameof(locations));
        int beg = 0, end = v - 1;
        // the image was scaled by `ratio` into the padded square; locations are fractions of that square
        double ratio = Math.Min((double)paddedSize / imageWidth, (double)paddedSize / imageHeight);
        double scale = paddedSize / ratio;

        List<string> tokens = ["<html>", "<body>", "<table>"];
        List<PaddleOcrTableCell> cells = [];
        double scoreSum = 0;
        int scoreCount = 0;
        Span<int> pts = stackalloc int[8];
        for (int t = 0; t < steps; t++)
        {
            ReadOnlySpan<float> row = probabilities.Slice(t * v, v);
            int best = 0;
            float bestP = row[0];
            for (int k = 1; k < v; k++) if (row[k] > bestP) { bestP = row[k]; best = k; }
            if (t > 0 && best == end) break;
            if (best == beg || best == end) continue;
            string text = vocabulary[best];
            if (text is "<td>" or "<td" or "<td></td>" && !locations.IsEmpty)
            {
                ReadOnlySpan<float> loc = locations.Slice(t * 8, 8);
                for (int k = 0; k < 8; k++) pts[k] = (int)(loc[k] * scale);
                cells.Add(new PaddleOcrTableCell
                {
                    X1 = Math.Min(Math.Min(pts[0], pts[2]), Math.Min(pts[4], pts[6])),
                    Y1 = Math.Min(Math.Min(pts[1], pts[3]), Math.Min(pts[5], pts[7])),
                    X2 = Math.Max(Math.Max(pts[0], pts[2]), Math.Max(pts[4], pts[6])),
                    Y2 = Math.Max(Math.Max(pts[1], pts[3]), Math.Max(pts[5], pts[7])),
                    Corners = [new(pts[0], pts[1]), new(pts[2], pts[3]), new(pts[4], pts[5]), new(pts[6], pts[7])],
                });
            }
            tokens.Add(text);
            scoreSum += bestP;
            scoreCount++;
        }
        tokens.AddRange(["</table>", "</body>", "</html>"]);
        return new PaddleOcrTableStructure
        {
            Tokens = tokens.ToArray(),
            Cells = cells.ToArray(),
            Score = scoreCount == 0 ? 0f : (float)(scoreSum / scoreCount),
            ImageWidth = imageWidth,
            ImageHeight = imageHeight,
        };
    }
}

/// <summary>
/// Table recognition: fills the cells of a <see cref="PaddleOcrTableStructure"/> with OCR text, as the
/// PaddleX <c>table_recognition</c> pipeline does (each text line goes to the cell with the highest IoU,
/// then the smallest L1 corner distance; texts of one cell are joined with spaces):
/// <code>
/// PaddleOcrTableStructure s = structure.Recognize(bgr, width, height);
/// string html = PaddleOcrTableRecognition.Merge(s, ocr.Run(bgr, width, height).Lines);
/// </code>
/// </summary>
public static class PaddleOcrTableRecognition
{
    /// <summary>
    /// Merges OCR lines into the table structure and returns the HTML table. The lines come from
    /// <see cref="PaddleOcrAll"/>.Run on the source image; when the structure was read from a crop of it
    /// (e.g. a layout region), <paramref name="tableX"/> / <paramref name="tableY"/> give the crop's
    /// top-left corner in the source image and cell boxes are clipped to the crop.
    /// </summary>
    public static string Merge(PaddleOcrTableStructure structure, IEnumerable<PaddleOcrLine> lines, int tableX = 0, int tableY = 0)
    {
        if (structure is null) throw new ArgumentNullException(nameof(structure));
        if (lines is null) throw new ArgumentNullException(nameof(lines));
        PaddleOcrTableText[] texts = lines.Select(PaddleOcrTableText.From).ToArray();
        return Merge(structure, texts, tableX, tableY, tableX + structure.ImageWidth, tableY + structure.ImageHeight);
    }

    /// <summary>
    /// Merges OCR lines into the table structure and returns the HTML table.
    /// </summary>
    /// <param name="structure">Structure of the table crop.</param>
    /// <param name="lines">Text lines in the same coordinate system as the source image.</param>
    /// <param name="tableX">Left of the table crop in the source image (0 when the structure was predicted on the whole image).</param>
    /// <param name="tableY">Top of the table crop in the source image.</param>
    /// <param name="imageWidth">Right edge cell boxes are clipped to, in source-image pixels (the source image width).</param>
    /// <param name="imageHeight">Bottom edge cell boxes are clipped to.</param>
    public static string Merge(PaddleOcrTableStructure structure, IReadOnlyList<PaddleOcrTableText> lines,
        int tableX, int tableY, int imageWidth, int imageHeight)
    {
        if (structure is null) throw new ArgumentNullException(nameof(structure));
        if (lines is null) throw new ArgumentNullException(nameof(lines));
        if (structure.Cells.Length == 0 || lines.Count == 0) return structure.Html;

        double[][] cells = CellBoxes(structure, tableX, tableY, imageWidth, imageHeight);
        Dictionary<int, List<int>> matched = Match(cells, lines);
        string[] texts = new string[lines.Count];
        for (int i = 0; i < texts.Length; i++) texts[i] = lines[i].Text ?? "";
        return BuildHtml(matched, texts, structure.Tokens);
    }

    /// <summary>Cell boxes in source-image pixels (the cell corners' bounding boxes, offset and clipped).</summary>
    internal static double[][] CellBoxes(PaddleOcrTableStructure structure, int tableX, int tableY, int imageWidth, int imageHeight)
    {
        double[][] r = new double[structure.Cells.Length][];
        for (int i = 0; i < r.Length; i++)
        {
            PaddleOcrTableCell c = structure.Cells[i];
            r[i] =
            [
                MathCompat.Clamp(c.X1 + tableX, 0, imageWidth), MathCompat.Clamp(c.Y1 + tableY, 0, imageHeight),
                MathCompat.Clamp(c.X2 + tableX, 0, imageWidth), MathCompat.Clamp(c.Y2 + tableY, 0, imageHeight),
            ];
        }
        return r;
    }

    // match_table_and_ocr
    internal static Dictionary<int, List<int>> Match(double[][] cells, IReadOnlyList<PaddleOcrTableText> lines)
    {
        Dictionary<int, List<int>> matched = new();
        for (int i = 0; i < lines.Count; i++)
        {
            PaddleOcrTableText t = lines[i];
            double[] o = [t.X1, t.Y1, t.X2, t.Y2];
            int best = -1;
            double bestIou = 0, bestDist = 0;
            for (int j = 0; j < cells.Length; j++)
            {
                double dist = Distance(cells[j], o), iou = 1.0 - Iou(cells[j], o);
                if (best < 0 || iou < bestIou || (iou == bestIou && dist < bestDist))
                {
                    best = j; bestIou = iou; bestDist = dist;
                }
            }
            if (!matched.TryGetValue(best, out List<int>? list)) matched[best] = list = [];
            list.Add(i);
        }
        return matched;
    }

    private static double Distance(double[] a, double[] b)
    {
        double dis = Math.Abs(b[0] - a[0]) + Math.Abs(b[1] - a[1]) + Math.Abs(b[2] - a[2]) + Math.Abs(b[3] - a[3]);
        double d2 = Math.Abs(b[0] - a[0]) + Math.Abs(b[1] - a[1]);
        double d3 = Math.Abs(b[2] - a[2]) + Math.Abs(b[3] - a[3]);
        return dis + Math.Min(d2, d3);
    }

    private static double Iou(double[] a, double[] b)
    {
        double s1 = (a[2] - a[0]) * (a[3] - a[1]), s2 = (b[2] - b[0]) * (b[3] - b[1]);
        double left = Math.Max(a[0], b[0]), right = Math.Min(a[2], b[2]);
        double top = Math.Max(a[1], b[1]), bottom = Math.Min(a[3], b[3]);
        if (left >= right || top >= bottom) return 0;
        double inter = (right - left) * (bottom - top);
        return inter / (s1 + s2 - inter);
    }

    // get_html_result
    internal static string BuildHtml(Dictionary<int, List<int>> matched, string[] texts, string[] tokens)
    {
        System.Text.StringBuilder html = new();
        for (int i = 0; i < Math.Min(3, tokens.Length); i++) html.Append(tokens[i]);
        int td = 0;
        for (int k = 3; k < tokens.Length - 3; k++)
        {
            string tag = tokens[k];
            if (!tag.Contains("</td>")) { html.Append(tag); continue; }
            if (tag == "<td></td>") html.Append("<td>");
            if (matched.TryGetValue(td, out List<int>? idx))
            {
                bool bold = false;
                if (texts[idx[0]].Contains("<b>") && idx.Count > 1)
                {
                    bold = true;
                    html.Append("<b>");
                }
                for (int i = 0; i < idx.Count; i++)
                {
                    string content = texts[idx[i]];
                    if (idx.Count > 1)
                    {
                        if (content.Length == 0) continue;
                        if (content[0] == ' ') content = content.Substring(1);
                        if (content.Contains("<b>")) content = content.Substring(3);
                        if (content.Contains("</b>")) content = content.Substring(0, content.Length - 4);
                        if (content.Length == 0) continue;
                        if (i != idx.Count - 1 && content[content.Length - 1] != ' ') content += " ";
                    }
                    html.Append(content);
                }
                if (bold) html.Append("</b>");
            }
            html.Append(tag == "<td></td>" ? "</td>" : tag);
            td++;
        }
        for (int i = Math.Max(3, tokens.Length - 3); i < tokens.Length; i++) html.Append(tokens[i]);
        return html.ToString();
    }
}
