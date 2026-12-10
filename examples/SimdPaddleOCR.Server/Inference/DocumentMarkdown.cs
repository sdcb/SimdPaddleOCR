using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using Sdcb.SimdPaddleOCR;
using SimdPaddleOCR.Server.Contracts;

namespace SimdPaddleOCR.Server.Inference;

/// <summary>Table HTML with HTML-escaped cell text (the library merges OCR text in verbatim, like PaddleX).</summary>
internal static class TableHtml
{
    /// <summary>
    /// <paramref name="lines"/> are in page coordinates; the structure was read from the crop whose top-left
    /// corner is (<paramref name="tableX"/>, <paramref name="tableY"/>) on the page (0, 0 for a whole-image table).
    /// </summary>
    public static string Merge(PaddleOcrTableStructure structure, IEnumerable<PaddleOcrLine> lines, int tableX = 0, int tableY = 0) =>
        PaddleOcrTableRecognition.Merge(structure,
            [.. lines.Select(l => PaddleOcrTableText.From(l) with { Text = WebUtility.HtmlEncode(l.Text) })],
            tableX, tableY, tableX + structure.ImageWidth, tableY + structure.ImageHeight);

    /// <summary>The <c>&lt;table&gt;</c> element without the <c>&lt;html&gt;&lt;body&gt;</c> wrapper.</summary>
    public static string Unwrap(string html)
    {
        int start = html.IndexOf("<table", StringComparison.Ordinal);
        int end = html.LastIndexOf("</table>", StringComparison.Ordinal);
        return start >= 0 && end > start ? html[start..(end + "</table>".Length)] : html;
    }
}

/// <summary>
/// Renders parsed regions as Markdown, in the spirit of PaddleOCR's document output: titles become headings,
/// tables stay HTML, seals become quotes, and page furniture (headers, footers, page numbers) is left out.
/// </summary>
internal static partial class DocumentMarkdown
{
    private static readonly HashSet<string> Furniture = new(StringComparer.Ordinal)
    {
        "header", "footer", "number", "header_image", "footer_image", "formula_number",
    };

    public static bool IsFurniture(string label) => Furniture.Contains(label);

    public static string Build(IEnumerable<DocumentRegion> regions)
    {
        List<string> blocks = [];
        foreach (DocumentRegion r in regions)
        {
            if (Furniture.Contains(r.Label)) continue;
            string? block = r.Kind switch
            {
                RegionKind.Table when r.Table is not null => TableHtml.Unwrap(r.Table.Html),
                RegionKind.Seal when r.Seal is { Length: > 0 } => string.Join("\n", r.Seal.Select(l => "> " + Escape(l.Text))),
                RegionKind.Skipped => r.Label switch
                {
                    "image" or "chart" => $"<!-- {r.Label} -->",
                    "display_formula" or "inline_formula" => "<!-- formula -->",
                    _ => null,
                },
                _ when string.IsNullOrWhiteSpace(r.Text) => null,
                _ => r.Label switch
                {
                    "doc_title" => "# " + Escape(JoinLines(r.Text!)),
                    "paragraph_title" => "## " + Escape(JoinLines(r.Text!)),
                    "figure_title" or "vision_footnote" => "*" + Escape(JoinLines(r.Text!)) + "*",
                    _ => Escape(JoinLines(r.Text!)),
                },
            };
            if (block is not null) blocks.Add(block);
        }
        return blocks.Count == 0 ? "" : string.Join("\n\n", blocks) + "\n";
    }

    /// <summary>Joins the OCR lines of one block: no space between CJK characters, a space otherwise.</summary>
    public static string JoinLines(string text)
    {
        string[] lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        StringBuilder sb = new();
        foreach (string line in lines)
        {
            if (sb.Length > 1 && sb[^1] == '-' && char.IsLetter(sb[^2]) && char.IsLower(line[0]))
                sb.Length--; // "per-" + "formed": a word hyphenated at the line break
            else if (sb.Length > 0 && !(IsCjk(sb[^1]) && IsCjk(line[0])))
                sb.Append(' ');
            sb.Append(line);
        }
        return sb.ToString();
    }

    /// <summary>Escapes Markdown syntax in OCR text so it renders as the literal characters.</summary>
    public static string Escape(string text)
    {
        string escaped = SpecialChars().Replace(text, @"\$0").Replace("&", "&amp;");
        // block syntax only matters at the start of a line
        escaped = LineStart().Replace(escaped, @"\$0");
        return NumberedLine().Replace(escaped, @"$1\$2");
    }

    private static bool IsCjk(char c) =>
        c is >= '⺀' and <= '鿿' or >= '가' and <= '힯' or >= '豈' and <= '﫿' or >= '＀' and <= '￯'
        || c is >= '　' and <= '〿';

    [GeneratedRegex(@"[\\`*_\[\]<>|~]")]
    private static partial Regex SpecialChars();

    [GeneratedRegex(@"(?m)^(?:#|[-+=](?=\s|$))")]
    private static partial Regex LineStart();

    [GeneratedRegex(@"(?m)^(\d+)([.)])(?=\s|$)")]
    private static partial Regex NumberedLine();
}
