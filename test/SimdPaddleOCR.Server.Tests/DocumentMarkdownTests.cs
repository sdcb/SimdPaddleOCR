using SimdPaddleOCR.Server.Contracts;
using SimdPaddleOCR.Server.Inference;

namespace SimdPaddleOCR.Server.Tests;

public sealed class DocumentMarkdownTests
{
    private static DocumentRegion Region(string label, string? text, RegionKind kind = RegionKind.Text, RegionTable? table = null, SealLine[]? seal = null) =>
        new(label, kind, 1, 0.9f, [[0, 0], [1, 0], [1, 1], [0, 1]], [0, 0, 1, 1], text, null, null, table, seal);

    [Theory]
    [InlineData("a*b_c", @"a\*b\_c")]
    [InlineData("[link](x)", @"\[link\](x)")]
    [InlineData("<script>", @"\<script\>")]
    [InlineData("a|b `c` ~d~", @"a\|b \`c\` \~d\~")]
    [InlineData(@"C:\path", @"C:\\path")]
    [InlineData("AT&T", "AT&amp;T")]
    [InlineData("# not a title", @"\# not a title")]
    [InlineData("- not a list", @"\- not a list")]
    [InlineData("+ x", @"\+ x")]
    [InlineData("==", "==")]
    [InlineData("1. not a list", @"1\. not a list")]
    [InlineData("2023) x", @"2023\) x")]
    [InlineData("3.14 is pi", "3.14 is pi")]
    [InlineData("a - b # c", "a - b # c")]
    [InlineData("-5 degrees", "-5 degrees")]
    public void Escape(string text, string expected) => Assert.Equal(expected, DocumentMarkdown.Escape(text));

    [Theory]
    [InlineData("中文\n换行", "中文换行")]
    [InlineData("hello\nworld", "hello world")]
    [InlineData("per-\nformed", "performed")]
    [InlineData("state-\nOf-the-art", "state- Of-the-art")]
    [InlineData("中文\nEnglish", "中文 English")]
    [InlineData(" a \n\n b ", "a b")]
    public void JoinLines(string text, string expected) => Assert.Equal(expected, DocumentMarkdown.JoinLines(text));

    [Fact]
    public void Build_MapsLabelsToMarkdown()
    {
        string md = DocumentMarkdown.Build([
            Region("header", "Journal of Things"),
            Region("doc_title", "A *Bold* Title"),
            Region("paragraph_title", "1. Intro"),
            Region("text", "First line\nsecond line"),
            Region("figure_title", "Figure 1"),
            Region("table", "x", RegionKind.Table, new RegionTable(TableType.Wired, 1, 1, "<html><body><table><tr><td>1 &lt; 2</td></tr></table></body></html>", [])),
            Region("seal", "x", RegionKind.Seal, seal: [new SealLine("发票专用章", 1, 1, [], []), new SealLine("公司", 1, 1, [], [])]),
            Region("image", null, RegionKind.Skipped),
            Region("display_formula", null, RegionKind.Skipped),
            Region("text", "  "),
            Region("number", "7"),
        ]);
        Assert.Equal("""
            # A \*Bold\* Title

            ## 1\. Intro

            First line second line

            *Figure 1*

            <table><tr><td>1 &lt; 2</td></tr></table>

            > 发票专用章
            > 公司

            <!-- image -->

            <!-- formula -->

            """.ReplaceLineEndings("\n"), md);
    }

    [Fact]
    public void Build_EmptyPage() => Assert.Equal("", DocumentMarkdown.Build([Region("footer", "p. 3")]));
}
