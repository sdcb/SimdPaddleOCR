using System.Net.Http.Headers;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace SimdPaddleOCR.Server.Tests;

/// <summary>Every inference endpoint on real models and images: structure, coordinates and the documented semantics.</summary>
public sealed class InferenceTests(ServerFixture server)
{
    private readonly HttpClient _client = server.Client;

    [Fact]
    public async Task Ocr_ReadsTheSample()
    {
        using HttpResponseMessage response = await _client.PostAsync("/api/v1/ocr", Http.Form("sample.jpg"));
        JsonNode d = await response.Json();
        Assert.Contains("纯臻营养护发素", (string)d["text"]!);
        Assert.Equal("tiny", (string)d["model"]!);
        Assert.Equal("zh", (string)d["language"]!);
        JsonNode page = d["page"]!;
        Assert.Equal("source", (string)page["coordinateSpace"]!);
        Assert.Equal(500, (int)page["width"]!);
        Assert.Null(page["image"]);
        JsonArray lines = d["lines"]!.AsArray();
        Assert.True(lines.Count > 10);
        foreach (JsonNode? line in lines)
        {
            Assert.Equal(4, line!["polygon"]!.AsArray().Count);
            Http.AssertBboxMatches(line);
            Assert.InRange((float)line["score"]!, 0, 1);
            Assert.Contains((int)line["angle"]!, new[] { 0, 180 });
            Assert.Null(line["characters"]);
        }
        Assert.Equal(string.Join("\n", lines.Select(l => (string)l!["text"]!)), (string)d["text"]!);

        string timing = response.Headers.GetValues("Server-Timing").Single();
        Assert.Matches(@"queue;dur=[\d.]+, decode;dur=[\d.]+, inference;dur=[\d.]+, total;dur=[\d.]+", timing);
        JsonNode t = d["timings"]!;
        Assert.True((double)t["totalMs"]! >= (double)t["inferenceMs"]!);
        Assert.Null(t["orientationMs"]);
    }

    [Fact]
    public async Task Ocr_RawBodyWithQueryOptions_MatchesMultipart()
    {
        JsonNode form = await _client.PostJson("/api/v1/ocr", Http.Form("sample.jpg", ("model", "medium")));
        JsonNode raw = await _client.PostJson("/api/v1/ocr?model=medium", Http.Raw("sample.jpg"));
        JsonNode octet = await _client.PostJson("/api/v1/ocr?MODEL=Medium", Http.Raw("sample.jpg", "application/octet-stream"));
        Assert.Equal((string)form["text"]!, (string)raw["text"]!);
        Assert.Equal((string)form["text"]!, (string)octet["text"]!);
        Assert.Equal("medium", (string)octet["model"]!);
    }

    [Fact]
    public async Task Ocr_DigitsPreset_OutputsOnlyDigits()
    {
        JsonNode d = await _client.PostJson("/api/v1/ocr", Http.Form("sample.jpg", ("characterPreset", "digits")));
        JsonArray lines = d["lines"]!.AsArray();
        Assert.Contains(lines, l => ((string)l!["text"]!).Length > 0);
        // lines with no digit are dropped, not returned empty
        Assert.All(lines, l => Assert.Matches("^[0-9]+$", (string)l!["text"]!));
        Assert.DoesNotContain("\n\n", (string)d["text"]!);
    }

    [Fact]
    public async Task Ocr_BlockedCharacters_AreNeverOutput()
    {
        JsonNode d = await _client.PostJson("/api/v1/ocr", Http.Form("sample.jpg", ("blockedCharacters", "纯臻")));
        Assert.DoesNotContain("纯", (string)d["text"]!);
        Assert.DoesNotContain("臻", (string)d["text"]!);
    }

    [Fact]
    public async Task Ocr_Characters_ReturnsOneBoxPerCharacter()
    {
        JsonNode d = await _client.PostJson("/api/v1/ocr", Http.Form("sample.jpg", ("characters", "1")));
        JsonNode line = d["lines"]!.AsArray().First(l => ((string)l!["text"]!).StartsWith("纯臻"))!;
        JsonArray chars = line["characters"]!.AsArray();
        Assert.Equal(((string)line["text"]!).Length, chars.Count);
        Assert.Equal("纯", (string)chars[0]!["text"]!);
        foreach (JsonNode? c in chars) Http.AssertBboxMatches(c!);
        float[] lineBox = Http.Floats(line["bbox"]);
        float[] first = Http.Floats(chars[0]!["bbox"]);
        Assert.InRange(first[0], lineBox[0] - 1, lineBox[2]);
    }

    [Fact]
    public async Task Ocr_Korean_UsesThePpOcrV5Model() // tiny detection misses most of this tight crop
    {
        JsonNode d = await _client.PostJson("/api/v1/ocr", Http.Form("korean.png", ("language", "korean"), ("model", "medium")));
        Assert.Equal("korean", (string)d["language"]!);
        Assert.Contains("안녕하세요", (string)d["text"]!);
    }

    [Fact]
    public async Task Ocr_Orientation_StraightensButReportsSourceCoordinates()
    {
        JsonNode d = await _client.PostJson("/api/v1/ocr", Http.Form("layout-rot90.jpg", ("orientation", "true"), ("returnImage", "true")));
        JsonNode page = d["page"]!;
        Assert.Equal(270, (int)page["orientation"]!["degrees"]!);
        Assert.Equal("source", (string)page["coordinateSpace"]!);
        Assert.Null(page["image"]); // only an unwarped page is a different image
        Assert.NotNull(d["timings"]!["orientationMs"]);
        JsonNode title = d["lines"]!.AsArray().First(l => (string)l!["text"]! == "Learning Curve")!;
        float[] box = Http.Floats(title["bbox"]);
        // The upload is the page turned a quarter: the title runs vertically there, inside the upload's bounds.
        Assert.True(box[3] - box[1] > 3 * (box[2] - box[0]), $"bbox {string.Join(",", box)}");
        Assert.InRange(box[2], 0, (int)page["width"]!);
        Assert.InRange(box[3], 0, (int)page["height"]!);
    }

    [Fact]
    public async Task Ocr_Unwarp_ReportsTheUnwarpedSpace()
    {
        JsonNode plain = await _client.PostJson("/api/v1/ocr", Http.Form("unwarp.jpg", ("unwarp", "true")));
        Assert.Equal("unwarped", (string)plain["page"]!["coordinateSpace"]!);
        Assert.True((bool)plain["page"]!["unwarped"]!);
        Assert.Null(plain["page"]!["image"]);
        Assert.NotNull(plain["timings"]!["unwarpMs"]);

        JsonNode withImage = await _client.PostJson("/api/v1/ocr", Http.Form("unwarp.jpg", ("unwarp", "true"), ("returnImage", "true")));
        JsonNode image = withImage["page"]!["image"]!;
        Assert.Equal("image/jpeg", (string)image["contentType"]!);
        byte[] jpeg = Convert.FromBase64String((string)image["data"]!);
        Assert.Equal(0xFF, jpeg[0]);
        Assert.Equal(0xD8, jpeg[1]);
        Assert.Equal((int)withImage["page"]!["width"]!, (int)image["width"]!);
    }

    [Fact]
    public async Task Document_ParsesThePage()
    {
        JsonNode d = await _client.PostJson("/api/v1/document", Http.Form("layout.jpg"));
        JsonArray regions = d["regions"]!.AsArray();
        Assert.True(regions.Count >= 10);
        Assert.Contains(regions, r => (string)r!["kind"]! == "table" && ((string)r["table"]!["html"]!).Contains("<table"));
        Assert.Contains("## Learning Curve", (string)d["markdown"]!);
        Assert.Contains("<table>", (string)d["markdown"]!);
        Assert.Contains("Learning Curve", (string)d["text"]!);
        // the page text reflows a text region into one paragraph ("we per-" + "formed"); the region keeps its lines
        Assert.Contains("we performed a data ablation study", (string)d["text"]!);
        Assert.Contains(regions, r => ((string?)r!["text"])?.Contains("we per-\nformed") == true);
        Assert.NotNull(d["timings"]!["layoutMs"]);
        Assert.Equal("none", (string)d["layout"]!["correction"]!["kind"]!);

        // reading order first, ascending, then the unordered regions
        int?[] orders = [.. regions.Select(r => (int?)r!["order"])];
        int firstNull = Array.FindIndex(orders, o => o is null);
        Assert.True(firstNull > 0);
        Assert.All(orders[firstNull..], o => Assert.Null(o));
        Assert.Equal(orders[..firstNull].OrderBy(o => o), orders[..firstNull]);

        foreach (JsonNode? r in regions)
        {
            Http.AssertBboxMatches(r!);
            Assert.True(r!.AsObject().ContainsKey("order")); // null is written, not left out
            if ((string)r["kind"]! != "text") continue;
            // the lines come from the whole-page OCR, in page coordinates: each one is centered inside its region
            float[] box = Http.Floats(r["bbox"]);
            foreach (JsonNode? line in r["lines"]!.AsArray())
            {
                float[] b = Http.Floats(line!["bbox"]);
                Assert.InRange((b[0] + b[2]) / 2, box[0], box[2]);
                Assert.InRange((b[1] + b[3]) / 2, box[1], box[3]);
            }
        }
        JsonNode table = regions.First(r => (string)r!["kind"]! == "table")!;
        float[] tableBox = Http.Floats(table["bbox"]);
        foreach (JsonNode? cell in table["table"]!["cells"]!.AsArray())
        {
            float[] b = Http.Floats(cell!["bbox"]);
            Assert.InRange((b[0] + b[2]) / 2, tableBox[0], tableBox[2]);
            Assert.InRange((b[1] + b[3]) / 2, tableBox[1], tableBox[3]);
        }
    }

    [Fact]
    public async Task Document_Rotated_MatchesTheUprightPage()
    {
        JsonNode upright = await _client.PostJson("/api/v1/document", Http.Form("layout.jpg"));
        JsonNode rotated = await _client.PostJson("/api/v1/document", Http.Form("layout-rot90.jpg", ("orientation", "true")));
        Assert.Equal(270, (int)rotated["page"]!["orientation"]!["degrees"]!);
        Assert.Equal(865, (int)rotated["page"]!["width"]!); // the upload's size: coordinates are mapped back
        Assert.Contains("## Learning Curve", (string)rotated["markdown"]!);
        Assert.Equal(upright["regions"]!.AsArray().Count, rotated["regions"]!.AsArray().Count);
    }

    [Fact]
    public async Task Document_TiltedPhoto_ReadsTheLinesOfTheWholePage()
    {
        // A page photographed a few degrees off at phone resolution: PP-DocLayoutV4 plans a homography for it.
        // Text regions still take their lines from one OCR run on the whole page (a corrected one-line crop is a
        // thin strip the detector misreads), so every region line is a line /ocr finds on the same page, same place.
        byte[] png = Tilted("layout.jpg", 5, 4);
        JsonNode d = await _client.PostJson("/api/v1/document", Png(png));
        JsonNode ocr = await _client.PostJson("/api/v1/ocr", Png(png));
        Assert.Equal("homography", (string)d["layout"]!["correction"]!["kind"]!);
        HashSet<string> page = [.. ocr["lines"]!.AsArray().Select(Key)];
        string[] read = [.. d["regions"]!.AsArray().Where(r => (string)r!["kind"]! == "text")
            .SelectMany(r => r!["lines"]!.AsArray().Select(Key))];
        Assert.All(read, t => Assert.Contains(t, page));
        // the lines left over are table cells: the page loses (almost) none of its lines
        int inTables = d["regions"]!.AsArray().Where(r => (string)r!["kind"]! == "table")
            .Sum(r => ((string)r!["text"]!).Split('\n', StringSplitOptions.RemoveEmptyEntries).Length);
        Assert.True(read.Length + inTables >= 0.9 * page.Count, $"{read.Length} text + {inTables} table of {page.Count} lines");
        Assert.Contains("we performed a data ablation study", (string)d["text"]!);

        // text and bbox to the pixel
        static string Key(JsonNode? line) => $"{(string)line!["text"]!} @ {string.Join(",", Http.Floats(line["bbox"]).Select(v => (int)MathF.Round(v)))}";

        static MultipartFormDataContent Png(byte[] bytes)
        {
            ByteArrayContent file = new(bytes);
            file.Headers.ContentType = new MediaTypeHeaderValue("image/png");
            return new MultipartFormDataContent { { file, "file", "tilted.png" } };
        }
    }

    /// <summary>The asset <paramref name="scale"/> times larger, turned <paramref name="degrees"/> counter-clockwise on a white canvas, as PNG.</summary>
    private static byte[] Tilted(string asset, double degrees, double scale)
    {
        using PixelBuffer src = ImageCodecs.Decode(File.ReadAllBytes(Http.Asset(asset)), PixelFormat.Bgr24);
        double a = degrees * Math.PI / 180, cos = Math.Cos(a), sin = Math.Sin(a);
        int w = (int)Math.Ceiling((src.Width * cos + src.Height * sin) * scale), h = (int)Math.Ceiling((src.Width * sin + src.Height * cos) * scale);
        byte[] dst = new byte[w * h * 3];
        Array.Fill(dst, (byte)255);
        ReadOnlySpan<byte> px = src.Pixels;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                // inverse rotation about the centers, bilinear
                double dx = x - w / 2.0, dy = y - h / 2.0;
                double sx = (cos * dx - sin * dy) / scale + src.Width / 2.0, sy = (sin * dx + cos * dy) / scale + src.Height / 2.0;
                int x0 = (int)Math.Floor(sx), y0 = (int)Math.Floor(sy);
                if (x0 < 0 || y0 < 0 || x0 + 1 >= src.Width || y0 + 1 >= src.Height) continue;
                double fx = sx - x0, fy = sy - y0;
                for (int c = 0; c < 3; c++)
                {
                    double v = px[y0 * src.Stride + x0 * 3 + c] * (1 - fx) * (1 - fy) + px[y0 * src.Stride + (x0 + 1) * 3 + c] * fx * (1 - fy)
                        + px[(y0 + 1) * src.Stride + x0 * 3 + c] * (1 - fx) * fy + px[(y0 + 1) * src.Stride + (x0 + 1) * 3 + c] * fx * fy;
                    dst[(y * w + x) * 3 + c] = (byte)Math.Round(v);
                }
            }
        using MemoryStream png = new();
        ImageCodecs.Encode(dst, w, h, PixelFormat.Bgr24, ImageFormat.Png, png);
        return png.ToArray();
    }

    [Fact]
    public async Task Document_SidewaysPage_IsReadUprightWithoutOrientation()
    {
        // without the orientation step the layout still finds the quarter turn; text and tables are read upright
        JsonNode d = await _client.PostJson("/api/v1/document", Http.Form("layout-rot90.jpg"));
        Assert.Equal("quarter_turn", (string)d["layout"]!["correction"]!["kind"]!);
        Assert.Contains("## Learning Curve", (string)d["markdown"]!);
        JsonNode[] tables = [.. d["regions"]!.AsArray().Where(r => (string)r!["kind"]! == "table")!];
        Assert.Equal(2, tables.Length);
        Assert.All(tables, t => Assert.Contains("Class-count", (string)t["table"]!["html"]!));
        // coordinates are the upload's: the sideways page is 865 x 760
        Assert.All(tables, t => Assert.InRange(Http.Floats(t["table"]!["cells"]![0]!["bbox"])[2], 0, 866));
    }

    [Fact]
    public async Task Document_TablesAndSealsCanBeTurnedOff()
    {
        JsonNode d = await _client.PostJson("/api/v1/document", Http.Form("layout.jpg", ("tables", "false"), ("seals", "false")));
        JsonArray regions = d["regions"]!.AsArray();
        Assert.DoesNotContain(regions, r => (string)r!["kind"]! == "table");
        JsonNode table = regions.First(r => (string)r!["label"]! == "table")!;
        Assert.Equal("text", (string)table["kind"]!);
        Assert.Null(table["table"]);
    }

    [Fact]
    public async Task Layout_ReturnsRegionsAndDeformation()
    {
        JsonNode d = await _client.PostJson("/api/v1/layout", Http.Form("layout.jpg"));
        JsonArray regions = d["regions"]!.AsArray();
        Assert.Contains(regions, r => (string)r!["label"]! == "paragraph_title");
        Assert.Contains(regions, r => (string)r!["label"]! == "table");
        foreach (JsonNode? r in regions) Http.AssertBboxMatches(r!);
        Assert.InRange((float)d["layout"]!["deformation"]!["quadrantConfidence"]!, 0.9f, 1f);
    }

    [Fact]
    public async Task Table_ReturnsEscapedHtmlAndOneCellPerTd()
    {
        JsonNode d = await _client.PostJson("/api/v1/table", Http.Form("table-wired.jpg"));
        Assert.Equal("wired", (string)d["type"]!);
        string html = (string)d["html"]!;
        Assert.StartsWith("<html><body><table>", html);
        int tds = Regex.Matches((string)d["structureHtml"]!, "<td").Count;
        Assert.Equal(tds, d["cells"]!.AsArray().Count);
        Assert.Equal(tds, Regex.Matches(html, "<td").Count);
        // only structure tags survive: OCR text is escaped
        Assert.All(Regex.Matches(html, "<(/?)([a-z]+)").Select(m => m.Groups[2].Value),
            tag => Assert.Contains(tag, new[] { "html", "body", "table", "thead", "tbody", "tr", "td" }));
        foreach (JsonNode? c in d["cells"]!.AsArray()) Http.AssertBboxMatches(c!);

        JsonNode wireless = await _client.PostJson("/api/v1/table", Http.Form("table-wireless.png"));
        Assert.Equal("wireless", (string)wireless["type"]!);
        Assert.Contains("<td>Pencil</td><td>40</td>", (string)wireless["html"]!);
    }

    [Fact]
    public async Task Seal_ReadsTheSeal()
    {
        JsonNode d = await _client.PostJson("/api/v1/seal", Http.Form("seal.png", ("model", "medium")));
        Assert.Contains("发票专用章", (string)d["text"]!);
        Assert.Equal("medium", (string)d["model"]!);
        foreach (JsonNode? l in d["lines"]!.AsArray()) Http.AssertBboxMatches(l!);
    }

    [Theory]
    [InlineData(null, "image/png", new byte[] { 0x89, 0x50, 0x4E, 0x47 })]
    [InlineData("jpeg", "image/jpeg", new byte[] { 0xFF, 0xD8 })]
    [InlineData("jpg", "image/jpeg", new byte[] { 0xFF, 0xD8 })]
    public async Task Unwarp_ReturnsTheImage(string? format, string contentType, byte[] signature)
    {
        string url = format is null ? "/api/v1/unwarp" : $"/api/v1/unwarp?format={format}";
        using HttpResponseMessage response = await _client.PostAsync(url, Http.Raw("unwarp.jpg"));
        Assert.Equal(200, (int)response.StatusCode);
        Assert.Equal(contentType, response.Content.Headers.ContentType?.MediaType);
        byte[] body = await response.Content.ReadAsByteArrayAsync();
        Assert.Equal(signature, body[..signature.Length]);
        Assert.Contains("inference;dur=", response.Headers.GetValues("Server-Timing").Single());
    }

    [Fact]
    public async Task Unwarp_Json()
    {
        JsonNode d = await _client.PostJson("/api/v1/unwarp", Http.Form("unwarp.jpg", ("format", "json")));
        Assert.Equal("image/jpeg", (string)d["image"]!["contentType"]!);
        Assert.Equal(1100, (int)d["image"]!["width"]!);
        Assert.Equal("unwarped", (string)d["page"]!["coordinateSpace"]!);
    }

    [Fact]
    public async Task Orientation_DetectsTheQuarterTurn()
    {
        JsonNode rotated = await _client.PostJson("/api/v1/orientation", Http.Form("layout-rot90.jpg"));
        Assert.Equal(270, (int)rotated["degrees"]!);
        JsonNode upright = await _client.PostJson("/api/v1/orientation", Http.Form("layout.jpg"));
        Assert.Equal(0, (int)upright["degrees"]!);
    }

    [Fact]
    public async Task Stages_DetectClassifyRecognize()
    {
        JsonNode detect = await _client.PostJson("/api/v1/detect", Http.Form("sample.jpg"));
        Assert.True(detect["boxes"]!.AsArray().Count > 10);
        foreach (JsonNode? b in detect["boxes"]!.AsArray()) Http.AssertBboxMatches(b!);

        JsonNode classify = await _client.PostJson("/api/v1/classify", Http.Form("korean.png"));
        Assert.Equal(0, (int)classify["angle"]!);

        JsonNode korean = await _client.PostJson("/api/v1/recognize", Http.Form("korean.png", ("language", "korean"), ("characters", "true")));
        Assert.StartsWith("안녕하세요", (string)korean["text"]!);
        Assert.Equal("korean", (string)korean["model"]!);
        Assert.NotEmpty(korean["characters"]!.AsArray());

        JsonNode zh = await _client.PostJson("/api/v1/recognize", Http.Form("korean.png", ("language", "zh")));
        Assert.Equal("tiny", (string)zh["model"]!);
    }
}
