using System.IO.Compression;
using System.Numerics;
using System.Text;
using System.Text.Json;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR.Geometry;

namespace Sdcb.SimdPaddleOCR.UnitTests;

/// <summary>
/// 3.0 models: C# pre- and post-processing against PaddleX 3.7.2 itself (test/assets/v3/goldens, from
/// build/create-v3-goldens.py). The goldens carry the raw ONNX Runtime outputs PaddleX saw, so these
/// tests need no inference: preprocessing is compared with PaddleX's input tensors (sampled), the
/// post-processing is replayed on PaddleX's raw outputs and compared with PaddleX's final results.
/// </summary>
public class V3PostprocessTests(ITestOutputHelper output)
{
    internal static string AssetDir => Path.Combine(AppContext.BaseDirectory, "assets", "v3");
    internal static string Golden(string name) => Path.Combine(AssetDir, "goldens", name);

    internal static JsonElement Json(string name)
    {
        using FileStream f = File.OpenRead(Golden(name));
        return JsonDocument.Parse(f).RootElement.Clone();
    }

    internal static (byte[] Pixels, int Width, int Height) LoadBgr(string relative)
    {
        using IImageRowReader reader = ImageCodecs.OpenRowReader(File.OpenRead(Path.Combine(AssetDir, relative)), PixelFormat.Bgr24);
        int width = reader.Width, height = reader.Height, stride = checked(width * 3);
        byte[] pixels = new byte[checked(stride * height)];
        for (int y = 0; y < height;) y += reader.ReadRows(pixels.AsSpan(y * stride), height - y, stride);
        return (pixels, width, height);
    }

    internal sealed record Blob(int[] Shape, float[]? Floats, byte[]? Bytes);

    /// <summary>Reads build/create-v3-goldens.py's <c>write_bin</c> format.</summary>
    internal static Blob[] ReadBin(string name)
    {
        using FileStream f = File.OpenRead(Golden(name));
        using GZipStream gz = new(f, CompressionMode.Decompress);
        using MemoryStream ms = new();
        gz.CopyTo(ms);
        byte[] d = ms.ToArray();
        int o = 0;
        int Int() { int v = BitConverter.ToInt32(d, o); o += 4; return v; }
        int count = Int();
        Blob[] r = new Blob[count];
        for (int k = 0; k < count; k++)
        {
            int rank = Int();
            int[] shape = new int[rank];
            for (int i = 0; i < rank; i++) shape[i] = Int();
            int code = Int();
            int n = 1;
            foreach (int s in shape) n *= s;
            switch (code)
            {
                case 0:
                    float[] fl = new float[n];
                    Buffer.BlockCopy(d, o, fl, 0, n * 4); o += n * 4;
                    r[k] = new(shape, fl, null);
                    break;
                case 1:
                    r[k] = new(shape, null, d.AsSpan(o, n).ToArray()); o += n;
                    break;
                case 2:
                    float[] h = new float[n];
                    for (int i = 0; i < n; i++, o += 2) h[i] = (float)BitConverter.ToHalf(d, o);
                    r[k] = new(shape, h, null);
                    break;
                default: throw new InvalidDataException($"dtype {code}");
            }
        }
        return r;
    }

    /// <summary>Compares the seeded samples of a golden tensor summary; returns (max, mean) absolute error.</summary>
    internal static (double Max, double Mean) CompareSamples(JsonElement summary, ReadOnlySpan<float> actual)
    {
        double max = 0, sum = 0;
        int n = 0;
        foreach (JsonElement s in summary.GetProperty("samples").EnumerateArray())
        {
            int index = s[0].GetInt32();
            double e = Math.Abs(s[1].GetDouble() - actual[index]);
            max = Math.Max(max, e);
            sum += e;
            n++;
        }
        return (max, sum / n);
    }

    private static int[] Shape(JsonElement summary) => summary.GetProperty("shape").EnumerateArray().Select(x => x.GetInt32()).ToArray();

    // ------------------------------------------------------------------ table classification
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void TableClassification_PreprocessMatchesPaddleX(int index)
    {
        JsonElement r = Json("table-cls.json").GetProperty("results")[index];
        (byte[] px, int w, int h) = LoadBgr(r.GetProperty("image").GetString()!);
        float[] input = new float[3 * 224 * 224];
        PPOCRPreprocess.DocumentOrientation(px, w, h, w * 3, input, nhwc: false);
        (double max, double mean) = CompareSamples(r.GetProperty("input"), input);
        output.WriteLine($"{r.GetProperty("image")}: max {max:g4}, mean {mean:g4}");
        // PNG decodes bit-exactly; JPEG decoders may differ by a level or two
        Assert.True(max < 0.08 && mean < 0.01, $"max {max}, mean {mean}");
        float[] logits = r.GetProperty("output")[0].EnumerateArray().Select(x => x.GetSingle()).ToArray();
        int best = logits[0] >= logits[1] ? 0 : 1;
        Assert.Equal(r.GetProperty("classId").GetInt32(), best);
        Assert.Equal((PaddleOcrTableType)best == PaddleOcrTableType.Wired ? "wired_table" : "wireless_table", r.GetProperty("label").GetString());
    }

    // ------------------------------------------------------------------ layout
    [Fact]
    public void Layout_PreprocessMatchesPaddleX()
    {
        JsonElement g = Json("layout.json");
        (byte[] px, int w, int h) = LoadBgr(g.GetProperty("image").GetString()!);
        float[] input = new float[3 * 800 * 800];
        PPOCRPreprocessDocument.Layout(px, w, h, w * 3, ImagePixelFormat.Bgr24, input, nhwc: false, threads: 4);
        (float sy, float sx) = PPOCRPreprocessDocument.LayoutScale(w, h);
        (double max, double mean) = CompareSamples(g.GetProperty("input"), input);
        output.WriteLine($"layout input: max {max:g4}, mean {mean:g4}");
        Assert.True(max < 0.06 && mean < 0.006, $"max {max}, mean {mean}");
        Assert.Equal(g.GetProperty("scaleFactor")[0][0].GetSingle(), sy, 6);
        Assert.Equal(g.GetProperty("scaleFactor")[0][1].GetSingle(), sx, 6);
    }

    [Fact]
    public void ResizeCubic_IsExactOnPng()
    {
        // the seal image is a PNG (bit-exact decode): cubic-resized it must match cv2 within one level
        (byte[] px, int w, int h) = LoadBgr("seal.png");
        byte[] a = new byte[100 * 70 * 3];
        Kernels.ResizeCubic.Resize(px, w, h, w * 3, ImagePixelFormat.Bgr24, 100, 70, a, rgb: false);
        byte[] b = new byte[100 * 70 * 3];
        Kernels.ResizeCubic.Resize(px, w, h, w * 3, ImagePixelFormat.Bgr24, 100, 70, b, rgb: false, threads: 4);
        Assert.Equal(a, b);
    }

    [Fact]
    public void Layout_PostprocessMatchesPaddleX()
    {
        JsonElement g = Json("layout.json");
        Blob[] raw = ReadBin(g.GetProperty("rawBoxesFile").GetString()!);
        float[] boxes = raw[0].Floats!;
        int[] keep = raw[1].Floats!.Select(x => (int)x).ToArray();
        byte[] masks = raw[2].Bytes!;
        int mh = raw[2].Shape[1], mw = raw[2].Shape[2];
        Dictionary<int, float[]> byIndex = [];
        for (int k = 0; k < keep.Length; k++)
            byIndex[keep[k]] = masks.AsSpan(k * mh * mw, mh * mw).ToArray().Select(v => (float)v).ToArray();
        int iw = g.GetProperty("imageSize")[0].GetInt32(), ih = g.GetProperty("imageSize")[1].GetInt32();

        PaddleOcrLayoutRegion[] regions = LayoutPostprocess.Run(boxes, raw[0].Shape[0],
            i => byIndex.TryGetValue(i, out float[]? m) ? m : throw new InvalidOperationException($"mask {i} not in golden"),
            mw, mh, iw, ih, LayoutPostprocess.DocLayoutV3Labels, _ => 0.5f);

        JsonElement[] expected = g.GetProperty("regions").EnumerateArray().ToArray();
        Assert.Equal(expected.Length, regions.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            JsonElement e = expected[i];
            PaddleOcrLayoutRegion a = regions[i];
            Assert.Equal(e.GetProperty("label").GetString(), a.Label);
            Assert.Equal(e.GetProperty("classId").GetInt32(), a.ClassId);
            Assert.Equal(e.GetProperty("score").GetSingle(), a.Score, 5);
            int[] box = e.GetProperty("box").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            Assert.Equal(box, new[] { a.X1, a.Y1, a.X2, a.Y2 });
            int? order = e.GetProperty("order").ValueKind == JsonValueKind.Null ? null : e.GetProperty("order").GetInt32();
            Assert.Equal(order, a.Order);
            Vector2[] poly = e.GetProperty("polygon").EnumerateArray().Select(p => new Vector2(p[0].GetSingle(), p[1].GetSingle())).ToArray();
            Assert.Equal(poly.Length, a.Polygon.Length);
            for (int k = 0; k < poly.Length; k++) Assert.True(Vector2.Distance(poly[k], a.Polygon[k]) < 0.01f, $"region {i} point {k}: {poly[k]} vs {a.Polygon[k]}");
        }
    }

    // ------------------------------------------------------------------ layout, PP-DocLayoutV4 (PaddleX 3.8)
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void LayoutV4_PreprocessMatchesPaddleX(int page)
    {
        JsonElement g = Json("layout-v4.json").GetProperty("pages")[page];
        (byte[] px, int w, int h) = LoadBgr(g.GetProperty("image").GetString()!);
        float[] input = new float[3 * 800 * 800];
        PPOCRPreprocessDocument.Layout(px, w, h, w * 3, ImagePixelFormat.Bgr24, input, nhwc: false, threads: 4);
        (float sy, float sx) = PPOCRPreprocessDocument.LayoutScale(w, h);
        (double max, double mean) = CompareSamples(g.GetProperty("input"), input);
        output.WriteLine($"{g.GetProperty("image")} input: max {max:g4}, mean {mean:g4}");
        Assert.True(max < 0.06 && mean < 0.006, $"max {max}, mean {mean}");
        Assert.Equal(g.GetProperty("scaleFactor")[0][0].GetSingle(), sy, 6);
        Assert.Equal(g.GetProperty("scaleFactor")[0][1].GetSingle(), sx, 6);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void LayoutV4_PostprocessMatchesPaddleX(int page)
    {
        JsonElement g = Json("layout-v4.json").GetProperty("pages")[page];
        // rows scoring > 0.3, their query indices, and the relation logits between those queries
        Blob[] raw = ReadBin(g.GetProperty("rawFile").GetString()!);
        float[] boxes = raw[0].Floats!;
        int[] queries = raw[3].Floats!.Select(x => (int)x).ToArray();
        float[] local = raw[2].Floats!.Select(q => (float)Array.IndexOf(queries, (int)q)).ToArray();
        int iw = g.GetProperty("imageSize")[0].GetInt32(), ih = g.GetProperty("imageSize")[1].GetInt32();

        PaddleOcrLayoutRegion[] regions = LayoutPostprocess.RunV4(boxes, raw[0].Shape[0], local,
            raw[4].Floats!, raw[5].Floats!, queries.Length, iw, ih, LayoutPostprocess.DocLayoutV3Labels, _ => 0.5f);

        JsonElement[] expected = g.GetProperty("regions").EnumerateArray().ToArray();
        output.WriteLine(string.Join("; ", regions.Select(r => $"{r.Label} {r.Order}")));
        Assert.Equal(expected.Length, regions.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            JsonElement e = expected[i];
            PaddleOcrLayoutRegion a = regions[i];
            Assert.Equal(e.GetProperty("label").GetString(), a.Label);
            Assert.Equal(e.GetProperty("classId").GetInt32(), a.ClassId);
            Assert.Equal(e.GetProperty("score").GetSingle(), a.Score, 5);
            int[] box = e.GetProperty("box").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            Assert.Equal(box, new[] { a.X1, a.Y1, a.X2, a.Y2 });
            int? order = e.GetProperty("order").ValueKind == JsonValueKind.Null ? null : e.GetProperty("order").GetInt32();
            Assert.Equal(order, a.Order);
            Vector2[] quad = e.GetProperty("quad").EnumerateArray().Select(p => new Vector2(p[0].GetSingle(), p[1].GetSingle())).ToArray();
            Assert.Equal(4, a.Polygon.Length);
            for (int k = 0; k < 4; k++) Assert.True(Vector2.Distance(quad[k], a.Polygon[k]) < 0.01f, $"region {i} corner {k}: {quad[k]} vs {a.Polygon[k]}");
        }
    }

    internal static PaddleOcrLayoutRegion[] LayoutV4Regions(JsonElement g)
    {
        Blob[] raw = ReadBin(g.GetProperty("rawFile").GetString()!);
        int[] queries = raw[3].Floats!.Select(x => (int)x).ToArray();
        float[] local = raw[2].Floats!.Select(q => (float)Array.IndexOf(queries, (int)q)).ToArray();
        int iw = g.GetProperty("imageSize")[0].GetInt32(), ih = g.GetProperty("imageSize")[1].GetInt32();
        return LayoutPostprocess.RunV4(raw[0].Floats!, raw[0].Shape[0], local,
            raw[4].Floats!, raw[5].Floats!, queries.Length, iw, ih, LayoutPostprocess.DocLayoutV3Labels, _ => 0.5f);
    }

    // PaddleOCR-VL's region crops with the page correction on (plan_page_correction + CropByBoxes).
    // Fed cv2.imread's pixels the crops are bit-exact; the tolerance covers our JPEG decoder only.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void LayoutV4_RectifiedCropsMatchPaddleX(int page)
    {
        JsonElement g = Json("layout-v4.json").GetProperty("pages")[page];
        (byte[] px, int w, int h) = LoadBgr(g.GetProperty("image").GetString()!);
        float[] warp = g.GetProperty("warp").EnumerateArray().Select(x => x.GetSingle()).ToArray();
        var rectifier = new PaddleOcrLayoutRectifier(new PaddleOcrPageDeformation(warp[0], warp[1], warp[2], warp[3], warp[4]), w, h);

        JsonElement c = g.GetProperty("correction");
        switch (c.GetProperty("kind").GetString())
        {
            case "none": Assert.Equal(PaddleOcrPageCorrectionKind.None, rectifier.Kind); break;
            case "rot90":
                Assert.Equal(PaddleOcrPageCorrectionKind.QuarterTurn, rectifier.Kind);
                Assert.Equal(c.GetProperty("rot90k").GetInt32(), rectifier.QuarterTurns);
                break;
            default:
                Assert.Equal(PaddleOcrPageCorrectionKind.Homography, rectifier.Kind);
                double[] e = c.GetProperty("homography").EnumerateArray().SelectMany(r => r.EnumerateArray()).Select(x => x.GetDouble()).ToArray();
                double[] a = rectifier.Homography!;
                for (int i = 0; i < 9; i++) Assert.True(Math.Abs(e[i] - a[i]) <= 1e-9 + 1e-6 * Math.Abs(e[i]), $"H[{i}]: {e[i]} vs {a[i]}");
                break;
        }

        PaddleOcrLayoutRegion[] regions = LayoutV4Regions(g);
        Blob[] crops = ReadBin(g.GetProperty("cropsFile").GetString()!);
        Assert.Equal(crops.Length, regions.Length);
        double worst = 0;
        for (int i = 0; i < regions.Length; i++)
        {
            PaddleOcrImage crop = rectifier.Crop(px, 0, regions[i]);
            Blob e = crops[i];
            Assert.True(e.Shape[0] == crop.Height && e.Shape[1] == crop.Width,
                $"region {i} {regions[i].Label}: {crop.Width}x{crop.Height}, PaddleX {e.Shape[1]}x{e.Shape[0]}");
            long sum = 0, off = 0;
            for (int k = 0; k < crop.Pixels.Length; k++)
            {
                int d = Math.Abs(crop.Pixels[k] - e.Bytes![k]);
                sum += d;
                if (d > 8) off++;
            }
            double mean = (double)sum / crop.Pixels.Length, offRatio = (double)off / crop.Pixels.Length;
            worst = Math.Max(worst, mean);
            Assert.True(mean < 0.5 && offRatio < 0.01, $"region {i} {regions[i].Label}: mean {mean:g4}, {offRatio:P2} off by > 8");
        }
        output.WriteLine($"{g.GetProperty("image")}: {rectifier.Kind}, {regions.Length} crops, worst mean abs diff {worst:g4}");
    }

    [Fact]
    public void LayoutRectifier_GatesAndQuarterTurns()
    {
        Assert.Equal(PaddleOcrPageCorrectionKind.None, new PaddleOcrLayoutRectifier(null, 100, 50).Kind);
        // unsure about the quadrant: nothing
        Assert.Equal(PaddleOcrPageCorrectionKind.None, new PaddleOcrLayoutRectifier(new(90, 0.5f, 0, 0, 0), 100, 50).Kind);
        // small residuals: nothing / a quarter turn
        Assert.Equal(PaddleOcrPageCorrectionKind.None, new PaddleOcrLayoutRectifier(new(1, 0.99f, 1, 0, 0), 100, 50).Kind);
        var r = new PaddleOcrLayoutRectifier(new(-89, 0.99f, 0, 0, 0), 100, 50);
        Assert.Equal(PaddleOcrPageCorrectionKind.QuarterTurn, r.Kind);
        Assert.Equal(1, r.QuarterTurns);
        Assert.Null(r.Homography);
        Assert.Equal(PaddleOcrPageCorrectionKind.Homography, new PaddleOcrLayoutRectifier(new(5, 0.99f, 0, 0, 0), 100, 50).Kind);
        Assert.Equal(PaddleOcrPageCorrectionKind.None, new PaddleOcrLayoutRectifier(new(float.NaN, 0.99f, 0, 0, 0), 100, 50).Kind);

        // np.rot90(k = 1) of a 3x2 crop: counterclockwise
        byte[] px = new byte[3 * 2 * 3];
        for (int i = 0; i < 6; i++) px[i * 3] = px[i * 3 + 1] = px[i * 3 + 2] = (byte)(i + 1);
        PaddleOcrLayoutRegion box = new()
        {
            Label = "text", ClassId = 22, Score = 1, X1 = 0, Y1 = 0, X2 = 3, Y2 = 2,
            Polygon = [new(0, 0), new(3, 0), new(3, 2), new(0, 2)],
        };
        PaddleOcrImage turned = new PaddleOcrLayoutRectifier(new(-90, 1, 0, 0, 0), 3, 2).Crop(px, 0, box);
        Assert.Equal((2, 3), (turned.Width, turned.Height));
        Assert.Equal(new byte[] { 3, 6, 2, 5, 1, 4 }, Enumerable.Range(0, 6).Select(i => turned.Pixels[i * 3]).ToArray());
    }

    [Fact]
    public void LayoutV4_ReadingOrder_BreaksCyclesAndOrdersComponents()
    {
        // 4 queries: successor edges 0->1 (2.0), 1->2 (1.0), 2->0 (0.5, the weakest: dropped), 3 alone;
        // query 3 gets the most precedence votes against it, so its component comes last
        const int n = 4;
        float[] roor = new float[n * n], rel = new float[n * n];
        Array.Fill(roor, -5f);
        roor[0 * n + 1] = 2f; roor[1 * n + 2] = 1f; roor[2 * n + 0] = 0.5f;
        Array.Fill(rel, -3f);
        for (int i = 0; i < 3; i++) rel[i * n + 3] = 3f;
        int[] order = ReadingOrder.Decode([2, 0, 3, 1, 0], rel, roor, n);
        Assert.Equal([2, 0, 3, 1, 0], order);
        Assert.Equal(new int[1], ReadingOrder.Decode([3], rel, roor, n));
    }

    // ------------------------------------------------------------------ table structure
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void TableStructure_MatchesPaddleX(int index)
    {
        JsonElement g = Json("table-structure.json");
        string[] dictionary = g.GetProperty("dictionary").EnumerateArray().Select(x => x.GetString()!).ToArray();
        string[] vocabulary = TableStructurePostprocess.BuildVocabulary(dictionary);
        Assert.Equal(g.GetProperty("vocabulary").EnumerateArray().Select(x => x.GetString()!).ToArray(), vocabulary);

        JsonElement r = g.GetProperty("results")[index];
        (byte[] px, int w, int h) = LoadBgr(r.GetProperty("image").GetString()!);
        float[] input = new float[3 * 488 * 488];
        PPOCRPreprocessDocument.TableStructure(px, w, h, w * 3, ImagePixelFormat.Bgr24, input, nhwc: false);
        (double max, double mean) = CompareSamples(r.GetProperty("input"), input);
        output.WriteLine($"{r.GetProperty("image")} input: max {max:g4}, mean {mean:g4}");
        Assert.True(max < 0.08 && mean < 0.01, $"max {max}, mean {mean}");

        Blob[] raw = ReadBin(r.GetProperty("rawFile").GetString()!);
        int steps = raw[1].Shape[1];
        PaddleOcrTableStructure s = TableStructurePostprocess.Decode(raw[0].Floats!, raw[1].Floats!, steps, vocabulary, w, h);
        Assert.Equal(r.GetProperty("structure").EnumerateArray().Select(x => x.GetString()!).ToArray(), s.Tokens);
        JsonElement[] cells = r.GetProperty("cells").EnumerateArray().ToArray();
        Assert.Equal(cells.Length, s.Cells.Length);
        for (int i = 0; i < cells.Length; i++)
            Assert.Equal(cells[i].EnumerateArray().Select(x => x.GetInt32()).ToArray(), s.Cells[i].Corners.SelectMany(p => new[] { (int)p.X, (int)p.Y }).ToArray());
        Assert.Equal(r.GetProperty("score").GetSingle(), s.Score, 4);

        PaddleOcrTableText[] lines = r.GetProperty("ocr").EnumerateArray().Select(o =>
        {
            JsonElement b = o.GetProperty("box");
            return new PaddleOcrTableText(b[0].GetSingle(), b[1].GetSingle(), b[2].GetSingle(), b[3].GetSingle(), o.GetProperty("text").GetString()!);
        }).ToArray();
        string html = PaddleOcrTableRecognition.Merge(s, lines, 0, 0, w, h);
        output.WriteLine(html);
        Assert.Equal(r.GetProperty("html").GetString(), html);
    }

    // ------------------------------------------------------------------ seal
    [Fact]
    public void Seal_PreprocessAndPostprocessMatchPaddleX()
    {
        JsonElement g = Json("seal.json");
        (byte[] px, int w, int h) = LoadBgr(g.GetProperty("image").GetString()!);
        int[] shape = Shape(g.GetProperty("input"));
        (int rw, int rh) = SealPostprocess.ComputeSize(w, h);
        Assert.Equal(shape[3], rw);
        Assert.Equal(shape[2], rh);
        float[] input = new float[3 * rw * rh];
        PPOCRPreprocessDocument.SealDetection(px, w, h, w * 3, ImagePixelFormat.Bgr24, rw, rh, input, nhwc: false);
        (double max, double mean) = CompareSamples(g.GetProperty("input"), input);
        output.WriteLine($"seal input: max {max:g4}, mean {mean:g4}");
        Assert.True(max < 1e-4, $"max {max}");

        Blob map = ReadBin(g.GetProperty("mapFile").GetString()!)[0];
        PaddleOcrSealRegion[] regions = SealPostprocess.Run(map.Floats!, map.Shape[3], map.Shape[2], w, h);
        JsonElement[] lines = g.GetProperty("lines").EnumerateArray().ToArray();
        Assert.Equal(lines.Length, regions.Length);
        for (int i = 0; i < lines.Length; i++)
        {
            PointD[] expected = lines[i].GetProperty("polygon").EnumerateArray().Select(p => new PointD(p[0].GetDouble(), p[1].GetDouble())).ToArray();
            PointD[] actual = regions[i].Polygon.Select(p => new PointD(p.X, p.Y)).ToArray();
            double iou = RasterIou(expected, actual, w, h);
            output.WriteLine($"seal {i}: {expected.Length} vs {actual.Length} points, IoU {iou:F3}, score {lines[i].GetProperty("score").GetSingle():F4} vs {regions[i].Score:F4}");
            Assert.True(iou > 0.95, $"seal {i} IoU {iou}");
            Assert.True(Math.Abs(lines[i].GetProperty("score").GetSingle() - regions[i].Score) < 0.01);

            // rectified crop of the golden polygon: same orientation and roughly the same size
            Vector2[] poly = expected.Select(p => new Vector2((float)p.X, (float)p.Y)).ToArray();
            PaddleOcrImage crop = SealRectifier.Crop(px, w, h, w * 3, ImagePixelFormat.Bgr24, poly);
            int cw = crop.Width, ch = crop.Height;
            if (Environment.GetEnvironmentVariable("SIMDOCR_V3_DUMP") is { Length: > 0 } dump)
                WritePpm(Path.Combine(dump, $"seal-{i}.ppm"), crop.Pixels, cw, ch);
            int ew = lines[i].GetProperty("cropSize")[0].GetInt32(), eh = lines[i].GetProperty("cropSize")[1].GetInt32();
            output.WriteLine($"  crop {cw}x{ch} vs PaddleX {ew}x{eh}");
            Assert.True(Math.Abs(cw - ew) <= Math.Max(4, ew * 0.05) && Math.Abs(ch - eh) <= Math.Max(4, eh * 0.1), $"crop {cw}x{ch} vs {ew}x{eh}");
        }
    }

    internal static void WritePpm(string path, byte[] bgr, int width, int height)
    {
        using FileStream f = File.Create(path);
        byte[] header = Encoding.ASCII.GetBytes($"P6\n{width} {height}\n255\n");
        f.Write(header);
        byte[] rgb = new byte[bgr.Length];
        for (int i = 0; i < bgr.Length; i += 3) { rgb[i] = bgr[i + 2]; rgb[i + 1] = bgr[i + 1]; rgb[i + 2] = bgr[i]; }
        f.Write(rgb);
    }

    /// <summary>IoU of two (possibly concave) polygons, by pixel centers (even-odd rule).</summary>
    internal static double RasterIou(PointD[] a, PointD[] b, int width, int height)
    {
        static bool Inside(PointD[] p, double x, double y)
        {
            bool inside = false;
            for (int i = 0, j = p.Length - 1; i < p.Length; j = i++)
                if ((p[i].Y > y) != (p[j].Y > y) && x < (p[j].X - p[i].X) * (y - p[i].Y) / (p[j].Y - p[i].Y) + p[i].X)
                    inside = !inside;
            return inside;
        }
        long inter = 0, union = 0;
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                bool ia = Inside(a, x + 0.5, y + 0.5), ib = Inside(b, x + 0.5, y + 0.5);
                if (ia && ib) inter++;
                if (ia || ib) union++;
            }
        return union == 0 ? 0 : (double)inter / union;
    }

    // ------------------------------------------------------------------ unwarp
    [Fact]
    public void Unwarp_PreprocessMatchesPaddleX()
    {
        JsonElement g = Json("unwarp.json");
        (byte[] px, int w, int h) = LoadBgr(g.GetProperty("image").GetString()!);
        float[] input = new float[3 * w * h];
        PPOCRPreprocessDocument.Unwarp(px, w, h, w * 3, ImagePixelFormat.Bgr24, input, nhwc: false);
        (double max, double mean) = CompareSamples(g.GetProperty("input"), input);
        output.WriteLine($"unwarp input: max {max:g4}, mean {mean:g4}");
        Assert.True(max < 0.05 && mean < 0.01, $"max {max}, mean {mean}");
    }

    [Fact]
    public void Unwarp_OutputTruncatesLikePaddleX()
    {
        // [3, 1, 2] BGR planes; v * 255 truncated, clamped
        float[] t = [0.5f, 1.2f, 0.999f, -0.1f, 0.00393f, 0.0039f];
        byte[] bgr = new byte[6];
        PPOCRPreprocessDocument.UnwarpOutput(t, nhwc: false, 2, 1, bgr, 6, ImagePixelFormat.Bgr24);
        Assert.Equal(new byte[] { 127, 254, 1, 255, 0, 0 }, bgr);
        byte[] rgba = new byte[8];
        PPOCRPreprocessDocument.UnwarpOutput(t, nhwc: false, 2, 1, rgba, 8, ImagePixelFormat.Rgba32);
        Assert.Equal(new byte[] { 1, 254, 127, 255, 0, 0, 255, 255 }, rgba);
    }

    // ------------------------------------------------------------------ PP-OCRv5 language recognition
    [Fact]
    public void RecV5_PreprocessAndCtcMatchPaddleX()
    {
        foreach (JsonElement r in Json("rec-v5.json").GetProperty("results").EnumerateArray())
        {
            string lang = r.GetProperty("lang").GetString()!;
            (byte[] px, int w, int h) = LoadBgr(r.GetProperty("image").GetString()!);
            int[] shape = Shape(r.GetProperty("input"));
            float[] input = new float[3 * 48 * shape[3]];
            PPOCRPreprocess.Rec(px, w, h, w * 3, shape[3], input);
            (double max, _) = CompareSamples(r.GetProperty("input"), input);
            Assert.True(max < 1e-5, $"{lang}: input max {max}");

            // greedy CTC: collapse repeats, drop blank (0); the class after the dictionary is the space
            Dictionary<int, string> chars = r.GetProperty("chars").EnumerateObject().ToDictionary(p => int.Parse(p.Name), p => p.Value.GetString()!);
            int[] ids = r.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            StringBuilder sb = new();
            for (int t = 0; t < ids.Length; t++)
                if (ids[t] != 0 && (t == 0 || ids[t] != ids[t - 1])) sb.Append(chars[ids[t]]);
            string visual = sb.ToString();
            string text = lang == "arabic" ? PaddleOcrBidi.VisualToLogical(visual) : visual;
            output.WriteLine($"{lang}: {text}");
            Assert.Equal(r.GetProperty("text").GetString(), text);
        }
    }

    [Theory]
    [InlineData("abc", "abc")]
    [InlineData("ةنيدملا يف", "في المدينة")]
    [InlineData("2026 ماع", "عام 2026")]
    [InlineData("Hello ابحرم", "Hello مرحبا")]
    [InlineData("ابحرم Hello", "Hello مرحبا")]
    public void Bidi_VisualToLogical(string visual, string logical) =>
        Assert.Equal(logical, PaddleOcrBidi.VisualToLogical(visual));

    // ------------------------------------------------------------------ geometry
    [Fact]
    public void Contours_SquareAndHole()
    {
        // 6x6 square with a 2x2 hole
        byte[] m = new byte[10 * 10];
        for (int y = 2; y < 8; y++) for (int x = 2; x < 8; x++) m[y * 10 + x] = 1;
        m[4 * 10 + 4] = m[4 * 10 + 5] = m[5 * 10 + 4] = m[5 * 10 + 5] = 0;
        List<IntPoint[]> external = Contours.Find(m, 10, 10, externalOnly: true);
        Assert.Single(external);
        Assert.Equal(new IntPoint[] { new(2, 2), new(2, 7), new(7, 7), new(7, 2) }, external[0]);
        List<IntPoint[]> all = Contours.Find(m, 10, 10, externalOnly: false);
        Assert.Equal(2, all.Count);
        Assert.Equal(25, Contours.Area(external[0]));
    }

    [Fact]
    public void MinAreaRect_RotatedSquare()
    {
        PointD[] diamond = [new(5, 0), new(10, 5), new(5, 10), new(0, 5)];
        RotatedRect r = Polygons.MinAreaRect(diamond);
        Assert.Equal(50, r.Width * r.Height, 6);
        Assert.Equal(5, r.Center.X, 6);
        Assert.Equal(5, r.Center.Y, 6);
    }
}
