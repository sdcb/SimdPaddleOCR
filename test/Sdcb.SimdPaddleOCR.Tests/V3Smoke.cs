using System.Diagnostics;
using System.Numerics;
using System.Text.Encodings.Web;
using System.Text.Json;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR.Models.DocLayoutV3;
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;
using Sdcb.SimdPaddleOCR.Models.DocumentUnwarping;
using Sdcb.SimdPaddleOCR.Models.SealDetection;
using Sdcb.SimdPaddleOCR.Models.TableClassification;
using Sdcb.SimdPaddleOCR.Models.TableStructure;

namespace Sdcb.SimdPaddleOCR.Tests;

/// <summary>
/// 3.0 model smoke and benchmark on the real model packages, checked against the PaddleX goldens in
/// <c>test/assets/v3/goldens</c> (see <c>build/create-v3-goldens.py</c>):
/// <code>
/// --v3 tablecls|table|rec-v5|seal|unwarp|layout|all [--engine sharp|cpu|vulkan|metal|auto] [--assets test/assets/v3] [--out json]
/// --benchmark-v3 tablecls|table|rec-v5|seal|unwarp|layout|layout-v4 [--engine ...] [--count 20] [--warmup 1] [--assets ...] [--out json]
/// </code>
/// The smoke exits 1 when a semantic result differs from PaddleX (labels, recognized text, seal outlines).
/// </summary>
internal static class V3Smoke
{
    private static readonly string[] Names = ["tablecls", "table", "rec-v5", "seal", "unwarp", "layout", "layout-v4"];

    private static readonly JsonSerializerOptions JsonOut = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    /// <summary>The 11 PP-OCRv5 language packages, keyed like the goldens' <c>lang</c>.</summary>
    internal static readonly (string Lang, Func<Stream> Model, Func<Stream> Dictionary)[] Languages =
    [
        ("korean", Models.KoreanV5.KoreanV5Model.OpenRead, Models.KoreanV5.KoreanV5Model.OpenDictionary),
        ("eslav", Models.EastSlavicV5.EastSlavicV5Model.OpenRead, Models.EastSlavicV5.EastSlavicV5Model.OpenDictionary),
        ("cyrillic", Models.CyrillicV5.CyrillicV5Model.OpenRead, Models.CyrillicV5.CyrillicV5Model.OpenDictionary),
        ("arabic", Models.ArabicV5.ArabicV5Model.OpenRead, Models.ArabicV5.ArabicV5Model.OpenDictionary),
        ("th", Models.ThaiV5.ThaiV5Model.OpenRead, Models.ThaiV5.ThaiV5Model.OpenDictionary),
        ("el", Models.GreekV5.GreekV5Model.OpenRead, Models.GreekV5.GreekV5Model.OpenDictionary),
        ("devanagari", Models.DevanagariV5.DevanagariV5Model.OpenRead, Models.DevanagariV5.DevanagariV5Model.OpenDictionary),
        ("ta", Models.TamilV5.TamilV5Model.OpenRead, Models.TamilV5.TamilV5Model.OpenDictionary),
        ("te", Models.TeluguV5.TeluguV5Model.OpenRead, Models.TeluguV5.TeluguV5Model.OpenDictionary),
        ("latin", Models.LatinV5.LatinV5Model.OpenRead, Models.LatinV5.LatinV5Model.OpenDictionary),
        ("en", Models.EnglishV5.EnglishV5Model.OpenRead, Models.EnglishV5.EnglishV5Model.OpenDictionary),
    ];

    private sealed record Options(string Engine, OcrBackend Backend, string Assets, string? Out, int Count, int Warmup)
    {
        /// <summary>IntraOpThreads of the document-model stages in --benchmark-v3; 0 is the library default.</summary>
        public int Threads { get; init; }
        /// <summary>--benchmark-v3: callers running at once (each its own session), reports calls per second.</summary>
        public int Concurrency { get; init; } = 1;
    }

    public static int Run(string[] args) => RunCore(args, benchmark: false);
    public static int Benchmark(string[] args) => RunCore(args, benchmark: true);

    private static int RunCore(string[] args, bool benchmark)
    {
        string? name = null, outPath = null, assets = null;
        string engine = "sharp";
        int count = 20, warmup = 1, threads = 0, concurrency = 1;
        for (int i = 0; i < args.Length; i++)
        {
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"missing value for {args[i]}");
            switch (args[i])
            {
                case "--engine": engine = Next().ToLowerInvariant(); break;
                case "--out": outPath = Next(); break;
                case "--assets": assets = Next(); break;
                case "--count": count = int.Parse(Next()); break;
                case "--warmup": warmup = int.Parse(Next()); break;
                case "--threads": threads = int.Parse(Next()); break;
                case "--concurrency": concurrency = int.Parse(Next()); break;
                default:
                    if (name is null && !args[i].StartsWith("--")) name = args[i].ToLowerInvariant();
                    else throw new ArgumentException($"unknown argument: {args[i]}");
                    break;
            }
        }
        string usage = benchmark
            ? "usage: --benchmark-v3 tablecls|table|rec-v5|seal|unwarp|layout|layout-v4 [--engine sharp|cpu|vulkan|metal|auto] [--count N] [--warmup N] [--assets dir] [--out json]"
            : "usage: --v3 tablecls|table|rec-v5|seal|unwarp|layout|layout-v4|all [--engine sharp|cpu|vulkan|metal|auto] [--assets dir] [--out json]";
        if (name is null || (benchmark && name.Contains(','))) throw new ArgumentException(usage);
        if (!benchmark)
            foreach (string n in name.Split(',', StringSplitOptions.RemoveEmptyEntries))
                if (!(Names.Contains(n) || n == "all")) throw new ArgumentException(usage);
        if (count < 1 || warmup < 0) throw new ArgumentException(usage);
        OcrBackend backend = engine switch
        {
            "sharp" or "cpu" => OcrBackend.Cpu,
            "metal" => OcrBackend.Metal,
            "vulkan" => OcrBackend.Vulkan,
            "auto" => OcrBackend.Auto,
            _ => throw new ArgumentException($"unknown engine: {engine}"),
        };
        Options o = new(engine, backend, Path.GetFullPath(assets ?? FindAssets()), outPath, count, warmup) { Threads = threads, Concurrency = concurrency };
        if (benchmark) return RunBenchmark(name, o);

        // "all", or a comma-separated subset (CI runs the light models on every platform)
        string[] run = name == "all" ? Names : name.Split(',', StringSplitOptions.RemoveEmptyEntries);
        foreach (string n in run)
            if (!Names.Contains(n)) throw new ArgumentException($"unknown model: {n}");
        var report = new Dictionary<string, object>();
        int failures = 0;
        foreach (string n in run)
        {
            (int failed, object rows) = n switch
            {
                "tablecls" => TableCls(o),
                "table" => Table(o),
                "rec-v5" => RecV5(o),
                "seal" => Seal(o),
                "unwarp" => Unwarp(o),
                "layout" => Layout(o),
                "layout-v4" => LayoutV4(o),
                _ => throw new InvalidOperationException(),
            };
            failures += failed;
            report[n] = rows;
        }
        Console.WriteLine($"[v3 {engine}] {string.Join(", ", run)}: {(failures == 0 ? "OK" : $"{failures} FAILED")}");
        if (outPath is not null)
            File.WriteAllText(outPath, JsonSerializer.Serialize(new { engine, results = report }, JsonOut));
        return failures == 0 ? 0 : 1;
    }

    private static string FindAssets()
    {
        foreach (string start in new[] { Environment.CurrentDirectory, AppContext.BaseDirectory })
        {
            for (DirectoryInfo? d = new(start); d is not null; d = d.Parent)
            {
                string candidate = Path.Combine(d.FullName, "test", "assets", "v3");
                if (File.Exists(Path.Combine(candidate, "goldens", "table-cls.json"))) return candidate;
            }
        }
        throw new DirectoryNotFoundException("test/assets/v3 not found; pass --assets <dir>");
    }

    private static JsonElement Golden(Options o, string file)
    {
        using FileStream s = File.OpenRead(Path.Combine(o.Assets, "goldens", file));
        return JsonDocument.Parse(s).RootElement.Clone();
    }

    internal static (byte[] Pixels, int Width, int Height) LoadBgr(string path)
    {
        using IImageRowReader reader = ImageCodecs.OpenRowReader(File.OpenRead(path), PixelFormat.Bgr24);
        int width = reader.Width, height = reader.Height, stride = checked(width * 3);
        byte[] pixels = new byte[checked(stride * height)];
        for (int y = 0; y < height;) y += reader.ReadRows(pixels.AsSpan(y * stride), height - y, stride);
        return (pixels, width, height);
    }

    // ------------------------------------------------------------------ table classification
    private static (int, object) TableCls(Options o)
    {
        JsonElement g = Golden(o, "table-cls.json");
        long t0 = Stopwatch.GetTimestamp();
        using var classifier = new PaddleOcrTableClassifier(TableClassificationModel.OpenRead(),
            new PaddleOcrTableClassifierOptions { Backend = o.Backend });
        double loadMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        float tolerance = o.Backend == OcrBackend.Cpu ? 0.005f : 0.03f;
        int failed = 0;
        var rows = new List<object>();
        foreach (JsonElement r in g.GetProperty("results").EnumerateArray())
        {
            string image = r.GetProperty("image").GetString()!;
            (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, image));
            long t1 = Stopwatch.GetTimestamp();
            PaddleOcrTableClassification c = classifier.Classify(px, w, h);
            double ms = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;
            int expected = r.GetProperty("classId").GetInt32();
            float expectedScore = r.GetProperty("score").GetSingle();
            bool ok = (int)c.Type == expected && Math.Abs(c.Score - expectedScore) <= tolerance;
            if (!ok) failed++;
            Console.WriteLine($"[v3 {o.Engine}] tablecls {image}: {c.Type} {c.Score:F4} (PaddleX class {expected} {expectedScore:F4}) {ms,7:F1} ms {(ok ? "OK" : "WRONG")}");
            rows.Add(new { image, label = c.Type.ToString(), score = c.Score, ms });
        }
        Console.WriteLine($"[v3 {o.Engine}] tablecls model load {loadMs:F0} ms");
        return (failed, rows);
    }

    // ------------------------------------------------------------------ table structure (+ OCR merge)
    private static (int, object) Table(Options o)
    {
        JsonElement g = Golden(o, "table-structure.json");
        long t0 = Stopwatch.GetTimestamp();
        using var structure = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary(),
            new PaddleOcrTableStructureRecognizerOptions { Backend = o.Backend });
        double loadMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        using var ocr = new PaddleOcrAll(PaddleOcrModelSet.Load(Models.ChineseV6Tiny.ChineseV6TinyModels.Default), new PaddleOcrOptions
        {
            Detector = new PaddleOcrDetectorOptions { Backend = o.Backend },
            Classifier = new PaddleOcrClassifierOptions { Backend = o.Backend },
            Recognizer = new PaddleOcrRecognizerOptions { Backend = o.Backend },
        });
        // cell corners are integer pixels of the source image; fp32 GPU storage keeps them within a pixel or two
        int cornerTolerance = o.Backend == OcrBackend.Cpu ? 1 : 3;
        int failed = 0;
        var rows = new List<object>();
        foreach (JsonElement r in g.GetProperty("results").EnumerateArray())
        {
            string image = r.GetProperty("image").GetString()!;
            (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, image));
            long t1 = Stopwatch.GetTimestamp();
            PaddleOcrTableStructure s = structure.Recognize(px, w, h);
            double ms = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;

            string[] tokens = r.GetProperty("structure").EnumerateArray().Select(x => x.GetString()!).ToArray();
            int[][] cells = r.GetProperty("cells").EnumerateArray().Select(c => c.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToArray();
            string? problem = null;
            if (!s.Tokens.SequenceEqual(tokens))
                problem = $"structure differs ({s.Tokens.Length} tokens, PaddleX {tokens.Length}): {s.Html}";
            else if (s.Cells.Length != cells.Length)
                problem = $"{s.Cells.Length} cells, PaddleX {cells.Length}";
            else
            {
                int worst = 0;
                for (int i = 0; i < cells.Length; i++)
                    for (int k = 0; k < 8; k++) worst = Math.Max(worst, Math.Abs((int)(k % 2 == 0 ? s.Cells[i].Corners[k / 2].X : s.Cells[i].Corners[k / 2].Y) - cells[i][k]));
                if (worst > cornerTolerance) problem = $"cell corner off by {worst} px";
            }

            // PaddleX's own OCR lines merged into our structure must give PaddleX's HTML
            PaddleOcrTableText[] goldenLines = r.GetProperty("ocr").EnumerateArray().Select(l =>
            {
                JsonElement b = l.GetProperty("box");
                return new PaddleOcrTableText(b[0].GetSingle(), b[1].GetSingle(), b[2].GetSingle(), b[3].GetSingle(), l.GetProperty("text").GetString()!);
            }).ToArray();
            string html = PaddleOcrTableRecognition.Merge(s, goldenLines, 0, 0, w, h);
            if (problem is null && html != r.GetProperty("html").GetString()) problem = $"merged HTML differs: {html}";

            // end to end with PP-OCRv6 tiny reading the text (its text differs from PaddleX's server OCR)
            long t2 = Stopwatch.GetTimestamp();
            PaddleOcrResult text = ocr.Run(px, w, h);
            string e2e = PaddleOcrTableRecognition.Merge(s, text.Lines);
            double e2eMs = Stopwatch.GetElapsedTime(t2).TotalMilliseconds + ms;

            if (problem is not null) failed++;
            Console.WriteLine($"[v3 {o.Engine}] table {image} {w}x{h}: {s.Tokens.Length} tokens, {s.Cells.Length} cells, score {s.Score:F4}, " +
                $"{ms,6:F1} ms {(problem is null ? "OK" : $"WRONG: {problem}")}");
            Console.WriteLine($"[v3 {o.Engine}] table {image} with PP-OCRv6 tiny ({text.Lines.Length} lines, {e2eMs:F1} ms): {e2e}");
            rows.Add(new { image, tokens = s.Tokens.Length, cells = s.Cells.Length, score = s.Score, ms, html, e2e, e2eMs });
        }
        Console.WriteLine($"[v3 {o.Engine}] table model load {loadMs:F0} ms");
        return (failed, rows);
    }

    // ------------------------------------------------------------------ PP-OCRv5 language recognition
    private static (int, object) RecV5(Options o)
    {
        JsonElement g = Golden(o, "rec-v5.json");
        int failed = 0;
        var rows = new List<object>();
        foreach (JsonElement r in g.GetProperty("results").EnumerateArray())
        {
            string lang = r.GetProperty("lang").GetString()!;
            var pkg = Languages.Single(x => x.Lang == lang);
            string image = r.GetProperty("image").GetString()!;
            string expected = r.GetProperty("text").GetString()!;
            (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, image));
            using Stream model = pkg.Model(), dict = pkg.Dictionary();
            using var recognizer = new PaddleOcrRecognizer(model, dict, new PaddleOcrRecognizerOptions { Backend = o.Backend });
            long t1 = Stopwatch.GetTimestamp();
            PaddleOcrRecognitionResult result = recognizer.Recognize(px, w, h);
            double ms = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;
            bool ok = result.Text == expected;
            if (!ok) failed++;
            Console.WriteLine($"[v3 {o.Engine}] rec-v5 {lang,-10} {(ok ? "OK   " : "WRONG")} {ms,7:F1} ms score {result.Score:F4} \"{result.Text}\"{(ok ? "" : $" (PaddleX \"{expected}\")")}");
            rows.Add(new { lang, text = result.Text, score = result.Score, rtl = recognizer.ReordersRightToLeft, ms });
        }
        return (failed, rows);
    }

    // ------------------------------------------------------------------ seal detection + recognition
    private static (int, object) Seal(Options o)
    {
        JsonElement g = Golden(o, "seal.json");
        string image = g.GetProperty("image").GetString()!;
        (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, image));
        using var detector = new PaddleOcrSealDetector(SealDetectionModel.OpenRead(), new PaddleOcrSealDetectorOptions { Backend = o.Backend });
        using PaddleOcrModelSet models = PaddleOcrModelSet.Load(Models.ChineseV6Medium.ChineseV6MediumModels.Default);
        using var recognizer = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span,
            new PaddleOcrRecognizerOptions { Backend = o.Backend });
        var seal = new PaddleOcrSealRecognizer(detector, recognizer);

        long t1 = Stopwatch.GetTimestamp();
        PaddleOcrSealLine[] lines = seal.Run(px, w, h);
        double ms = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;

        JsonElement[] expected = g.GetProperty("lines").EnumerateArray().ToArray();
        int failed = 0;
        if (lines.Length != expected.Length)
        {
            failed++;
            Console.WriteLine($"[v3 {o.Engine}] seal: {lines.Length} regions, PaddleX {expected.Length} WRONG");
        }
        var rows = new List<object>();
        bool[] used = new bool[lines.Length];
        foreach (JsonElement e in expected)
        {
            Vector2[] poly = e.GetProperty("polygon").EnumerateArray()
                .Select(p => new Vector2(p[0].GetSingle(), p[1].GetSingle())).ToArray();
            string text = e.GetProperty("text").GetString()!;
            int best = -1;
            double bestIou = 0;
            for (int i = 0; i < lines.Length; i++)
            {
                if (used[i]) continue;
                double iou = MaskIou(poly, lines[i].Region.Polygon, w, h);
                if (iou > bestIou) (best, bestIou) = (i, iou);
            }
            // the goldens' text comes from PP-OCRv5_mobile_rec, here PP-OCRv6 medium reads the crop:
            // the outline and the line size are what must match, the text only roughly
            double cer = best < 0 ? 1 : Cer(lines[best].Text, text);
            bool ok = best >= 0 && bestIou >= 0.9 && cer <= 0.34;
            if (best >= 0) used[best] = true;
            if (!ok) failed++;
            Console.WriteLine($"[v3 {o.Engine}] seal region IoU {bestIou:F3} text \"{(best < 0 ? "" : lines[best].Text)}\" (PaddleX \"{text}\", CER {cer:F2}) {(ok ? "OK" : "WRONG")}");
            if (best >= 0)
                rows.Add(new
                {
                    iou = bestIou,
                    text = lines[best].Text,
                    score = lines[best].Score,
                    regionScore = lines[best].Region.Score,
                    lineWidth = lines[best].LineWidth,
                    lineHeight = lines[best].LineHeight,
                });
        }
        Console.WriteLine($"[v3 {o.Engine}] seal {image} {w}x{h}: {lines.Length} regions, {ms:F1} ms (detect + rectify + recognize)");
        return (failed, rows);
    }

    // ------------------------------------------------------------------ document unwarping
    private static (int, object) Unwarp(Options o)
    {
        JsonElement g = Golden(o, "unwarp.json");
        string image = g.GetProperty("image").GetString()!;
        (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, image));
        (byte[] quarter, int qw, int qh) = LoadBgr(Path.Combine(o.Assets, "goldens", g.GetProperty("quarterFile").GetString()!));
        long t0 = Stopwatch.GetTimestamp();
        using var unwarper = new PaddleOcrDocumentUnwarper(DocumentUnwarpingModel.OpenRead(), new PaddleOcrDocumentUnwarperOptions { Backend = o.Backend });
        double loadMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        long t1 = Stopwatch.GetTimestamp();
        byte[] flat = unwarper.Unwarp(px, w, h);
        double ms = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;

        // PaddleX's output thumbnailed like the golden (cv2.INTER_AREA at 1/4: 4x4 box means)
        if (qw != w / 4 || qh != h / 4) throw new InvalidDataException("golden thumbnail size mismatch");
        double se = 0;
        double[] means = new double[3];
        for (int y = 0; y < qh; y++)
            for (int x = 0; x < qw; x++)
                for (int c = 0; c < 3; c++)
                {
                    int sum = 0;
                    for (int dy = 0; dy < 4; dy++)
                        for (int dx = 0; dx < 4; dx++)
                            sum += flat[((y * 4 + dy) * w + x * 4 + dx) * 3 + c];
                    double d = sum / 16.0 - quarter[(y * qw + x) * 3 + c];
                    se += d * d;
                }
        for (int i = 0; i < w * h; i++)
            for (int c = 0; c < 3; c++) means[c] += flat[i * 3 + c];
        for (int c = 0; c < 3; c++) means[c] /= (double)w * h;
        double mse = se / (qw * qh * 3);
        double psnr = mse == 0 ? 99 : 10 * Math.Log10(255 * 255 / mse);
        // CPU / fp32 GPU match PaddleX to a few grey levels at most (JPEG decode differences); 30 dB still
        // fails a wrongly sampled grid, a flipped channel order or a shifted image
        bool ok = psnr >= 30;
        Console.WriteLine($"[v3 {o.Engine}] unwarp {image} {w}x{h}: PSNR {psnr:F1} dB vs PaddleX (1/4 thumbnail), " +
            $"means B {means[0]:F1} G {means[1]:F1} R {means[2]:F1}, {ms:F1} ms (load {loadMs:F0} ms) {(ok ? "OK" : "WRONG")}");
        return (ok ? 0 : 1, new[] { new { image, psnr, ms } });
    }

    /// <summary>IoU of two polygons rasterized on the image grid (even-odd fill at pixel centers).</summary>
    internal static double MaskIou(ReadOnlySpan<Vector2> a, ReadOnlySpan<Vector2> b, int width, int height)
    {
        bool[] ma = Fill(a, width, height), mb = Fill(b, width, height);
        long inter = 0, union = 0;
        for (int i = 0; i < ma.Length; i++)
        {
            if (ma[i] && mb[i]) inter++;
            if (ma[i] || mb[i]) union++;
        }
        return union == 0 ? 0 : (double)inter / union;
    }

    private static bool[] Fill(ReadOnlySpan<Vector2> poly, int width, int height)
    {
        bool[] mask = new bool[width * height];
        List<float> xs = [];
        for (int y = 0; y < height; y++)
        {
            float py = y + 0.5f;
            xs.Clear();
            for (int i = 0; i < poly.Length; i++)
            {
                Vector2 p = poly[i], q = poly[(i + 1) % poly.Length];
                if ((p.Y <= py && q.Y > py) || (q.Y <= py && p.Y > py))
                    xs.Add(p.X + (py - p.Y) / (q.Y - p.Y) * (q.X - p.X));
            }
            xs.Sort();
            for (int k = 0; k + 1 < xs.Count; k += 2)
            {
                int x0 = Math.Max(0, (int)Math.Ceiling(xs[k] - 0.5f)), x1 = Math.Min(width - 1, (int)Math.Floor(xs[k + 1] - 0.5f));
                for (int x = x0; x <= x1; x++) mask[y * width + x] = true;
            }
        }
        return mask;
    }

    internal static double Cer(string actual, string expected)
    {
        int[] a = actual.EnumerateRunes().Select(r => r.Value).ToArray(), e = expected.EnumerateRunes().Select(r => r.Value).ToArray();
        if (e.Length == 0) return a.Length == 0 ? 0 : 1;
        int[] prev = new int[a.Length + 1], cur = new int[a.Length + 1];
        for (int j = 0; j <= a.Length; j++) prev[j] = j;
        for (int i = 1; i <= e.Length; i++)
        {
            cur[0] = i;
            for (int j = 1; j <= a.Length; j++)
                cur[j] = Math.Min(Math.Min(cur[j - 1] + 1, prev[j] + 1), prev[j - 1] + (e[i - 1] == a[j - 1] ? 0 : 1));
            (prev, cur) = (cur, prev);
        }
        return (double)prev[a.Length] / e.Length;
    }

    // ------------------------------------------------------------------ layout analysis
    private static (int, object) Layout(Options o)
    {
        JsonElement g = Golden(o, "layout.json");
        string image = g.GetProperty("image").GetString()!;
        int iw = g.GetProperty("imageSize")[0].GetInt32(), ih = g.GetProperty("imageSize")[1].GetInt32();
        (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, image));
        long t0 = Stopwatch.GetTimestamp();
        using var detector = new PaddleOcrLayoutDetector(DocLayoutV3Model.OpenRead(),
            new PaddleOcrLayoutDetectorOptions { Backend = o.Backend });
        double loadMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        long t1 = Stopwatch.GetTimestamp();
        PaddleOcrLayoutRegion[] regions = detector.Detect(px, w, h);
        double ms = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;

        JsonElement[] expected = g.GetProperty("regions").EnumerateArray().ToArray();
        int failed = 0;
        // fp16 storage on the GPU can flip mask pixels at a region's edge, so outlines are compared by
        // overlap; classes, boxes and the reading order must agree exactly
        double iouFloor = o.Backend == OcrBackend.Cpu ? 0.98 : 0.96;
        string? firstProblem = null;
        if (w != iw || h != ih) throw new InvalidDataException($"golden is {iw}x{ih}, image decodes to {w}x{h}");
        if (regions.Length != expected.Length)
        {
            failed++;
            firstProblem = $"{regions.Length} regions, PaddleX {expected.Length}";
            Console.WriteLine($"[v3 {o.Engine}] layout: {firstProblem} WRONG");
        }
        var rows = new List<object>();
        for (int i = 0; i < Math.Min(regions.Length, expected.Length); i++)
        {
            JsonElement e = expected[i];
            PaddleOcrLayoutRegion a = regions[i];
            string label = e.GetProperty("label").GetString()!;
            int classId = e.GetProperty("classId").GetInt32();
            int? order = e.GetProperty("order").ValueKind == JsonValueKind.Null ? null : e.GetProperty("order").GetInt32();
            float score = e.GetProperty("score").GetSingle();
            int[] box = e.GetProperty("box").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            Vector2[] poly = e.GetProperty("polygon").EnumerateArray()
                .Select(p => new Vector2(p[0].GetSingle(), p[1].GetSingle())).ToArray();
            double boxIou = MaskIou(
                [new Vector2(box[0], box[1]), new Vector2(box[2], box[1]), new Vector2(box[2], box[3]), new Vector2(box[0], box[3])],
                [new Vector2(a.X1, a.Y1), new Vector2(a.X2, a.Y1), new Vector2(a.X2, a.Y2), new Vector2(a.X1, a.Y2)], w, h);
            double polyIou = MaskIou(poly, a.Polygon, w, h);
            bool ok = a.Label == label && a.ClassId == classId && a.Order == order && boxIou >= iouFloor && polyIou >= iouFloor;
            if (!ok)
            {
                failed++;
                firstProblem ??= $"region {i}: {a.Label}/{a.ClassId} order {a.Order} (PaddleX {label}/{classId} order {order}), box IoU {boxIou:F3}, polygon IoU {polyIou:F3}";
            }
            rows.Add(new { label = a.Label, classId = a.ClassId, order = a.Order, score = a.Score, boxIou, polyIou, ok });
        }
        Console.WriteLine($"[v3 {o.Engine}] layout {image} {w}x{h}: {regions.Length} regions in {ms:F1} ms " +
            $"(load {loadMs:F0} ms), PaddleX {expected.Length} {(failed == 0 ? "OK" : $"WRONG: {firstProblem}")}");
        if (rows.Count > 0)
            Console.WriteLine($"[v3 {o.Engine}] layout first {rows.Count} regions: " +
                string.Join("; ", rows.Take(6).Select(r => r.ToString())));
        return (failed, rows);
    }

    // PP-DocLayoutV4 on the golden pages (PaddleX 3.8): classes, boxes, the reading order and the planned page correction must agree
    // exactly, the quads by overlap, the page deformation within a small tolerance
    private static (int, object) LayoutV4(Options o)
    {
        JsonElement g = Golden(o, "layout-v4.json");
        long t0 = Stopwatch.GetTimestamp();
        using var detector = new PaddleOcrLayoutDetector(DocLayoutV4Model.OpenRead(),
            new PaddleOcrLayoutDetectorOptions { Backend = o.Backend });
        double loadMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        if (!detector.IsDocLayoutV4) throw new InvalidDataException("DocLayoutV4Model was not recognized as PP-DocLayoutV4");
        double iouFloor = o.Backend == OcrBackend.Cpu ? 0.98 : 0.96;
        int failed = 0;
        var pages = new List<object>();
        foreach (JsonElement page in g.GetProperty("pages").EnumerateArray())
        {
            string image = page.GetProperty("image").GetString()!;
            (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, image));
            long t1 = Stopwatch.GetTimestamp();
            PaddleOcrLayoutResult result = detector.Analyze(px, w, h);
            double ms = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;
            PaddleOcrLayoutRegion[] regions = result.Regions;
            JsonElement[] expected = page.GetProperty("regions").EnumerateArray().ToArray();
            string? problem = regions.Length == expected.Length ? null : $"{regions.Length} regions, PaddleX {expected.Length}";
            var rows = new List<object>();
            for (int i = 0; i < Math.Min(regions.Length, expected.Length); i++)
            {
                JsonElement e = expected[i];
                PaddleOcrLayoutRegion a = regions[i];
                string label = e.GetProperty("label").GetString()!;
                int? order = e.GetProperty("order").ValueKind == JsonValueKind.Null ? null : e.GetProperty("order").GetInt32();
                int[] box = e.GetProperty("box").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                Vector2[] quad = e.GetProperty("quad").EnumerateArray()
                    .Select(p => new Vector2(p[0].GetSingle(), p[1].GetSingle())).ToArray();
                // boxes are rounded to whole pixels: allow one pixel of drift per edge
                int boxDiff = new[] { a.X1 - box[0], a.Y1 - box[1], a.X2 - box[2], a.Y2 - box[3] }.Max(Math.Abs);
                double quadIou = MaskIou(quad, a.Polygon, w, h);
                bool ok = a.Label == label && a.Order == order && boxDiff <= 1 && quadIou >= iouFloor;
                if (!ok) problem ??= $"region {i}: {a.Label} order {a.Order} (PaddleX {label} order {order}), box off by {boxDiff} px, quad IoU {quadIou:F3}";
                rows.Add(new { label = a.Label, order = a.Order, score = a.Score, boxDiff, quadIou, ok });
            }
            float[] warp = page.GetProperty("resultWarp").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            PaddleOcrPageDeformation d = result.Deformation ?? throw new InvalidDataException("no deformation from PP-DocLayoutV4");
            float[] got = [d.RollDegrees, d.QuadrantConfidence, d.ShearDegrees, d.KeystoneX, d.KeystoneY];
            float[] tolerance = [0.05f, 0.01f, 0.05f, 0.002f, 0.002f];
            for (int k = 0; k < 5; k++)
                if (!(Math.Abs(got[k] - warp[k]) <= tolerance[k])) problem ??= $"deformation[{k}] {got[k]} vs PaddleX {warp[k]}";
            // the page correction PaddleOCR-VL plans from it, and one rectified crop per region
            var rectifier = new PaddleOcrLayoutRectifier(d, w, h);
            string kind = page.GetProperty("correction").GetProperty("kind").GetString() switch
            {
                "rot90" => nameof(PaddleOcrPageCorrectionKind.QuarterTurn),
                "homography" => nameof(PaddleOcrPageCorrectionKind.Homography),
                _ => nameof(PaddleOcrPageCorrectionKind.None),
            };
            if (rectifier.Kind.ToString() != kind) problem ??= $"correction {rectifier.Kind}, PaddleX {kind}";
            if (regions.Any(r => rectifier.Crop(px, 0, r).IsEmpty)) problem ??= "an empty rectified crop";
            if (problem is not null) failed++;
            Console.WriteLine($"[v3 {o.Engine}] layout-v4 {image} {w}x{h}: {regions.Length} regions in {ms:F1} ms " +
                $"(load {loadMs:F0} ms), roll {d.RollDegrees:F2} deg, {rectifier.Kind}, PaddleX {expected.Length} {(problem is null ? "OK" : $"WRONG: {problem}")}");
            pages.Add(new { image, ms, deformation = got, regions = rows });
        }
        return (failed, pages);
    }

    // ------------------------------------------------------------------ benchmark
    private static int RunBenchmark(string name, Options o)
    {
        double wsLoadedBefore = WorkingSetMb();
        Action work;
        IDisposable[] owned;
        string what;
        switch (name)
        {
            case "tablecls":
            {
                (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, "table-wired.jpg"));
                var c = new PaddleOcrTableClassifier(TableClassificationModel.OpenRead(), new PaddleOcrTableClassifierOptions { Backend = o.Backend, IntraOpThreads = o.Threads });
                work = () => c.Classify(px, w, h);
                owned = [c];
                what = $"table-wired.jpg {w}x{h}";
                break;
            }
            case "table":
            {
                (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, "table-wireless.png"));
                var t = new PaddleOcrTableStructureRecognizer(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary(),
                    new PaddleOcrTableStructureRecognizerOptions { Backend = o.Backend, IntraOpThreads = o.Threads });
                work = () => t.Recognize(px, w, h);
                owned = [t];
                what = $"table-wireless.png {w}x{h} (SLANet_plus, 42 decode steps)";
                break;
            }
            case "rec-v5":
            {
                (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, "rec", "korean.png"));
                using Stream m = Models.KoreanV5.KoreanV5Model.OpenRead(), d = Models.KoreanV5.KoreanV5Model.OpenDictionary();
                var r = new PaddleOcrRecognizer(m, d, new PaddleOcrRecognizerOptions { Backend = o.Backend });
                work = () => r.Recognize(px, w, h);
                owned = [r];
                what = $"rec/korean.png {w}x{h} (korean, 11947 classes)";
                break;
            }
            case "seal":
            {
                (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, "seal.png"));
                var det = new PaddleOcrSealDetector(SealDetectionModel.OpenRead(), new PaddleOcrSealDetectorOptions { Backend = o.Backend, IntraOpThreads = o.Threads });
                work = () => det.Detect(px, w, h);
                owned = [det];
                what = $"seal.png {w}x{h} (detection only)";
                break;
            }
            case "unwarp":
            {
                (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, "unwarp.jpg"));
                var u = new PaddleOcrDocumentUnwarper(DocumentUnwarpingModel.OpenRead(), new PaddleOcrDocumentUnwarperOptions { Backend = o.Backend, IntraOpThreads = o.Threads });
                byte[] dst = new byte[px.Length];
                work = () => u.Unwarp(px, w, h, 0, ImagePixelFormat.Bgr24, dst);
                owned = [u];
                what = $"unwarp.jpg {w}x{h}";
                break;
            }
            case "layout":
            {
                (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, "layout.jpg"));
                var det = new PaddleOcrLayoutDetector(DocLayoutV3Model.OpenRead(), new PaddleOcrLayoutDetectorOptions { Backend = o.Backend, IntraOpThreads = o.Threads });
                work = () => det.Detect(px, w, h);
                owned = [det];
                what = $"layout.jpg {w}x{h} (PP-DocLayoutV3, 800x800)";
                break;
            }
            case "layout-v4":
            {
                (byte[] px, int w, int h) = LoadBgr(Path.Combine(o.Assets, "layout.jpg"));
                var det = new PaddleOcrLayoutDetector(DocLayoutV4Model.OpenRead(), new PaddleOcrLayoutDetectorOptions { Backend = o.Backend, IntraOpThreads = o.Threads });
                work = () => det.Detect(px, w, h);
                owned = [det];
                what = $"layout.jpg {w}x{h} (PP-DocLayoutV4, 800x800)";
                break;
            }
            default: throw new ArgumentException(name);
        }
        try
        {
            for (int i = 0; i < o.Warmup; i++) work();
            if (o.Concurrency > 1)
            {
                for (int i = 0; i < o.Concurrency; i++) work();
                var all = new System.Collections.Concurrent.ConcurrentBag<double>();
                long w0 = Stopwatch.GetTimestamp();
                Parallel.For(0, o.Concurrency, new ParallelOptions { MaxDegreeOfParallelism = o.Concurrency }, _ =>
                {
                    for (int k = 0; k < o.Count; k++)
                    {
                        long t = Stopwatch.GetTimestamp();
                        work();
                        all.Add(Stopwatch.GetElapsedTime(t).TotalMilliseconds);
                    }
                });
                double wall = Stopwatch.GetElapsedTime(w0).TotalMilliseconds;
                double[] st = all.OrderBy(x => x).ToArray();
                Console.WriteLine($"[v3-bench {o.Engine}] {name} concurrency={o.Concurrency}: {st.Length * 1000.0 / wall:F2} calls/s, per-call median {st[st.Length / 2]:F1} ms ({st.Length} calls); working set {WorkingSetMb():F0} MB, threads {System.Diagnostics.Process.GetCurrentProcess().Threads.Count}");
                return 0;
            }
            double wsLoaded = WorkingSetMb(), wsPeak = wsLoaded;
            double[] ms = new double[o.Count];
            for (int i = 0; i < o.Count; i++)
            {
                if (Sdcb.SimdOnnx.Engine.EngineProfile.Enabled) Sdcb.SimdOnnx.Engine.EngineProfile.Reset();
                long t = Stopwatch.GetTimestamp();
                work();
                ms[i] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
                wsPeak = Math.Max(wsPeak, WorkingSetMb());
                // SIMDONNX_PROF=1: per-run CPU operator times, to compare runs of one process
                if (Sdcb.SimdOnnx.Engine.EngineProfile.Enabled)
                    Console.WriteLine($"  run {i} {ms[i],8:F1} ms: " + string.Join(", ", Sdcb.SimdOnnx.Engine.EngineProfile.Operators()
                        .OrderByDescending(kv => kv.Value.Ms).Take(8).Select(kv => $"{kv.Key} {kv.Value.Ms:F0}")));
            }
            double[] sorted = ms.OrderBy(x => x).ToArray();
            double median = sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2;
            Console.WriteLine($"[v3-bench {o.Engine}] {name} {what}: median {median:F2} ms, min {sorted[0]:F2}, max {sorted[^1]:F2} " +
                $"({o.Count} runs, {o.Warmup} warmup); working set before load {wsLoadedBefore:F0} MB, after warmup {wsLoaded:F0} MB, peak {wsPeak:F0} MB");
            if (o.Out is not null)
                File.WriteAllText(o.Out, JsonSerializer.Serialize(new
                {
                    name, engine = o.Engine, input = what, count = o.Count, warmup = o.Warmup,
                    median_ms = median, min_ms = sorted[0], max_ms = sorted[^1], ms,
                    working_set_mb_loaded = wsLoaded, working_set_mb_peak = wsPeak,
                }, JsonOut));
            return 0;
        }
        finally
        {
            foreach (IDisposable d in owned) d.Dispose();
        }
    }

    private static double WorkingSetMb()
    {
        Process process = Process.GetCurrentProcess();
        process.Refresh();
        return process.WorkingSet64 / (1024d * 1024d);
    }
}
