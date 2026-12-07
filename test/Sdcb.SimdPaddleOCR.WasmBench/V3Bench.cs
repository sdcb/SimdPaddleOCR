using System.Diagnostics;
using System.Net.Http;
using System.Text.Json.Nodes;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;

namespace Sdcb.SimdPaddleOCR.WasmBench;

/// <summary>
/// <c>--model v3-&lt;name&gt;</c>: one 3.0 model on one test image, the same cases as the desktop
/// <c>--benchmark-v3</c>. The ONNX (and dictionary) come over HTTP from <c>/v3model/</c>
/// (SimdPaddleOCR.Models/models), the image from <c>/v3/</c> (test/assets/v3), so the WASM
/// bundle does not embed 100+ MB of models.
/// </summary>
internal static class V3Bench
{
    public static async Task<JsonObject> Run(HttpClient http, string name, int count, int warmup)
    {
        count = count > 0 ? count : 10;
        async Task<MemoryStream> Get(string path) => new(await http.GetByteArrayAsync(path));
        async Task<(byte[] px, int w, int h)> Image(string file)
        {
            byte[] bytes = await http.GetByteArrayAsync("/v3/" + file);
            using PixelBuffer img = ImageCodecs.Decode(bytes, PixelFormat.Bgr24);
            byte[] px = new byte[img.Width * img.Height * 3];
            for (int y = 0; y < img.Height; y++)
                img.Pixels.Slice(y * img.Stride, img.Width * 3).CopyTo(px.AsSpan(y * img.Width * 3));
            return (px, img.Width, img.Height);
        }

        Stopwatch load = Stopwatch.StartNew();
        Action work;
        IDisposable owned;
        string input;
        switch (name)
        {
            case "tablecls":
            {
                var (px, w, h) = await Image("table-wired.jpg");
                var c = new PaddleOcrTableClassifier(await Get("/v3model/PP-LCNet_x1_0_table_cls/inference.onnx"),
                    new PaddleOcrTableClassifierOptions { Backend = OcrBackend.Cpu });
                work = () => c.Classify(px, w, h); owned = c; input = $"table-wired.jpg {w}x{h}";
                break;
            }
            case "table":
            {
                var (px, w, h) = await Image("table-wireless.png");
                var t = new PaddleOcrTableStructureRecognizer(await Get("/v3model/SLANet_plus/inference.onnx"),
                    await Get("/v3model/SLANet_plus/dict.txt"), new PaddleOcrTableStructureRecognizerOptions { Backend = OcrBackend.Cpu });
                work = () => t.Recognize(px, w, h); owned = t; input = $"table-wireless.png {w}x{h}";
                break;
            }
            case "rec-v5":
            {
                var (px, w, h) = await Image("rec/korean.png");
                var r = new PaddleOcrRecognizer(await Get("/v3model/korean_PP-OCRv5_mobile_rec/inference.onnx"),
                    await Get("/v3model/korean_PP-OCRv5_mobile_rec/dict.txt"), new PaddleOcrRecognizerOptions { Backend = OcrBackend.Cpu });
                work = () => r.Recognize(px, w, h); owned = r; input = $"rec/korean.png {w}x{h}";
                break;
            }
            case "seal":
            {
                var (px, w, h) = await Image("seal.png");
                var d = new PaddleOcrSealDetector(await Get("/v3model/PP-OCRv4_mobile_seal_det/inference.onnx"),
                    new PaddleOcrSealDetectorOptions { Backend = OcrBackend.Cpu });
                work = () => d.Detect(px, w, h); owned = d; input = $"seal.png {w}x{h}";
                break;
            }
            case "unwarp":
            {
                var (px, w, h) = await Image("unwarp.jpg");
                var u = new PaddleOcrDocumentUnwarper(await Get("/v3model/UVDoc/inference.onnx"),
                    new PaddleOcrDocumentUnwarperOptions { Backend = OcrBackend.Cpu });
                byte[] dst = new byte[px.Length];
                work = () => u.Unwarp(px, w, h, 0, ImagePixelFormat.Bgr24, dst); owned = u; input = $"unwarp.jpg {w}x{h}";
                break;
            }
            case "layout":
            {
                var (px, w, h) = await Image("layout.jpg");
                var l = new PaddleOcrLayoutDetector(await Get("/v3model/PP-DocLayoutV3/inference.onnx"),
                    new PaddleOcrLayoutDetectorOptions { Backend = OcrBackend.Cpu });
                work = () => l.Detect(px, w, h); owned = l; input = $"layout.jpg {w}x{h}";
                break;
            }
            case "layout-v4":
            {
                var (px, w, h) = await Image("layout.jpg");
                var l = new PaddleOcrLayoutDetector(await Get("/v3model/PP-DocLayoutV4/inference.onnx"),
                    new PaddleOcrLayoutDetectorOptions { Backend = OcrBackend.Cpu });
                work = () => l.Detect(px, w, h); owned = l; input = $"layout.jpg {w}x{h} (PP-DocLayoutV4)";
                break;
            }
            default: throw new ArgumentException($"Unsupported v3 model '{name}'. Supported: tablecls, table, rec-v5, seal, unwarp, layout, layout-v4");
        }
        double loadMs = load.Elapsed.TotalMilliseconds;
        using (owned)
        {
            for (int i = 0; i < warmup; i++) work();
            double heapLoaded = GC.GetTotalMemory(false) / 1048576.0, heapPeak = heapLoaded;
            double[] ms = new double[count];
            for (int i = 0; i < count; i++)
            {
                long t = Stopwatch.GetTimestamp();
                work();
                ms[i] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
                heapPeak = Math.Max(heapPeak, GC.GetTotalMemory(false) / 1048576.0);
            }
            double[] s = ms.OrderBy(x => x).ToArray();
            double median = s.Length % 2 == 1 ? s[s.Length / 2] : (s[s.Length / 2 - 1] + s[s.Length / 2]) / 2;
            Console.WriteLine($"[v3-bench wasm] {name} {input}: median {median:F2} ms, min {s[0]:F2}, max {s[^1]:F2} " +
                $"({count} runs, {warmup} warmup); load {loadMs:F0} ms, managed heap after warmup {heapLoaded:F0} MB, peak {heapPeak:F0} MB");
            return new JsonObject
            {
                ["name"] = name, ["engine"] = "wasm", ["input"] = input, ["count"] = count, ["warmup"] = warmup,
                ["median_ms"] = median, ["min_ms"] = s[0], ["max_ms"] = s[^1], ["load_ms"] = loadMs,
                ["managed_heap_mb_loaded"] = heapLoaded, ["managed_heap_mb_peak"] = heapPeak,
                ["ms"] = new JsonArray(ms.Select(x => (JsonNode)x).ToArray()),
            };
        }
    }
}
