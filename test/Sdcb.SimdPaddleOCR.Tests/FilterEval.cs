using System.Text.Json;
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdPaddleOCR.Models.TextLineOrientation;

namespace Sdcb.SimdPaddleOCR.Tests;

/// <summary>
/// Issue #50: accuracy on the dataset's ASCII-only lines (English, digits, ASCII punctuation) for
/// PP-OCRv6 as is, PP-OCRv6 with a printable-ASCII white list, and v6 detection + en_PP-OCRv5 recognition.
/// Scoring follows evaluate.py (exact line matches, then the smallest edit distance to an unconsumed
/// prediction) but counts only ground-truth lines that are pure ASCII. CPU backend, so runs are repeatable.
/// usage: --filter-eval --input dataset [--models tiny,small,medium]
/// </summary>
internal static class FilterEval
{
    public static int Run(string[] args)
    {
        string input = "dataset";
        string[] models = ["tiny", "small", "medium"];
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--input") input = args[++i];
            else if (args[i] == "--models") models = args[++i].Split(',');
            else throw new ArgumentException($"unknown argument: {args[i]}");
        }

        using JsonDocument metadata = JsonDocument.Parse(File.ReadAllText(Path.Combine(input, "metadata.json")));
        var images = metadata.RootElement.GetProperty("images").EnumerateArray()
            .Select(im => (File: im.GetProperty("file").GetString()!,
                Lines: im.GetProperty("lines").EnumerateArray().Select(l => l.GetProperty("text").GetString()!).ToArray()))
            .ToArray();
        var decoded = images.Select(im =>
        {
            using PixelBuffer p = ImageCodecs.Decode(File.ReadAllBytes(Path.Combine(input, im.File)), PixelFormat.Bgr24);
            return (Pixels: p.Pixels.ToArray(), p.Width, p.Height, p.Stride);
        }).ToArray();
        int asciiLines = images.Sum(im => im.Lines.Count(IsAscii));
        Console.WriteLine($"{images.Length} images, {asciiLines} ASCII lines of {images.Sum(im => im.Lines.Length)}");
        Console.WriteLine("| model | recognition | exact ASCII lines | char errors | ms / image |");
        Console.WriteLine("|---|---|---:|---:|---:|");

        foreach (string model in models)
        {
            PaddleOcrOptions options = new()
            {
                Detector = new PaddleOcrDetectorOptions { Backend = OcrBackend.Cpu },
                Recognizer = new PaddleOcrRecognizerOptions { AdaptiveWidth = true, TargetWidth = 320, Backend = OcrBackend.Cpu },
                Classifier = new PaddleOcrClassifierOptions { Backend = OcrBackend.Cpu },
            };
            using (PaddleOcrAll v6 = PaddleOcrAll.Load(BenchEngines.Bundle(model), options))
            {
                Report(model, "v6", Score(v6, null));
                Report(model, "v6 + PrintableAscii", Score(v6, PaddleOcrCharacterFilter.PrintableAscii));
            }
            var detection = BenchEngines.Bundle(model).Detection;
            using PaddleOcrAll v5 = PaddleOcrAll.Load(detection.OpenRead(), TextLineOrientationModel.Provider.OpenRead(),
                Models.EnglishV5.EnglishV5Model.OpenRead(), Models.EnglishV5.EnglishV5Model.OpenDictionary(), options);
            Report(model, "v6 det + en_PP-OCRv5", Score(v5, null));
        }
        return 0;

        void Report(string model, string name, (int Exact, long Errors, long Chars, double Ms) r) =>
            Console.WriteLine($"| {model} | {name} | {r.Exact} / {asciiLines} | {r.Errors} / {r.Chars} | {r.Ms:F1} |");

        (int Exact, long Errors, long Chars, double Ms) Score(PaddleOcrAll ocr, PaddleOcrCharacterFilter? filter)
        {
            PaddleOcrRunOptions run = new() { CharacterFilter = filter ?? PaddleOcrCharacterFilter.None };
            var d0 = decoded[0];
            ocr.Run(d0.Pixels, d0.Width, d0.Height, d0.Stride, ImagePixelFormat.Bgr24, run);   // warm up
            int exact = 0;
            long errors = 0, chars = 0;
            var watch = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < images.Length; i++)
            {
                var d = decoded[i];
                List<string> remaining = [.. ocr.Run(d.Pixels, d.Width, d.Height, d.Stride, ImagePixelFormat.Bgr24, run)
                    .Lines.Select(l => l.Text)];
                // exact matches first over all lines (as evaluate.py), so a Chinese line cannot take an ASCII prediction
                List<string> missed = [];
                foreach (string expected in images[i].Lines)
                {
                    bool hit = remaining.Remove(expected);
                    if (!IsAscii(expected)) continue;
                    chars += expected.Length;
                    if (hit) exact++;
                    else missed.Add(expected);
                }
                foreach (string expected in missed)
                    errors += remaining.Count == 0 ? expected.Length : remaining.Min(a => Levenshtein(expected, a));
            }
            return (exact, errors, chars, watch.Elapsed.TotalMilliseconds / images.Length);
        }
    }

    private static bool IsAscii(string s) => s.All(c => c < 128);

    private static int Levenshtein(string a, string b)
    {
        int[] prev = new int[b.Length + 1], cur = new int[b.Length + 1];
        for (int j = 0; j <= b.Length; j++) prev[j] = j;
        for (int i = 1; i <= a.Length; i++)
        {
            cur[0] = i;
            for (int j = 1; j <= b.Length; j++)
                cur[j] = Math.Min(Math.Min(cur[j - 1] + 1, prev[j] + 1), prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1));
            (prev, cur) = (cur, prev);
        }
        return prev[b.Length];
    }
}
