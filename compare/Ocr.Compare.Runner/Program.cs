using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

// Ocr.Compare.Runner run    --dataset <dir> --results <dir> [--rounds 2] [--only <substring>] [--profile <name>] [--timeout <minutes>]
// Ocr.Compare.Runner report --dataset <dir> --results <dir> [--profile <name>]
//
// --profile picks the configuration list: default (x64 with AVX2, CUDA GPU), noavx (x64 without AVX) or linux-arm64.
//
// run: every configuration once per round, in alternating order (A..Z, Z..A, ...), one process each; a result
// file that already exists is skipped, so an interrupted run resumes.
// report: medians, memory and accuracy (scored like the dataset's scripts/evaluate.py) as Markdown tables.

CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
if (args.Length == 0) return Usage();
var opts = new Dictionary<string, string>();
for (int i = 1; i + 1 < args.Length; i += 2) opts[args[i].TrimStart('-')] = args[i + 1];
string dataset = Path.GetFullPath(opts.GetValueOrDefault("dataset") ?? throw new ArgumentException("--dataset is required"));
string results = Path.GetFullPath(opts.GetValueOrDefault("results") ?? throw new ArgumentException("--results is required"));
string root = FindRoot();
Config[] profile = Configs.For(opts.GetValueOrDefault("profile") ?? "default");
TimeSpan timeout = TimeSpan.FromMinutes(double.Parse(opts.GetValueOrDefault("timeout") ?? "40"));

return args[0] switch
{
    "run" => Run(int.Parse(opts.GetValueOrDefault("rounds") ?? "2"), opts.GetValueOrDefault("only")),
    "report" => Report(),
    _ => Usage(),
};

static int Usage()
{
    Console.Error.WriteLine("usage: run|report --dataset <dir> --results <dir> [--rounds N] [--only <id substring>] [--profile default|noavx|linux-arm64] [--timeout <minutes>]");
    return 2;
}

int Run(int rounds, string? only)
{
    Config[] configs = profile.Where(c => only is null || c.Id.Contains(only, StringComparison.OrdinalIgnoreCase)).ToArray();
    Directory.CreateDirectory(results);
    for (int round = 1; round <= rounds; round++)
    {
        IEnumerable<Config> order = round % 2 == 1 ? configs : configs.Reverse();
        foreach (Config c in order)
        {
            string output = Path.Combine(results, $"{c.Id}-r{round}.json");
            if (File.Exists(output)) { Console.WriteLine($"skip {Path.GetFileName(output)}"); continue; }
            string exe = Path.Combine(root, c.Exe);
            if (!File.Exists(exe)) throw new FileNotFoundException($"build first: dotnet build Compare.slnx -c Release (and -p:PaddleRuntime=mkl / cu118)", exe);
            var psi = new ProcessStartInfo(exe)
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                WorkingDirectory = Path.GetDirectoryName(exe)!,
            };
            foreach (string a in new[] { "--model", c.Model, "--device", c.Device, "--dataset", dataset, "--out", output })
                psi.ArgumentList.Add(a);
            if (c.NeedsCuda118)
            {
                string? cuda = Environment.GetEnvironmentVariable("CUDA_PATH_V11_8");
                if (cuda is null) throw new InvalidOperationException("CUDA 11.8 is required for the PaddleSharp CUDA runs (CUDA_PATH_V11_8 is not set)");
                psi.Environment["PATH"] = Path.Combine(cuda, "bin") + Path.PathSeparator + Environment.GetEnvironmentVariable("PATH");
            }
            Console.WriteLine($"round {round}: {c.Id}");
            using Process p = Process.Start(psi)!;
            var log = new StringBuilder();
            p.OutputDataReceived += (_, e) => { if (e.Data is not null) lock (log) log.AppendLine(e.Data); };
            p.ErrorDataReceived += (_, e) => { if (e.Data is not null) lock (log) log.AppendLine(e.Data); };
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            if (!p.WaitForExit(timeout)) { p.Kill(true); Console.WriteLine("  timed out"); continue; }
            p.WaitForExit();
            string text = log.ToString();
            Console.WriteLine(p.ExitCode == 0 ? "  " + text.Trim().Split('\n')[^1].Trim() : $"  FAILED ({p.ExitCode}):\n{text}");
            if (p.ExitCode != 0) File.WriteAllText(Path.Combine(results, $"{c.Id}-r{round}.failed.txt"), text);
        }
    }
    return 0;
}

int Report()
{
    Dictionary<string, Gt[]> truth = Scoring.LoadTruth(Path.Combine(dataset, "metadata.json"));
    int upright = truth.Values.Sum(g => g.Count(x => x.Cls == 0)), total = truth.Values.Sum(g => g.Length);
    var rows = new List<Row>();
    foreach (Config c in profile)
    {
        var runs = Directory.GetFiles(results, $"{c.Id}-r*.json").Order()
            .Select(f => JsonNode.Parse(File.ReadAllText(f))!).ToArray();
        if (runs.Length == 0) continue;
        JsonNode first = runs[0];
        var preds = first["rows"]!.AsArray().ToDictionary(r => (string)r!["file"]!, r => r!["texts"]!.AsArray().Select(t => (string)t!).ToArray());
        var all = Scoring.Score(truth, preds, uprightOnly: false);
        var up = Scoring.Score(truth, preds, uprightOnly: true);
        var upNoSpace = Scoring.Score(truth, preds, uprightOnly: true, ignoreSpaces: true);
        bool sameText = runs.All(r => r["rows"]!.AsArray().Select(x => x!["texts"]!.ToJsonString())
            .SequenceEqual(first["rows"]!.AsArray().Select(x => x!["texts"]!.ToJsonString())));
        double S(JsonNode r, string k) => (double)r["summary"]![k]!;
        rows.Add(new Row(c, runs.Length,
            runs.Select(r => S(r, "medianMs")).ToArray(),
            runs.Average(r => S(r, "loadMs")),
            runs.Average(r => S(r, "peakWorkingSetMb")),
            runs.Average(r => S(r, "peakPrivateMb")),   // 0 on Linux: the OS has no peak private bytes counter
            all, up, upNoSpace, sameText,
            (string?)first["info"]!["package"] ?? "", (string?)first["info"]!["framework"] ?? ""));
    }

    var md = new StringBuilder();
    if (rows.Count > 0)
    {
        JsonNode info = JsonNode.Parse(File.ReadAllText(Directory.GetFiles(results, $"{rows[0].Config.Id}-r*.json").Order().First()))!["info"]!;
        md.AppendLine($"Machine: {(string?)info["cpu"] ?? "?"}, {(string?)info["os"] ?? "?"}, {(int?)info["processorCount"]} logical processors.");
        md.AppendLine();
    }
    md.AppendLine($"Dataset: {truth.Count} images, {total} lines ({upright} upright, {total - upright} upside down).");
    md.AppendLine();
    md.AppendLine("| Group | Library | Framework | Model | Device | Median ms | Rounds | Load ms | Peak WS MB | Peak private MB | Exact lines (all) | CER (all) | Exact lines (upright) | CER (upright) | CER (upright, spaces ignored) |");
    md.AppendLine("|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    foreach (Row r in rows)
    {
        md.AppendLine($"| {r.Config.Group} | {r.Config.Library} | {r.Config.Framework} | {r.Config.Model} | {r.Config.Device} | " +
            $"{r.Medians.Average():F1} | {string.Join(" / ", r.Medians.Select(m => m.ToString("F1")))} | {r.LoadMs:F0} | {r.PeakWs:F0} | {(r.PeakPrivate > 0 ? r.PeakPrivate.ToString("F0") : "n/a")} | " +
            $"{r.All.Exact}/{r.All.Lines} | {r.All.Cer * 100:F2}% | {r.Upright.Exact}/{r.Upright.Lines} | {r.Upright.Cer * 100:F2}% | {r.UprightNoSpace.Cer * 100:F2}% |" +
            (r.SameText ? "" : " ⚠ output differs between rounds"));
    }
    string[] failed = Directory.GetFiles(results, "*.failed.txt").Select(f => Path.GetFileName(f)[..^".failed.txt".Length]).Order().ToArray();
    if (failed.Length > 0)
    {
        md.AppendLine();
        md.AppendLine("Failed runs (no result; see the .failed.txt next to them): " + string.Join(", ", failed) + ".");
    }
    md.AppendLine();
    md.AppendLine("Packages:");
    foreach (var g in rows.GroupBy(r => r.Package)) md.AppendLine($"- {g.Key} ({string.Join(", ", g.Select(r => r.FrameworkDescription).Distinct())})");
    string path = Path.Combine(results, "report.md");
    File.WriteAllText(path, md.ToString());
    Console.Write(md);
    Console.WriteLine($"\nwritten {path}");
    return 0;
}

string FindRoot()
{
    for (string? d = AppContext.BaseDirectory; d is not null; d = Path.GetDirectoryName(d))
        if (File.Exists(Path.Combine(d, "Compare.slnx"))) return d;
    throw new InvalidOperationException("Compare.slnx not found above " + AppContext.BaseDirectory);
}

record Config(string Group, string Library, string Framework, string Model, string Device, string Exe, bool NeedsCuda118 = false)
{
    public string Id => $"{Library}-{Framework}-{Model}-{Device}".ToLowerInvariant().Replace(".", "");
}

static class Configs
{
    static string Exe(string project, string variant, string tfm)
    {
        string dir = Path.Combine([project, "bin", .. (variant.Length > 0 ? new[] { variant } : []), "Release", tfm]);
        return Path.Combine(dir, project + (OperatingSystem.IsWindows() ? ".exe" : ""));
    }

    static readonly string Simd10 = Exe("Ocr.Compare.SimdPaddleOCR", "", "net10.0");
    static readonly string Simd48 = Exe("Ocr.Compare.SimdPaddleOCR", "", "net48");
    static readonly string Ov10 = Exe("Ocr.Compare.OpenVINO", "", "net10.0");
    static readonly string Ov48 = Exe("Ocr.Compare.OpenVINO", "", "net48");
    static string Ps(string runtime, string tfm) => Exe("Ocr.Compare.PaddleSharp", runtime, tfm);

    static readonly string[] Simd = ["tiny", "small", "medium"];
    static readonly string[] Paddle = ["mobile", "server"];

    public static Config[] For(string profile) => profile switch
    {
        // the 5800X + RTX 3080 Ti run in docs/*/compare.md
        "default" =>
        [
            .. Simd.Select(m => new Config("CPU", "SimdPaddleOCR", "net10.0", m, "cpu", Simd10)),
            .. Simd.Select(m => new Config("CPU", "OpenVINO.NET", "net10.0", m, "cpu", Ov10)),
            .. Paddle.Select(m => new Config("CPU", "PaddleSharp", "net10.0", m, "mkldnn", Ps("mkl", "net10.0"))),
            .. Simd.Select(m => new Config(".NET Framework", "SimdPaddleOCR", "net48", m, "cpu", Simd48)),
            new Config(".NET Framework", "OpenVINO.NET", "net48", "tiny", "cpu", Ov48),
            new Config(".NET Framework", "PaddleSharp", "net48", "mobile", "mkldnn", Ps("mkl", "net48")),
            .. Simd.Select(m => new Config("GPU", "SimdPaddleOCR", "net10.0", m, "vulkan", Simd10)),
            .. Paddle.Select(m => new Config("GPU", "PaddleSharp", "net10.0", m, "cuda", Ps("cu118", "net10.0"), NeedsCuda118: true)),
        ],
        // x64 without AVX: PaddleSharp needs the openblas-noavx runtime (the mkl one requires AVX)
        "noavx" =>
        [
            .. Simd.Select(m => new Config("CPU", "SimdPaddleOCR", "net10.0", m, "cpu", Simd10)),
            .. Simd.Select(m => new Config("CPU", "OpenVINO.NET", "net10.0", m, "cpu", Ov10)),
            .. Paddle.Select(m => new Config("CPU", "PaddleSharp", "net10.0", m, "blas", Ps("noavx", "net10.0"))),
            .. Simd.Select(m => new Config(".NET Framework", "SimdPaddleOCR", "net48", m, "cpu", Simd48)),
            new Config(".NET Framework", "OpenVINO.NET", "net48", "tiny", "cpu", Ov48),
            new Config(".NET Framework", "PaddleSharp", "net48", "mobile", "blas", Ps("noavx", "net48")),
            .. Simd.Select(m => new Config("GPU", "SimdPaddleOCR", "net10.0", m, "vulkan", Simd10)),
        ],
        "linux-arm64" =>
        [
            .. Simd.Select(m => new Config("CPU", "SimdPaddleOCR", "net10.0", m, "cpu", Simd10)),
            .. Simd.Select(m => new Config("CPU", "OpenVINO.NET", "net10.0", m, "cpu", Ov10)),
            .. Paddle.Select(m => new Config("CPU", "PaddleSharp", "net10.0", m, "blas", Ps("linux-arm64", "net10.0"))),
        ],
        _ => throw new ArgumentException($"unknown profile {profile}"),
    };
}

record Row(Config Config, int Rounds, double[] Medians, double LoadMs, double PeakWs, double PeakPrivate,
    Score All, Score Upright, Score UprightNoSpace, bool SameText, string Package, string FrameworkDescription);

record Gt(string Text, int Cls);

record Score(int Exact, int Lines, double Cer);

/// <summary>Port of score_text in the dataset's scripts/evaluate.py (exact lines, CER over code points).</summary>
static class Scoring
{
    public static Dictionary<string, Gt[]> LoadTruth(string metadata)
    {
        JsonNode meta = JsonNode.Parse(File.ReadAllText(metadata))!;
        return meta["images"]!.AsArray().ToDictionary(
            i => (string)i!["file"]!,
            i => i!["lines"]!.AsArray().Select(l => new Gt((string)l!["text"]!, (int)l["cls_degrees"]!)).ToArray());
    }

    public static Score Score(Dictionary<string, Gt[]> truth, Dictionary<string, string[]> predicted, bool uprightOnly, bool ignoreSpaces = false)
    {
        int exact = 0, lines = 0;
        long errors = 0, chars = 0;
        foreach ((string file, Gt[] gt) in truth)
        {
            if (!predicted.TryGetValue(file, out string[]? pred)) continue;
            var remaining = pred.Select(p => Normalize(p, ignoreSpaces)).ToList();
            foreach (Gt g in gt)
            {
                if (uprightOnly && g.Cls != 0) continue;
                lines++;
                string text = Normalize(g.Text, ignoreSpaces);
                int[] expected = CodePoints(text);
                chars += expected.Length;
                int at = remaining.IndexOf(text);
                if (at >= 0) { remaining.RemoveAt(at); exact++; continue; }
                int best = expected.Length;
                foreach (string actual in remaining) best = Math.Min(best, Levenshtein(expected, CodePoints(actual)));
                errors += best;
            }
        }
        return new Score(exact, lines, chars == 0 ? 0 : (double)errors / chars);
    }

    static string Normalize(string s, bool ignoreSpaces) => ignoreSpaces ? string.Concat(s.Where(c => !char.IsWhiteSpace(c))) : s;

    static int[] CodePoints(string s) => s.EnumerateRunes().Select(r => r.Value).ToArray();

    static int Levenshtein(int[] a, int[] b)
    {
        if (a.Length == 0) return b.Length;
        if (b.Length == 0) return a.Length;
        int[] prev = Enumerable.Range(0, b.Length + 1).ToArray(), cur = new int[b.Length + 1];
        for (int i = 1; i <= a.Length; i++)
        {
            cur[0] = i;
            for (int j = 1; j <= b.Length; j++)
                cur[j] = Math.Min(Math.Min(prev[j] + 1, cur[j - 1] + 1), prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1));
            (prev, cur) = (cur, prev);
        }
        return prev[b.Length];
    }
}
