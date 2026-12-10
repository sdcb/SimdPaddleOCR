using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Ocr.Compare;

/// <summary>One OCR library behind the harness.</summary>
public interface IOcrAdapter : IDisposable
{
    /// <summary>Decodes an image file the way users of this library usually do. Not timed.</summary>
    object Decode(byte[] file);

    /// <summary>Full OCR (detection, 180° classification, recognition) of a decoded image. Timed.</summary>
    string[] Run(object image);

    /// <summary>Frees a decoded image. Not timed.</summary>
    void Release(object image);
}

public sealed class HarnessOptions
{
    public string Model { get; set; } = "tiny";
    public string Device { get; set; } = "cpu";
    public string Dataset { get; set; } = "";
    public string Out { get; set; } = "";
    public int Warmup { get; set; } = 1;
    public int Count { get; set; }
}

/// <summary>
/// The measurement loop shared by every library: load (timed), warm-up on the first image, then every
/// image once, one at a time. Decoding is outside the timed region. Writes one JSON file per run.
/// </summary>
public static class Harness
{
    /// <param name="prepare">Not timed: downloads or locates the models, then returns the timed loader.</param>
    public static int Run(string library, string[] args, Func<HarnessOptions, JsonObject, Func<IOcrAdapter>> prepare)
    {
        HarnessOptions o = Parse(args);
        var info = new JsonObject
        {
            ["library"] = library,
            ["model"] = o.Model,
            ["device"] = o.Device,
            ["framework"] = RuntimeInformation.FrameworkDescription,
            ["os"] = RuntimeInformation.OSDescription,
            ["processorCount"] = Environment.ProcessorCount,
            ["cpu"] = CpuName(),
            ["architecture"] = RuntimeInformation.ProcessArchitecture.ToString(),
            ["startedAt"] = DateTimeOffset.Now.ToString("O"),
        };
        string[] files = Directory.GetFiles(o.Dataset, "img-*.jpg").OrderBy(f => f, StringComparer.Ordinal).ToArray();
        if (o.Count > 0) files = files.Take(o.Count).ToArray();
        if (files.Length == 0) throw new InvalidOperationException($"no img-*.jpg in {o.Dataset}");

        Func<IOcrAdapter> load = prepare(o, info);
        using Process self = Process.GetCurrentProcess();
        self.Refresh();
        double wsBefore = Mb(self.WorkingSet64);

        Stopwatch sw = Stopwatch.StartNew();
        using IOcrAdapter ocr = load();
        double loadMs = sw.Elapsed.TotalMilliseconds;
        self.Refresh();
        double wsLoaded = Mb(self.WorkingSet64), privateLoaded = Mb(self.PrivateMemorySize64);

        var rows = new JsonArray();
        byte[] first = File.ReadAllBytes(files[0]);
        var warmupMs = new JsonArray();
        for (int i = 0; i < o.Warmup; i++)
        {
            object img = ocr.Decode(first);
            sw.Restart();
            ocr.Run(img);
            warmupMs.Add(sw.Elapsed.TotalMilliseconds);
            ocr.Release(img);
        }

        var ms = new List<double>(files.Length);
        double wsMax = 0;
        foreach (string file in files)
        {
            object img = ocr.Decode(File.ReadAllBytes(file));
            sw.Restart();
            string[] texts = ocr.Run(img);
            double t = sw.Elapsed.TotalMilliseconds;
            ocr.Release(img);
            ms.Add(t);
            self.Refresh();
            wsMax = Math.Max(wsMax, Mb(self.WorkingSet64));
            var texts1 = new JsonArray();
            foreach (string s in texts) texts1.Add(s);
            rows.Add(new JsonObject { ["file"] = Path.GetFileName(file), ["ms"] = Math.Round(t, 3), ["texts"] = texts1 });
        }
        self.Refresh();

        double[] sorted = ms.OrderBy(x => x).ToArray();
        var result = new JsonObject
        {
            ["info"] = info,
            ["summary"] = new JsonObject
            {
                ["images"] = files.Length,
                ["loadMs"] = Math.Round(loadMs, 1),
                ["warmupMs"] = warmupMs,
                ["medianMs"] = Math.Round(Percentile(sorted, 0.5), 2),
                ["meanMs"] = Math.Round(ms.Average(), 2),
                ["p90Ms"] = Math.Round(Percentile(sorted, 0.9), 2),
                ["totalSeconds"] = Math.Round(ms.Sum() / 1000, 2),
                ["workingSetBeforeLoadMb"] = Math.Round(wsBefore, 1),
                ["workingSetLoadedMb"] = Math.Round(wsLoaded, 1),
                ["privateLoadedMb"] = Math.Round(privateLoaded, 1),
                ["workingSetMaxSampledMb"] = Math.Round(wsMax, 1),
                ["peakWorkingSetMb"] = Math.Round(Mb(self.PeakWorkingSet64), 1),
                ["peakPrivateMb"] = Math.Round(Mb(self.PeakPagedMemorySize64), 1),
            },
            ["rows"] = rows,
        };
        string dir = Path.GetDirectoryName(Path.GetFullPath(o.Out))!;
        Directory.CreateDirectory(dir);
        File.WriteAllText(o.Out, result.ToJsonString(new JsonSerializerOptions
        {
            WriteIndented = true,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        }));
        Console.WriteLine($"{library} {o.Model} {o.Device} [{RuntimeInformation.FrameworkDescription}]: load {loadMs:F0} ms, " +
            $"median {Percentile(sorted, 0.5):F1} ms, peak WS {Mb(self.PeakWorkingSet64):F0} MB, peak private {Mb(self.PeakPagedMemorySize64):F0} MB");
        return 0;
    }

    private static string CpuName()
    {
        try
        {
            if (File.Exists("/proc/cpuinfo"))
            {
                string[] lines = File.ReadAllLines("/proc/cpuinfo");
                string? name = lines.FirstOrDefault(l => l.StartsWith("model name"))?.Split(':')[1].Trim();
                if (name is not null) return name;
                // arm64 cpuinfo lists CPU part numbers instead of a model name
                var known = new Dictionary<string, string>
                {
                    ["0xd03"] = "Cortex-A53", ["0xd05"] = "Cortex-A55", ["0xd07"] = "Cortex-A57", ["0xd08"] = "Cortex-A72",
                    ["0xd09"] = "Cortex-A73", ["0xd0b"] = "Cortex-A76", ["0xd0c"] = "Neoverse-N1", ["0xd40"] = "Neoverse-V1",
                    ["0xd49"] = "Neoverse-N2", ["0xd4f"] = "Neoverse-V2",
                };
                var cores = lines.Where(l => l.StartsWith("CPU part")).Select(l => l.Split(':')[1].Trim())
                    .GroupBy(x => x).OrderByDescending(g => g.Key).Select(g => $"{g.Count()}x {(known.TryGetValue(g.Key, out string? core) ? core : "CPU part " + g.Key)}");
                return "arm64: " + string.Join(" + ", cores);
            }
            using var key = Microsoft.Win32.Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
            return (key?.GetValue("ProcessorNameString") as string)?.Trim() ?? "";
        }
        catch { return ""; }
    }

    private static HarnessOptions Parse(string[] args)
    {
        var o = new HarnessOptions();
        for (int i = 0; i < args.Length; i++)
        {
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value");
            switch (args[i])
            {
                case "--model": o.Model = Next(); break;
                case "--device": o.Device = Next(); break;
                case "--dataset": o.Dataset = Next(); break;
                case "--out": o.Out = Next(); break;
                case "--warmup": o.Warmup = int.Parse(Next()); break;
                case "--count": o.Count = int.Parse(Next()); break;
                default: throw new ArgumentException($"unknown argument {args[i]}");
            }
        }
        if (o.Dataset.Length == 0 || o.Out.Length == 0) throw new ArgumentException("--dataset and --out are required");
        return o;
    }

    private static double Mb(long bytes) => bytes / 1048576.0;

    private static double Percentile(double[] sorted, double p)
    {
        double pos = (sorted.Length - 1) * p;
        int lo = (int)Math.Floor(pos), hi = (int)Math.Ceiling(pos);
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
    }
}
