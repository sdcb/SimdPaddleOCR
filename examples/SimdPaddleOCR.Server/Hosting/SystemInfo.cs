using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Microsoft.Extensions.Options;
using Sdcb.SimdPaddleOCR;
using SimdPaddleOCR.Server.Contracts;
using X86 = System.Runtime.Intrinsics.X86;
using Arm = System.Runtime.Intrinsics.Arm;

namespace SimdPaddleOCR.Server.Hosting;

/// <summary>Whether startup preloading (OCR:Preload) has finished; drives <c>/health/ready</c>.</summary>
public sealed class Readiness
{
    private volatile bool _ready;
    public bool IsReady => _ready;
    public void MarkReady() => _ready = true;
}

/// <summary>Facts for <c>GET /api/v1/system</c>; the static parts are computed once.</summary>
public sealed class SystemInfo(IOptions<ServerOptions> options, InferenceGate gate, Readiness readiness)
{
    private static readonly DateTimeOffset Started = Process.GetCurrentProcess().StartTime.ToUniversalTime();
    private static readonly Lazy<string?> Cpu = new(ReadCpuName);
    private static readonly string[] Isa = DetectInstructionSets();

    public static string Version { get; } = typeof(SystemInfo).Assembly
        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "0.0.0";

    public static string LibraryVersion { get; } = typeof(PaddleOcrAll).Assembly
        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "0.0.0";

    public SystemResponse Snapshot()
    {
        ServerOptions o = options.Value;
        using Process process = Process.GetCurrentProcess();
        GCMemoryInfo gc = GC.GetGCMemoryInfo();
        return new SystemResponse(
            new ServerInfo(Version, LibraryVersion,
#if DEBUG
                "Debug",
#else
                "Release",
#endif
                Started, Math.Round((DateTimeOffset.UtcNow - Started).TotalSeconds, 0), readiness.IsReady),
            new RuntimeInfo(RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription,
                RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
                Environment.GetEnvironmentVariable("DOTNET_RUNNING_IN_CONTAINER") == "true"),
            new HardwareInfo(Cpu.Value, Environment.ProcessorCount, Isa, o.Backend.ToString()),
            new MemoryInfo(process.WorkingSet64, process.PeakWorkingSet64, GC.GetTotalMemory(false), gc.TotalAvailableMemoryBytes),
            new LimitsInfo(o.MaxUploadBytes, o.MaxImagePixels, o.MaxConcurrency, o.MaxQueue),
            gate.Statistics(),
            o.RequiresApiKey);
    }

    private static string[] DetectInstructionSets()
    {
        List<string> list = [];
        if (X86.Avx512F.IsSupported) list.Add("AVX-512");
        if (X86.Avx2.IsSupported) list.Add("AVX2");
        if (X86.Fma.IsSupported) list.Add("FMA");
        if (X86.Sse42.IsSupported && !X86.Avx2.IsSupported) list.Add("SSE4.2");
        if (Arm.AdvSimd.IsSupported) list.Add("NEON");
        if (Arm.Dp.IsSupported) list.Add("DotProd");
        if (list.Count == 0 && Vector128.IsHardwareAccelerated) list.Add("SIMD128");
        return [.. list];
    }

    private static string? ReadCpuName()
    {
        try
        {
            if (OperatingSystem.IsLinux() && File.Exists("/proc/cpuinfo"))
            {
                foreach (string line in File.ReadLines("/proc/cpuinfo"))
                {
                    // x86: "model name"; many arm64 kernels only have "Hardware" or nothing
                    if (line.StartsWith("model name", StringComparison.Ordinal) || line.StartsWith("Hardware", StringComparison.Ordinal))
                        return line[(line.IndexOf(':') + 1)..].Trim();
                }
                return null;
            }
            if (OperatingSystem.IsWindows())
            {
                return Microsoft.Win32.Registry.GetValue(@"HKEY_LOCAL_MACHINE\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                    "ProcessorNameString", null) is string name ? name.Trim() : null;
            }
            if (OperatingSystem.IsMacOS())
            {
                using Process p = Process.Start(new ProcessStartInfo("sysctl", "-n machdep.cpu.brand_string")
                    { RedirectStandardOutput = true, UseShellExecute = false })!;
                string output = p.StandardOutput.ReadToEnd().Trim();
                p.WaitForExit(2000);
                return output.Length > 0 ? output : null;
            }
        }
        catch
        {
            // best effort
        }
        return null;
    }
}
