namespace Sdcb.SimdPaddleOCR.AndroidBench;

/// <summary>Mode dispatch. Relative paths resolve against the app's external files dir.</summary>
static class Bench
{
    internal static string OutDir = "";

    internal static int Run(string[] args, string root, string outDir)
    {
        Paths.Root = root;
        OutDir = outDir;
        if (args.Length == 0) return Usage();
        return args[0] switch
        {
            "--init" => 0,
            "--e2e" => E2e.Run(args),
            "--v3" => Tests.V3Smoke.Run(args[1..]),
            "--benchmark-v3" => Tests.V3Smoke.Benchmark(args[1..]),
            "--vkprof" => Tests.VkProf.Run(args[1..], diff: false),
            "--vkdiff" => Tests.VkProf.Run(args[1..], diff: true),
            _ => Usage(),
        };
    }

    static int Usage()
    {
        Console.WriteLine("""
            --e2e --model tiny|small|medium --backend cpu|vulkan|auto [--workers 4] [--count N] [--warmup N] [--out name.json]
            --v3 <model>|all --engine cpu|vulkan --assets assets [--out out/name.json]
            --benchmark-v3 <model> --engine cpu|vulkan --assets assets [--count N] [--warmup N] [--out out/name.json]
            --vkprof layout|layout-v4|tablecls [--assets assets] [--count N] [--f32]
            --vkdiff tablecls|layout|layout-v4 [--assets assets] [--generic]
            """);
        return 2;
    }
}
