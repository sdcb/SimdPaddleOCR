using System.Diagnostics;
using Sdcb.SimdOnnx.Backends.Vulkan;
using ConvP = Sdcb.SimdOnnx.Engine.ConvP;
using CompileOptions = Sdcb.SimdOnnx.Engine.CompileOptions;
using ExecNode = Sdcb.SimdOnnx.Engine.ExecNode;
using Sdcb.SimdPaddleOCR.Models.DocLayoutV3;
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;
using Sdcb.SimdPaddleOCR.Models.TableClassification;
using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR.Tests;

/// <summary>
/// Vulkan diagnostics on one raw session (the detectors' options, real preprocessed input; fp16 storage unless
/// --f32 or the plan is exact, so tablecls defaults to fp16 here while the classifier runs fp32):
/// --vkprof layout|layout-v4|tablecls|unwarp [--assets dir] [--count N] [--f32]: wall time of a run against the sum of
///   its per-dispatch GPU timestamps, the top dispatches and the per-shader totals.
/// --vkdiff tablecls|layout|layout-v4 [--assets dir] [--generic]: per-node error of fp16 storage against fp32 storage
///   on the same input (each node's output is read right after it runs, before the arena reuses it; dispatches of
///   the outer graph only, loop bodies are not run). --generic: fp32 storage against fp32 storage on the tiled
///   kernels (SIMDONNX_VK_F32DOT=0), to check the fp32 builds of the dot kernels.
/// </summary>
internal static class VkProf
{
    public static int Run(string[] args, bool diff)
    {
        string name = args.Length > 0 ? args[0] : throw new ArgumentException("--vkprof|--vkdiff <model>");
        string assets = "test/assets/v3";
        int count = 10;
        bool f32 = false, generic = false;
        for (int i = 1; i < args.Length; i++)
            switch (args[i])
            {
                case "--assets": assets = args[++i]; break;
                case "--count": count = int.Parse(args[++i]); break;
                case "--f32": f32 = true; break;
                case "--generic": generic = true; break;
                default: throw new ArgumentException(args[i]);
            }
        if (diff) return Diff(name, assets, generic);
        using Probe p = Open(name, assets, f32);
        VkInferenceSession s = p.Session;
        for (int i = 0; i < 2; i++) { p.Fill(); s.Run(); }
        double[] fill = new double[count], run = new double[count], read = new double[count];
        double sink = 0;
        for (int i = 0; i < count; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            p.Fill();
            long t1 = Stopwatch.GetTimestamp();
            s.Run();
            long t2 = Stopwatch.GetTimestamp();
            for (int k = 0; k < s.OutputCount; k++)
                foreach (float v in s.GetOutput(k)) sink += v;
            long t3 = Stopwatch.GetTimestamp();
            fill[i] = Ms(t0, t1); run[i] = Ms(t1, t2); read[i] = Ms(t2, t3);
        }
        var agg = s.DebugProfile();
        var per = s.PerDispatch!;
        double gpu = per.Sum(x => x.Ms);
        Console.WriteLine($"[vkprof] {name} {(s.F16 ? "fp16" : "fp32")} storage: input fill {Median(fill):F2} ms, Run {Median(run):F2} ms (min {run.Min():F2}), " +
            $"output read {Median(read):F2} ms; {per.Length} outer dispatches, GPU sum {gpu:F2} ms (sink {sink:G3})");
        foreach (var kv in agg.OrderByDescending(k => k.Value).Take(20))
            Console.WriteLine($"  {kv.Key,-24} {kv.Value,9:F3} ms {100 * kv.Value / gpu,5:F1}%  x{per.Count(x => x.Name.StartsWith(kv.Key + "(", StringComparison.Ordinal) || x.Name == kv.Key)}");
        // convolution throughput: 2 * output elements * (Cin / group) * kh * kw per node
        var plan = s.DebugPlan;
        var flops = new Dictionary<string, (double Flops, string Shape)>();
        foreach (ExecNode n in plan.Nodes)
            if (n.P is ConvP c && n.In.Length > 1 && n.In[0] >= 0 && n.In[1] >= 0)
            {
                int[] x = plan.Values[n.In[0]].Shape, o = plan.Values[n.Out[0]].Shape;
                double f = 2.0 * plan.Values[n.Out[0]].ElementCount * (x[1] / c.Group) * c.Kernel[0] * c.Kernel[1];
                flops[n.Name] = (f, $"{string.Join("x", x)}->{string.Join("x", o)} k{c.Kernel[0]}s{c.Strides[0]}g{c.Group}");
            }
        double convMs = 0, convF = 0;
        foreach (var (n, ms) in per)
            if (Node(n) is { } k && flops.TryGetValue(k, out var e)) { convMs += ms; convF += e.Flops; }
        Console.WriteLine($"  convolutions: {convF / 1e9:F1} GFLOP in {convMs:F1} ms = {convF / convMs / 1e6:F0} GFLOP/s");
        foreach (var (n, ms) in per.OrderByDescending(x => x.Ms).Take(30))
            Console.WriteLine($"    {ms,8:F3} {n}" + (Node(n) is { } k && flops.TryGetValue(k, out var e) ? $" {e.Shape} {e.Flops / ms / 1e6:F0} GFLOP/s" : ""));
        return 0;
    }

    private static int Diff(string name, string assets, bool generic)
    {
        using Probe a = Open(name, assets, f32: generic), b = Open(name, assets, f32: true, tiled: generic);
        VkInferenceSession h = a.Session, f = b.Session;
        if (!generic && !h.F16) throw new InvalidOperationException("the device has no fp16 storage (or the plan is exact)");
        var ph = h.DebugPlan; var pf = f.DebugPlan;
        var gh = h.Graph; var gf = f.Graph;
        if (ph.Nodes.Length != pf.Nodes.Length) throw new InvalidOperationException("fp16 and fp32 plans differ");
        a.Fill(); b.Fill();
        h.DebugUploadInput(); f.DebugUploadInput();
        int lastH = 0, lastF = 0;
        Console.WriteLine($"[vkdiff] {name} {(generic ? "fp32 vs fp32 tiled" : "fp16 vs fp32")}: {ph.Nodes.Length} nodes; rel = max|d| / max|fp32|, mean = mean|d| / mean|fp32|");
        for (int i = 0; i < ph.Nodes.Length; i++)
        {
            var (sh, ch) = gh.NodeRanges[i];
            var (sf, cf) = gf.NodeRanges[i];
            // run every dispatch up to and including this node's (the input region is untouched by the plan)
            if (sh + ch > lastH) { h.DebugRunRange(lastH, sh + ch - lastH); lastH = sh + ch; }
            if (sf + cf > lastF) { f.DebugRunRange(lastF, sf + cf - lastF); lastF = sf + cf; }
            ExecNode n = ph.Nodes[i];
            if (n.Out.Length == 0 || n.Out[0] < 0) continue;
            int v = n.Out[0];
            long cnt = ph.Values[v].ElementCount;
            if (ph.Values[v].Floats is not null || cnt == 0 || cnt > 64 << 20) continue;
            float[] x = new float[cnt], y = new float[cnt];
            h.DebugDownload(v, x);
            f.DebugDownload(pf.Nodes[i].Out[0], y);
            double maxD = 0, maxY = 0, sumD = 0, sumY = 0;
            for (long k = 0; k < cnt; k++)
            {
                double d = Math.Abs(x[k] - y[k]);
                if (double.IsNaN(d)) d = double.PositiveInfinity;
                maxD = Math.Max(maxD, d); maxY = Math.Max(maxY, Math.Abs(y[k]));
                sumD += d; sumY += Math.Abs(y[k]);
            }
            Console.WriteLine($"  {i,4} {n.Op,-14} {n.Name,-40} [{string.Join("x", ph.Values[v].Shape)}] rel {maxD / Math.Max(maxY, 1e-30):E2} mean {sumD / Math.Max(sumY, 1e-30):E2} max|fp32| {maxY:G4}" +
                $" {string.Join(",", gh.Dispatches.Skip(sh).Take(ch).Select(d => d.Name[..Math.Max(0, d.Name.IndexOf('('))]))}");
        }
        return 0;
    }

    private static string? Node(string dispatch) =>
        dispatch.IndexOf('(') is int a and > 0 && dispatch.EndsWith(')') ? dispatch[(a + 1)..^1] : null;

    private static double Ms(long a, long b) => (b - a) * 1000.0 / Stopwatch.Frequency;
    private static double Median(double[] x) { double[] s = [.. x.OrderBy(v => v)]; return s[s.Length / 2]; }

    private sealed class Probe(VkInferenceSession session, Action fill, IDisposable model) : IDisposable
    {
        public VkInferenceSession Session => session;
        public void Fill() => fill();
        public void Dispose() { session.Dispose(); model.Dispose(); }
    }

    /// <summary>A session on its own graph (outside the backend's graph cache), optionally routed with
    /// SIMDONNX_VK_F32DOT=0.</summary>
    private static VkInferenceSession NewSession(Model model, int[] shape, CompileOptions opt, bool tiled)
    {
        if (!tiled) return VkBackend.Default.NewSession(model.Onnx, shape, opt);
        var be = VkBackend.Default;
        var plan = Sdcb.SimdOnnx.Engine.GraphCompiler.Compile(model.Onnx, shape, opt with { Target = Sdcb.SimdOnnx.Engine.PlanTarget.Vulkan, Nhwc = true });
        string? old = Environment.GetEnvironmentVariable("SIMDONNX_VK_F32DOT");
        Environment.SetEnvironmentVariable("SIMDONNX_VK_F32DOT", "0");
        try
        {
            var g = new VkGraphModel(be.Dev, plan, be.F16 && !plan.ExactStorage, constKey: new object());
            g.Acquire();
            try { return new VkInferenceSession(be.Dev, plan, g); }
            finally { g.Release(); }
        }
        finally { Environment.SetEnvironmentVariable("SIMDONNX_VK_F32DOT", old); }
    }

    private static Probe Open(string name, string assets, bool f32, bool tiled = false)
    {
        switch (name)
        {
            case "layout":
            case "layout-v4":
            {
                (byte[] px, int w, int h) = V3Smoke.LoadBgr(Path.Combine(assets, "layout.jpg"));
                Model model = Model.Load(name == "layout" ? DocLayoutV3Model.OpenRead() : DocLayoutV4Model.OpenRead());
                // PaddleX order: im_shape [1,2], image [1,3,800,800], scale_factor [1,2] (as PaddleOcrLayoutDetector)
                var cm = new CompiledModel(model, 4, releaseInput: true, inputShapes: [[1, 3, 800, 800], [1, 2]]);
                VkInferenceSession s = NewSession(model, [1, 2], cm.Options with { Vec4Eltwise = true, ExactStorage = f32 }, tiled);
                (float sy, float sx) = PPOCRPreprocessDocument.LayoutScale(w, h);
                return new Probe(s, () =>
                {
                    s.GetInput(0)[0] = 800; s.GetInput(0)[1] = 800;
                    s.GetInput(2)[0] = sy; s.GetInput(2)[1] = sx;
                    PPOCRPreprocessDocument.Layout(px, w, h, w * 3, ImagePixelFormat.Bgr24, s.GetInput(1), cm.InputIsNhwc, 4);
                }, model);
            }
            case "tablecls":
            {
                (byte[] px, int w, int h) = V3Smoke.LoadBgr(Path.Combine(assets, "table-wireless.png"));
                Model model = Model.Load(TableClassificationModel.OpenRead());
                var cm = new CompiledModel(model, [1, 3, 224, 224], 4);
                VkInferenceSession s = NewSession(model, [1, 3, 224, 224], cm.Options with { Vec4Eltwise = true, ExactStorage = f32 }, tiled);
                return new Probe(s, () => PPOCRPreprocess.DocumentOrientation(px, w, h, w * 3, s.Input, cm.InputIsNhwc), model);
            }
            case "unwarp":
            {
                // UVDoc at the smoke image's full size (as PaddleOcrDocumentUnwarper), a fixed pseudo-random input
                Model model = Model.Load(Sdcb.SimdPaddleOCR.Models.DocumentUnwarping.DocumentUnwarpingModel.OpenRead());
                int[] shape = [1, 3, 708, 1100];
                var cm = new CompiledModel(model, shape, 4);
                VkInferenceSession s = NewSession(model, shape, cm.Options with { Vec4Eltwise = true, ExactStorage = f32 }, tiled);
                return new Probe(s, () =>
                {
                    Span<float> x = s.Input;
                    for (int i = 0; i < x.Length; i++) x[i] = (i * 2654435761u >> 24) / 255f;
                }, model);
            }
            default: throw new ArgumentException(name);
        }
    }
}
