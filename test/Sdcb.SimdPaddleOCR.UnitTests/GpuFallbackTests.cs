#if !USE_NS20_LIBRARY
using System.IO.Compression;
using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR.UnitTests;

/// <summary>
/// GPU session fallback with an injected failure (no device needed: the failure fires before any backend
/// call). A failing first compile must fall back to the CPU, and the other outputs of that run must come
/// from the session that actually ran it.
/// </summary>
public class GpuFallbackTests
{
    private static CompiledModel Compile()
    {
        using Stream gz = typeof(GpuFallbackTests).Assembly.GetManifestResourceStream("Fixtures.MultiOutput.onnx.gz")
            ?? throw new FileNotFoundException("Fixtures.MultiOutput.onnx.gz");
        using var onnx = new GZipStream(gz, CompressionMode.Decompress);
        return new CompiledModel(Model.Load(onnx), intraOpThreads: 1);
    }

    private static float[] Fill(IOcrSession s)
    {
        float[] x = Enumerable.Range(0, 120).Select(i => (i % 17 - 8) / 4f).ToArray();
        Span<float> dst = s.InputData;
        for (int n = 0; n < 2; n++)
            for (int c = 0; c < 3; c++)
                for (int hw = 0; hw < 20; hw++)
                    dst[s.InputIsNhwc ? (n * 20 + hw) * 3 + c : (n * 3 + c) * 20 + hw] = x[(n * 3 + c) * 20 + hw];
        return x;
    }

    private static void AssertOutputs(IOcrSession s, ReadOnlySpan<float> y0, float[] x)
    {
        Assert.Equal(x.Select(v => Math.Max(v, 0f)).ToArray(), y0.ToArray());
        float[] y1 = s.GetOutput(1).ToArray();
        for (int i = 0; i < x.Length; i++)
            Assert.True(Math.Abs(y1[i] - 1f / (1f + MathF.Exp(-x[i]))) < 2e-3f, $"sigmoid[{i}] {y1[i]}");
        Assert.Equal([2f, 3f, 4f, 5f], s.GetOutput(2).ToArray());
        Assert.Equal([2, 3, 4, 5], s.GetOutputShape(1).Dimensions);
    }

    [Fact]
    public void StrictModePropagatesFailureAndDiscardsSession()
    {
        using CompiledModel compiled = Compile();
        var failure = new InvalidOperationException("injected");
        using var s = new GpuOcrSession(compiled, metal: true, allowCpuFallback: false) { FaultInjection = () => failure };
        s.Reshape([2, 3, 4, 5]);
        Assert.Same(failure, Assert.Throws<InvalidOperationException>(() => { s.RunInternal(s.InputData); }));
        Assert.True(s.Failed);
        Assert.False(s.UsedCpu);
    }

    [Fact]
    public void UnavailableGpuRespectsStagePolicy()
    {
        if (OperatingSystem.IsMacOS()) Assert.Skip("Metal may be available");
        var strict = OcrBackend.Metal with { AllowCpuFallback = false };
        using var ocr = PaddleOcrAll.Load(Models.ChineseV6Tiny.ChineseV6TinyModels.Default, new PaddleOcrOptions
        {
            Detector = new() { Backend = OcrBackend.Metal },
            Classifier = new() { Backend = OcrBackend.Metal },
            Recognizer = new() { Backend = OcrBackend.Cpu },
            UseDirectionClassification = true,
        });
        Assert.IsType<CpuBackend>(ocr.Detector.EffectiveBackend);
        Assert.IsType<CpuBackend>(ocr.Classifier!.EffectiveBackend);
        Assert.IsType<CpuBackend>(ocr.Recognizer.EffectiveBackend);
        Assert.Throws<PlatformNotSupportedException>(() => PaddleOcrAll.Load(
            Models.ChineseV6Tiny.ChineseV6TinyModels.Default,
            new PaddleOcrOptions { Detector = new() { Backend = strict } }));
        using CompiledModel compiled = Compile();
        Assert.Throws<PlatformNotSupportedException>(() => new OcrSessionPool(compiled, strict, maxPooled: 1));
    }

    [Fact]
    public void CompileFailure_FallsBackToCpu()
    {
        using CompiledModel compiled = Compile();
        // Metal: Reshape does not prefetch, so the first compile happens inside RunInternal
        using var s = new GpuOcrSession(compiled, metal: true) { FaultInjection = () => new InvalidOperationException("injected") };
        s.Reshape([2, 3, 4, 5]);
        float[] x = Fill(s);
        ReadOnlySpan<float> y0 = s.RunInternal(s.InputData);
        Assert.False(s.GpuAlive);
        AssertOutputs(s, y0, x);
    }

    [Fact]
    public void DeviceLoss_OtherOutputsComeFromTheCpuRun()
    {
        using CompiledModel compiled = Compile();
        using var s = new GpuOcrSession(compiled, metal: true) { FaultInjection = () => new VkDeviceLostException("injected") };
        s.Reshape([2, 3, 4, 5]);
        float[] x = Fill(s);
        ReadOnlySpan<float> y0 = s.RunInternal(s.InputData);
        // a device loss runs only this call on the CPU; the session keeps trying the GPU afterwards
        Assert.True(s.GpuAlive);
        AssertOutputs(s, y0, x);
    }

    [Fact]
    public void Pool_ReturnRacingDispose_DisposesEverySession()
    {
        using CompiledModel compiled = Compile();
        for (int round = 0; round < 200; round++)
        {
            var pool = new OcrSessionPool(compiled, OcrBackend.Cpu, maxPooled: 64);
            IOcrSession[] sessions = [.. Enumerable.Range(0, 8).Select(_ => pool.Rent())];
            var counted = sessions.Select(x => new CountingSession(x)).ToArray();
            Parallel.Invoke(
                () => Parallel.ForEach(counted, c => pool.Return(c)),
                pool.Dispose);
            Assert.All(counted, c => Assert.Equal(1, c.Disposed));
        }
    }

    [Fact]
    public void Pool_HonorsMaxPooled()
    {
        using CompiledModel compiled = Compile();
        using var pool = new OcrSessionPool(compiled, OcrBackend.Cpu, maxPooled: 1);
        var a = new CountingSession(pool.Rent());
        var b = new CountingSession(pool.Rent());
        pool.Return(a);
        pool.Return(b);
        Assert.Equal(0, a.Disposed);
        Assert.Equal(1, b.Disposed);
        Assert.Same(a, pool.Rent());
    }

    private sealed class CountingSession(IOcrSession inner) : IOcrSession
    {
        private int _disposed;
        public int Disposed => Volatile.Read(ref _disposed);
        public void Dispose()
        {
            Interlocked.Increment(ref _disposed);
            inner.Dispose();
        }

        public TensorShape InputShape => inner.InputShape;
        public TensorShape OutputShape => inner.OutputShape;
        public Span<float> InputData => inner.InputData;
        public bool InputIsNhwc => inner.InputIsNhwc;
        public int IntraOpThreads { get => inner.IntraOpThreads; set => inner.IntraOpThreads = value; }
        public int HighWaterInputVolume => inner.HighWaterInputVolume;
        public bool PlanForCtcProjection { get => inner.PlanForCtcProjection; set => inner.PlanForCtcProjection = value; }
        public bool GpuAlive => inner.GpuAlive;
        public bool IsProfilingEnabled => inner.IsProfilingEnabled;
        public void Reshape(ReadOnlySpan<int> inputShape) => inner.Reshape(inputShape);
        public ReadOnlySpan<float> RunInternal(ReadOnlySpan<float> input) => inner.RunInternal(input);
        public int InputCount => inner.InputCount;
        public Span<float> GetInput(int index) => inner.GetInput(index);
        public string GetInputName(int index) => inner.GetInputName(index);
        public ReadOnlySpan<float> RunInternal(ReadOnlySpan<float> input, int inputIndex) => inner.RunInternal(input, inputIndex);
        public int OutputCount => inner.OutputCount;
        public ReadOnlySpan<float> GetOutput(int index) => inner.GetOutput(index);
        public TensorShape GetOutputShape(int index) => inner.GetOutputShape(index);
        public bool TryRunUntilCtcProjection(ReadOnlySpan<float> input, out CtcProjectionOperands operands) =>
            inner.TryRunUntilCtcProjection(input, out operands);
        public ReadOnlySpan<float> RunInternalSkipFinalSoftmax(ReadOnlySpan<float> input, out bool outputIsLogits) =>
            inner.RunInternalSkipFinalSoftmax(input, out outputIsLogits);
        public void NoteProfile(string operation, long started) => inner.NoteProfile(operation, started);
    }
}
#endif
