#if NET10_0_OR_GREATER
using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdPaddleOCR.OnnxSharp;

using MetalBackend = Sdcb.SimdOnnx.Backends.Metal.MetalBackend;

/// <summary>
/// GPU <see cref="IOcrSession"/> over Sdcb.SimdOnnx's Vulkan / Metal graphs: per-shape compiled
/// graphs (shared process-wide by the backend, weights in one per-model const store) and per-session
/// device buffers. The CTC / logits variants stop the graph at the projection input (the recognizer
/// and classifier run the head on CPU). Any GPU failure falls back to <see cref="CpuOcrSession"/>
/// for the rest of the session's life (<see cref="GpuAlive"/> turns false). Not thread-safe.
/// </summary>
internal sealed class GpuOcrSession : IOcrSession, IBatchedCtcSession
{
    private enum Kind { Full, Ctc, Logits }

    /// <summary>One compiled shape + output variant on the device.</summary>
    private interface IExec : IDisposable
    {
        Span<float> Input { get; }
        int InputCount { get; }
        Span<float> GetInput(int index);
        ReadOnlySpan<float> Output { get; }
        int[] OutputShape { get; }
        int OutputCount { get; }
        ReadOnlySpan<float> GetOutput(int index);
        int[] GetOutputShape(int index);
        /// <summary>False when the session's borrowed buffers were regrown (recreate it).</summary>
        bool Current { get; }
        void Run();
        void Submit();
        void Wait();
    }

    private sealed class VkExec(VkInferenceSession s) : IExec
    {
        public Span<float> Input => s.Input;
        public int InputCount => s.InputCount;
        public Span<float> GetInput(int index) => s.GetInput(index);
        public ReadOnlySpan<float> Output => s.Output;
        public int[] OutputShape => s.OutputShape;
        public int OutputCount => s.OutputCount;
        public ReadOnlySpan<float> GetOutput(int index) => s.GetOutput(index);
        public int[] GetOutputShape(int index) => s.GetOutputShape(index);
        public bool Current => !s.IsStale;
        public void Run() => s.Run();
        public void Submit() => s.Submit();
        public void Wait() => s.Wait();
        public void Dispose() => s.Dispose();
    }

    /// <summary>A Metal batch run image by image (see <see cref="RunMetalSplit"/>): outputs concatenated.</summary>
    private sealed class SplitExec(float[] output, int length, int[] shape) : IExec
    {
        public Span<float> Input => throw new NotSupportedException();
        public int InputCount => 1;
        public Span<float> GetInput(int index) => index == 0 ? throw new NotSupportedException() : throw new ArgumentOutOfRangeException(nameof(index));
        public ReadOnlySpan<float> Output => output.AsSpan(0, length);
        public int[] OutputShape => shape;
        public int OutputCount => 1;   // split batches are only taken for single-output graphs
        public ReadOnlySpan<float> GetOutput(int index) => index == 0 ? Output : throw new ArgumentOutOfRangeException(nameof(index));
        public int[] GetOutputShape(int index) => index == 0 ? shape : throw new ArgumentOutOfRangeException(nameof(index));
        public bool Current => true;
        public void Run() { }
        public void Submit() { }
        public void Wait() { }
        public void Dispose() { }
    }

    private sealed class MtlExec(MtlInferenceSession s) : IExec
    {
        public Span<float> Input => s.Input;
        public int InputCount => s.InputCount;
        public Span<float> GetInput(int index) => s.GetInput(index);
        public ReadOnlySpan<float> Output => s.Output;
        public int[] OutputShape => s.OutputShape;
        public int OutputCount => s.OutputCount;
        public ReadOnlySpan<float> GetOutput(int index) => s.GetOutput(index);
        public int[] GetOutputShape(int index) => s.GetOutputShape(index);
        public bool Current => true;
        public void Run() => s.Run();
        public void Submit() => s.Run();
        public void Wait() { }
        public void Dispose() => s.Dispose();
    }

    // recent shape × variant sessions (REC widths cycle within an image); they share one grow-only
    // arena (Vulkan: plus staging), so each costs only its dispatch list and host I/O windows. Metal
    // sessions keep host-side input copies (several MB for det), so cap them tighter.
    private const int MaxExecs = 96;
    private const int MaxMetalExecs = 16;
    private VkBufferPool? _vkBuffers;
    private MtlArena? _mtlArena;
    private const int MaxDeviceLosses = 3;
    private int _deviceLosses;
    private CpuOcrSession? _lostCpu;   // finished the call that hit the last device loss

    private readonly CompiledModel _compiled;
    private readonly bool _metal;
    private readonly List<(string key, IExec exec)> _execs = [];
    private float[] _input = [];
    private int[] _shape = [];
    private int _volume, _highWater, _threads;
    private CpuOcrSession? _cpu;
    private bool _disposed;

    private readonly bool _allowCpuFallback;
    internal bool Failed { get; private set; }
    internal bool UsedCpu { get; set; }

    internal GpuOcrSession(CompiledModel compiled, bool metal, bool allowCpuFallback = true)
    {
        _allowCpuFallback = allowCpuFallback;
        _compiled = compiled;
        _metal = metal;
        _threads = compiled.IntraOpThreads;
        if (compiled.DefaultInputShape is { } shape) Reshape(shape);
    }

    public TensorShape InputShape => new(_shape);

    public TensorShape OutputShape
    {
        get
        {
            if (_cpu is not null) return _cpu.OutputShape;
            // A CTC / logits run already compiled this shape, and its output differs from the
            // full graph's only in the last dimension. Building a Full exec just to read the
            // shape compiled the vocab MatMul and gave each session another arena and output
            // staging buffer (medium Vulkan, 4 workers: +40 MB peak working set).
            if (Cached(Kind.Full) is { } full) return new(full.OutputShape);
            if (_compiled.ResolveHead(_shape) is { } head)
                foreach (Kind k in (ReadOnlySpan<Kind>)[Kind.Ctc, Kind.Logits])
                    if (Cached(k) is { } e)
                    {
                        int[] a = e.OutputShape;
                        return new([.. a.AsSpan()[..^1], head.Columns]);
                    }
            if (_metal && _shape.Length == 4 && _shape[0] > 1)
                try
                {
                    int[] o = MetalBackend.Default.OutputShape(_compiled.Model.Onnx, [1, .. _shape.AsSpan(1)], OptionsFor(Kind.Full, _shape));
                    return new([_shape[0], .. o.AsSpan(1)]);
                }
                catch (Exception ex) { return Fallback(ex).OutputShape; }
            try { return new(Exec(Kind.Full).OutputShape); }
            catch (Exception ex) { return Fallback(ex).OutputShape; }
        }
    }

    public Span<float> InputData => _cpu is not null ? _cpu.InputData : _input.AsSpan(0, _volume);
    public bool InputIsNhwc => _compiled.InputIsNhwc;
    public int IntraOpThreads
    {
        get => _threads;
        set
        {
            _threads = MathCompat.Clamp(value, 1, 16);
            if (_cpu is not null) _cpu.IntraOpThreads = _threads;
        }
    }
    public int HighWaterInputVolume => _highWater;
    public bool PlanForCtcProjection { get; set; }
    public bool GpuAlive => _cpu is null;
    public bool IsProfilingEnabled => EngineProfiler.Enabled;

    public void Reshape(ReadOnlySpan<int> inputShape)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GpuOcrSession));
        _lastFull = null;
        _lastLost = null;
        if (_cpu is not null)
        {
            _cpu.Reshape(inputShape);
            _shape = inputShape.ToArray();
            return;
        }
        if (inputShape.SequenceEqual(_shape) && _input.Length != 0) return;
        int[] shape = inputShape.ToArray();
        _shape = [];   // until the input buffer fits: a retry of a failed shape must not return early above
        long volume = 1;
        foreach (int d in shape) volume = checked(volume * d);
        int inputFloats = checked((int)volume);
        if (_input.Length < inputFloats) _input = new float[inputFloats];
        _volume = inputFloats;
        _highWater = Math.Max(_highWater, _volume);
        _shape = shape;
        Warm([_shape], PlanForCtcProjection && _compiled.Ctc is not null ? Kind.Ctc : Kind.Full);
    }

    // what the last RunInternal ran, for its other outputs: the GPU exec, or the CPU session that
    // finished that one call after a device loss
    private IExec? _lastFull;
    private CpuOcrSession? _lastLost;

    public ReadOnlySpan<float> RunInternal(ReadOnlySpan<float> input) => RunInternal(input, 0);

    public ReadOnlySpan<float> RunInternal(ReadOnlySpan<float> input, int inputIndex)
    {
        if (_cpu is not null) return _cpu.RunInternal(input, inputIndex);
        _lastFull = null;
        _lastLost = null;
        float[][]? extras = null;
        try
        {
            // inside the try: this may be the first compile of the shape (Metal does not prefetch)
            extras = CaptureInputs(inputIndex);
            return (_lastFull = Run(Kind.Full, input, inputIndex)).Output;
        }
        catch (Exception ex)
        {
            // the caller may have written the input into the exec's staging window (GetInput), which
            // the fallback frees: keep a host copy first
            float[] replay = input.ToArray();
            CpuOcrSession cpu = Fallback(ex);
            ReplayInputs(cpu, extras, inputIndex);
            ReadOnlySpan<float> output = cpu.RunInternal(replay, inputIndex);
            if (!ReferenceEquals(cpu, _cpu)) _lastLost = cpu;
            return output;
        }
    }

    public int InputCount
    {
        get
        {
            if (_cpu is not null) return _cpu.InputCount;
            try { return Exec(Kind.Full).InputCount; }
            catch (Exception ex) { return Fallback(ex).InputCount; }
        }
    }

    public string GetInputName(int index) => _compiled.InputNames[index];

    public Span<float> GetInput(int index)
    {
        if (_cpu is not null) return _cpu.GetInput(index);
        try { return Exec(Kind.Full).GetInput(index); }
        catch (Exception ex) { return Fallback(ex).GetInput(index); }
    }

    /// <summary>Host copies of the graph inputs other than <paramref name="inputIndex"/>, replayed when a
    /// GPU run falls back to the CPU (they were written into device staging buffers).</summary>
    private float[][]? CaptureInputs(int inputIndex)
    {
        if (_compiled.InputNames.Count == 1) return null;
        IExec e = Exec(Kind.Full);
        if (e.InputCount == 1) return null;
        // only the other inputs: the run input is replayed from the caller's span, and reading it back out of the
        // (write-combined) staging window costs a quarter second for an 800 x 800 image
        float[][] extras = new float[e.InputCount][];
        for (int k = 0; k < extras.Length; k++) extras[k] = k == inputIndex ? [] : e.GetInput(k).ToArray();
        return extras;
    }

    private static void ReplayInputs(CpuOcrSession cpu, float[][]? extras, int inputIndex)
    {
        if (extras is null) return;
        for (int k = 0; k < extras.Length; k++)
            if (k != inputIndex) extras[k].CopyTo(cpu.GetInput(k));
    }

    public int OutputCount
    {
        get
        {
            if (_cpu is not null) return _cpu.OutputCount;
            try { return Exec(Kind.Full).OutputCount; }
            catch (Exception ex) { return Fallback(ex).OutputCount; }
        }
    }

    public ReadOnlySpan<float> GetOutput(int index) =>
        _cpu is not null ? _cpu.GetOutput(index)
        : _lastLost is { } lost ? lost.GetOutput(index)
        : _lastFull is { } e ? e.GetOutput(index)
        : throw new InvalidOperationException("Run the session first.");

    public TensorShape GetOutputShape(int index)
    {
        if (_cpu is not null) return _cpu.GetOutputShape(index);
        if (_lastLost is { } lost) return lost.GetOutputShape(index);
        if (_lastFull is { } last) return new(last.GetOutputShape(index));
        try { return new(Exec(Kind.Full).GetOutputShape(index)); }
        catch (Exception ex) { return Fallback(ex).GetOutputShape(index); }
    }

    public bool TryRunUntilCtcProjection(ReadOnlySpan<float> input, out CtcProjectionOperands operands)
    {
        if (_cpu is not null) return _cpu.TryRunUntilCtcProjection(input, out operands);
        operands = default;
        if (_compiled.ResolveHead(_shape) is not { } head || _compiled.Ctc is null) return false;
        IExec e;
        try { e = Run(Kind.Ctc, input, 0); }
        catch (Exception ex) { return Fallback(ex).TryRunUntilCtcProjection(input, out operands); }
        int[] a = e.OutputShape;
        int rows = a[^2], inner = a[^1];
        if (inner != head.Inner) return false;
        int batch = checked((int)(e.Output.Length / ((long)rows * inner)));
        operands = new CtcProjectionOperands(e.Output, head.Projection, batch, rows, -1);
        return true;
    }

    public ReadOnlySpan<float> RunInternalSkipFinalSoftmax(ReadOnlySpan<float> input, out bool outputIsLogits)
    {
        if (_cpu is not null) return _cpu.RunInternalSkipFinalSoftmax(input, out outputIsLogits);
        _compiled.ResolveHead(_shape);
        outputIsLogits = _compiled.Logits is not null;
        try { return Run(outputIsLogits ? Kind.Logits : Kind.Full, input, 0).Output; }
        catch (Exception ex) { return Fallback(ex).RunInternalSkipFinalSoftmax(input, out outputIsLogits); }
    }

    // ---- IBatchedCtcSession: every line group (unit) of an image through the CTC graph ----
    private int[][] _units = [];
    private float[] _unitInput = [], _unitActs = [];
    private CtcHead? _ctcHead;

    public bool CanRunMany => _cpu is null && _compiled.Ctc is not null;

    public Span<float> ReshapeMany(IReadOnlyList<int[]> shapes)
    {
        long total = 0;
        foreach (int[] sh in shapes)
        {
            long v = 1;
            foreach (int d in sh) v *= d;
            total += v;
        }
        _units = [.. shapes.Select(x => x.ToArray())];
        if (_unitInput.Length < total) _unitInput = new float[checked((int)total)];
        if (_units.Length != 0 && _compiled.ResolveHead(_units[0]) is not null)
            Warm(_units, Kind.Ctc);
        return _unitInput.AsSpan(0, (int)total);
    }

    public bool TryResolveManyHead(out int[] rows, out CtcHead head)
    {
        rows = [];
        head = null!;
        if (_units.Length == 0 || _compiled.ResolveHead(_units[0]) is not { } h) return false;
        // the model's projection itself (no per-session weight copy)
        head = _ctcHead ??= new CtcHead { Projection = h.Projection, MatMulIndex = -1 };
        rows = new int[_units.Length];
        try
        {
            for (int u = 0; u < _units.Length; u++)
            {
                // the compiled graph knows the shape (no session, and no Reshape: that would
                // warm the full-output graph the batched path never runs)
                // Metal runs units image by image (RunManyMetal): resolve the single-image graph
                int[] o = CtcOutputShape(_metal ? [1, .. _units[u].AsSpan(1)] : _units[u]);
                if (o[^1] != h.Inner) return false;
                rows[u] = o[^2];
            }
        }
        catch (Exception ex)
        {
            Fallback(ex);
            return false;
        }
        return true;
    }

    private int[] CtcOutputShape(int[] shape) => _metal
        ? MetalBackend.Default.OutputShape(_compiled.Model.Onnx, shape, OptionsFor(Kind.Ctc, shape))
        : VkBackend.Default.OutputShape(_compiled.Model.Onnx, shape, OptionsFor(Kind.Ctc, shape));

    // every unit of an image in one re-recorded, level-interleaved submission (in waves)
    private VkBatch? _runner;
    private MtlBatch? _mtlRunner;

    public bool TryRunManyUntilCtcProjection(CtcUnitsReady onReady)
    {
        if (_cpu is not null || _ctcHead is null) return false;
        return _metal ? RunManyMetal(onReady) : RunManyVulkan(onReady);
    }

    /// <summary>Every unit of an image in a few command buffers over one arena (<see cref="MtlBatch"/>):
    /// the CPU head consumes the first wave while the device runs the rest.</summary>
    private bool RunManyMetal(CtcUnitsReady onReady)
    {
        int n = _units.Length, inner = _ctcHead!.Inner;
        if (n == 0) return true;
        int[] offsets = new int[n], actLen = new int[n], subFirst;
        long[] inOff = new long[n + 1];
        float[] acts;
        MtlBatch runner;
        try
        {
            runner = _mtlRunner ??= MetalBackend.Default.CreateBatch();
            runner.Clear();
            int cut1 = n >= 6 ? (n + 3) / 4 : n, cut2 = n >= 6 ? (n + 1) / 2 : n;
            int total = 0;
            subFirst = new int[n + 1];
            for (int u = 0; u < n; u++)
            {
                long v = 1;
                foreach (int d in _units[u]) v *= d;
                inOff[u + 1] = inOff[u] + v;
                // a unit of b lines runs as b single-image sub-units (outputs concatenate along the batch)
                int b = _units[u][0];
                int[] one = [1, .. _units[u].AsSpan(1)];
                CompileOptions opt = OptionsFor(Kind.Ctc, one);
                subFirst[u] = runner.Count;
                long o = 0;
                for (int i = 0; i < b; i++)
                {
                    int su = runner.Add(_compiled.Model.Onnx, one, opt);
                    long os = 1;
                    foreach (int d in runner.OutputShape(su)) os *= d;
                    o += os;
                }
                if (o % inner != 0) return false;
                actLen[u] = (int)o;
                offsets[u] = total;
                total = checked(total + (int)o);
                if (u + 1 == cut1 || u + 1 == cut2) runner.EndWave();
            }
            subFirst[n] = runner.Count;
            for (int u = 0; u < n; u++)
            {
                int b = subFirst[u + 1] - subFirst[u];
                int per = (int)((inOff[u + 1] - inOff[u]) / b);
                for (int i = 0; i < b; i++)
                    _unitInput.AsSpan((int)inOff[u] + i * per, per).CopyTo(runner.Input(subFirst[u] + i));
            }
            if (_unitActs.Length < total) _unitActs = new float[total];
            acts = _unitActs;
            runner.Submit();
        }
        catch (Exception ex)
        {
            Fallback(ex);
            return false;
        }

        int done = 0;
        bool stop = false;
        object gate = new();
        Task<bool> consumer = Task.Run(() =>
        {
            int next = 0;
            while (next < n)
            {
                int ready;
                lock (gate)
                {
                    while ((ready = done) == next && !stop) Monitor.Wait(gate);
                }
                if (ready == next) return false;
                if (!onReady(acts, offsets, next, ready - next)) return false;
                next = ready;
            }
            return true;
        });
        Exception? deviceError = null;
        try
        {
            int u = 0;
            for (int w = 0; w < runner.Waves && !consumer.IsCompleted; w++)
            {
                runner.Wait(w);
                for (; u < n && runner.WaveOf(subFirst[u]) == w; u++)
                {
                    int at = offsets[u];
                    for (int su = subFirst[u]; su < subFirst[u + 1]; su++)
                    {
                        ReadOnlySpan<float> o = runner.Output(su);
                        o.CopyTo(acts.AsSpan(at));
                        at += o.Length;
                    }
                }
                lock (gate)
                {
                    done = u;
                    Monitor.Pulse(gate);
                }
            }
        }
        catch (Exception ex)
        {
            deviceError = ex;
        }
        finally
        {
            lock (gate)
            {
                stop = true;
                Monitor.Pulse(gate);
            }
        }
        bool ok = consumer.GetAwaiter().GetResult();
        if (deviceError is not null) { Fallback(deviceError); return false; }
        try { runner.WaitAll(); }
        catch (Exception ex) { Fallback(ex); return false; }
        return ok;
    }

    private bool RunManyVulkan(CtcUnitsReady onReady)
    {
        int n = _units.Length, inner = _ctcHead!.Inner;
        if (n == 0) return true;
        int[] offsets = new int[n], actLen = new int[n];
        long[] inOff = new long[n + 1];
        float[] acts;
        VkBatch runner;
        try
        {
            VkBackend be = VkBackend.Default;
            // a batch made before a device loss is dead: the backend then hands out a new device
            if (_runner is null || !ReferenceEquals(_runner.Backend, be))
            {
                _runner?.Dispose();
                _runner = be.CreateBatch();
            }
            runner = _runner;
            runner.Clear();
            // growing waves: the CPU head starts on the first units while the device runs the rest
            int cut1 = n >= 6 ? (n + 3) / 4 : n, cut2 = n >= 6 ? (n + 1) / 2 : n;
            int total = 0;
            for (int u = 0; u < n; u++)
            {
                long v = 1;
                foreach (int d in _units[u]) v *= d;
                inOff[u + 1] = inOff[u] + v;
                runner.Add(_compiled.Model.Onnx, _units[u], OptionsFor(Kind.Ctc, _units[u]));
                long o = 1;
                foreach (int d in runner.OutputShape(u)) o *= d;
                if (o % inner != 0) return false;
                actLen[u] = (int)o;
                offsets[u] = total;
                total = checked(total + (int)o);
                if (u + 1 == cut1 || u + 1 == cut2) runner.EndWave();
            }
            for (int u = 0; u < n; u++)
                _unitInput.AsSpan((int)inOff[u], (int)(inOff[u + 1] - inOff[u])).CopyTo(runner.Input(u));
            // reused across calls: the caller consumes the activations before this session runs again
            if (_unitActs.Length < total) _unitActs = new float[total];
            acts = _unitActs;
            runner.Submit();
        }
        catch (Exception ex)
        {
            Fallback(ex);
            return false;
        }

        int done = 0;
        bool stop = false;
        object gate = new();
        Task<bool> consumer = Task.Run(() =>
        {
            int next = 0;
            while (next < n)
            {
                int ready;
                lock (gate)
                {
                    while ((ready = done) == next && !stop) Monitor.Wait(gate);
                }
                if (ready == next) return false;
                if (!onReady(acts, offsets, next, ready - next)) return false;
                next = ready;
            }
            return true;
        });
        Exception? deviceError = null;
        try
        {
            int u = 0;
            for (int w = 0; w < runner.Waves && !consumer.IsCompleted; w++)
            {
                runner.Wait(w);
                for (; u < n && runner.WaveOf(u) == w; u++)
                    runner.Output(u).Slice(0, actLen[u]).CopyTo(acts.AsSpan(offsets[u]));
                lock (gate)
                {
                    done = u;
                    Monitor.Pulse(gate);
                }
            }
        }
        catch (Exception ex)
        {
            deviceError = ex;
        }
        finally
        {
            lock (gate)
            {
                stop = true;
                Monitor.Pulse(gate);
            }
        }
        bool ok = consumer.GetAwaiter().GetResult();
        if (deviceError is not null) { Fallback(deviceError); return false; }
        if (!ok)
            try { runner.WaitAll(); }
            catch (Exception ex) { Fallback(ex); return false; }
        return ok;
    }

    public void NoteProfile(string operation, long started) =>
        EngineProfiler.Record(operation, System.Diagnostics.Stopwatch.GetTimestamp() - started);

    private IExec Run(Kind kind, ReadOnlySpan<float> input, int inputIndex)
    {
        if (inputIndex == 0 && input.Length != _volume) throw new ArgumentException("Input buffer size mismatch.", nameof(input));
        if (inputIndex == 0 && _metal && _shape.Length == 4 && _shape[0] > 1 && _compiled.Model.Onnx.Graph.Outputs.Count == 1) return RunMetalSplit(kind, input);
        IExec e = Exec(kind);
        Span<float> target = e.GetInput(inputIndex);
        if (input.Length != target.Length) throw new ArgumentException("Input buffer size mismatch.", nameof(input));
        // callers that wrote into GetInput pass that window back: copying it onto itself would read the
        // whole write-combined staging buffer back
        if (!System.Runtime.CompilerServices.Unsafe.AreSame(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(input),
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(target)))
            input.CopyTo(target);
        long t0 = EngineProfiler.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        e.Run();
        if (EngineProfiler.Enabled) EngineProfiler.Record(_metal ? "MetalRun" : "VulkanRun", System.Diagnostics.Stopwatch.GetTimestamp() - t0);
        return e;
    }

    private float[] _splitOut = [];

    /// <summary>
    /// Metal runs a batch as single-image units of one interleaved submission: its batched graphs would
    /// dispatch every spatial kernel once per image anyway, and the interleaved units overlap on the device.
    /// The models are per-sample, so the outputs concatenate along the batch.
    /// </summary>
    private IExec RunMetalSplit(Kind kind, ReadOnlySpan<float> input)
    {
        int n = _shape[0];
        int[] one = [1, .. _shape.AsSpan(1)];
        int per = _volume / n;
        MtlBatch runner = _mtlRunner ??= MetalBackend.Default.CreateBatch();
        runner.Clear();
        CompileOptions opt = OptionsFor(kind, one);
        for (int i = 0; i < n; i++) runner.Add(_compiled.Model.Onnx, one, opt);
        for (int i = 0; i < n; i++) input.Slice(i * per, per).CopyTo(runner.Input(i));
        long t0 = EngineProfiler.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        runner.Submit();
        runner.Wait(0);
        if (EngineProfiler.Enabled) EngineProfiler.Record("MetalRun", System.Diagnostics.Stopwatch.GetTimestamp() - t0);
        int outPer = runner.Output(0).Length;
        if (_splitOut.Length < n * outPer) _splitOut = new float[n * outPer];
        for (int i = 0; i < n; i++) runner.Output(i).CopyTo(_splitOut.AsSpan(i * outPer));
        int[] o1 = runner.OutputShape(0);
        return new SplitExec(_splitOut, n * outPer, [n, .. o1.AsSpan(1)]);
    }

    /// <summary>The live exec of <paramref name="kind"/> at the current shape, without compiling one.</summary>
    private IExec? Cached(Kind kind)
    {
        string key = $"{kind}:{string.Join("x", _shape)}";
        foreach (var (k, e) in _execs)
            if (k == key && e.Current) return e;
        return null;
    }

    /// <summary>Tests: called before every exec lookup; a returned exception is thrown as a GPU failure.</summary>
    internal Func<Exception?>? FaultInjection { get; set; }

    private IExec Exec(Kind kind)
    {
        if (FaultInjection?.Invoke() is { } fault) throw fault;
        if (_vkBuffers is { Backend.IsSuperseded: true })
        {
            // Another stage has already recreated the device. Its predecessor's recordings cannot run.
            ReleaseExecs();
        }
        string key = $"{kind}:{string.Join("x", _shape)}";
        for (int i = 0; i < _execs.Count; i++)
            if (_execs[i].key == key)
            {
                var hit = _execs[i];
                _execs.RemoveAt(i);
                if (!hit.exec.Current)
                {
                    hit.exec.Dispose();
                    break;
                }
                _execs.Add(hit);
                return hit.exec;
            }
        CompileOptions opt = OptionsFor(kind, _shape);
        IExec exec = _metal
            ? new MtlExec(MetalBackend.Default.NewSession(_compiled.Model.Onnx, _shape, opt,
                _mtlArena ??= MetalBackend.Default.CreateArena()))
            : new VkExec(VkBackend.Default.NewSession(_compiled.Model.Onnx, _shape, opt,
                _vkBuffers ??= VkBackend.Default.CreateBufferPool()));
        _execs.Add((key, exec));
        int maxExecs = _metal ? MaxMetalExecs : MaxExecs;
        while (_execs.Count > maxExecs)
        {
            _execs[0].exec.Dispose();
            _execs.RemoveAt(0);
        }
        return exec;
    }

    private string? LogitsName() => _compiled.Logits?.Options.OutputName;

    private CompileOptions OptionsFor(Kind kind, int[] shape) => _compiled.Options with
    {
        // vec4 maxpool / depthwise on every device, as the pre-engine OCR backend ran them
        Vec4Eltwise = true,
        ExactStorage = _compiled.ExactStorage,
        OutputName = kind switch
        {
            Kind.Ctc => _compiled.ResolveHead(shape)?.ActivationName,
            Kind.Logits => LogitsName(),
            _ => null,
        },
    };

    /// <summary>Compiles the device graphs of shapes without a cached exec on the thread pool (Vulkan).</summary>
    private void Warm(int[][] shapes, Kind kind)
    {
        if (_metal || _cpu is not null) return;
        var cold = new List<int[]>();
        foreach (int[] sh in shapes)
        {
            string key = $"{kind}:{string.Join("x", sh)}";
            if (!_execs.Exists(e => e.key == key) && !cold.Exists(c => c.AsSpan().SequenceEqual(sh))) cold.Add(sh);
        }
        if (cold.Count == 0) return;
        var model = _compiled.Model.Onnx;
        CompileOptions[] opts = [.. cold.Select(sh => OptionsFor(kind, sh))];
        // background builds at below-normal priority (they fill the device waits instead of competing
        // with pre/post-processing); a later GraphFor of the same shape joins the build in flight
        VkBackend be = VkBackend.Default;
        for (int i = 0; i < cold.Count; i++) be.Prefetch(model, cold[i], opts[i]);
    }

    /// <summary>
    /// CPU fallback; the caller's input (already in InputData) carries over. Permanent, except after a
    /// Vulkan device loss: the backend re-creates its device, so only this call runs on the CPU
    /// (up to <see cref="MaxDeviceLosses"/> times per session).
    /// </summary>
    private CpuOcrSession Fallback(Exception ex)
    {
        if (!_allowCpuFallback)
        {
            Failed = true;
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex).Throw();
        }
        UsedCpu = true;
        if (_cpu is null)
        {
            Console.Error.WriteLine($"SimdPaddleOCR: {(_metal ? "Metal" : "Vulkan")} failed ({ex.GetType().Name}: {ex.Message}), falling back to CPU");
            // SIMD_OCR_FALLBACK_TRACE=1: where the GPU path failed (CI diagnostics)
            if (Environment.GetEnvironmentVariable("SIMD_OCR_FALLBACK_TRACE") == "1")
                Console.Error.WriteLine(ex.ToString());
            var cpu = new CpuOcrSession(_compiled) { PlanForCtcProjection = PlanForCtcProjection, IntraOpThreads = _threads };
            if (_shape.Length != 0)
            {
                try { cpu.Reshape(_shape); }
                catch { cpu.Dispose(); throw; }   // it owns native memory and nobody else has it yet
                _input.AsSpan(0, _volume).CopyTo(cpu.InputData);
            }
            ReleaseExecs();
            try { _runner?.Dispose(); } catch { /* lost device */ }
            _runner = null;
            try { _mtlRunner?.Dispose(); } catch { /* lost device */ }
            _mtlRunner = null;
            try { _mtlArena?.Dispose(); } catch { /* lost device */ }
            _mtlArena = null;
            if (ex is VkDeviceLostException && ++_deviceLosses <= MaxDeviceLosses)
            {
                _lostCpu?.Dispose();
                _lostCpu = cpu;
                return cpu;
            }
            _cpu = cpu;
        }
        return _cpu;
    }

    private void ReleaseExecs()
    {
        foreach (var (_, e) in _execs)
            try { e.Dispose(); } catch { /* device may be lost */ }
        _execs.Clear();
        _lastFull = null;
        try { _vkBuffers?.Dispose(); } catch { /* device may be lost */ }
        _vkBuffers = null;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ReleaseExecs();
        try { _runner?.Dispose(); } catch { /* device may be lost */ }
        try { _mtlRunner?.Dispose(); } catch { /* device may be lost */ }
        try { _mtlArena?.Dispose(); } catch { /* device may be lost */ }
        _cpu?.Dispose();
        _lostCpu?.Dispose();
    }
}
#endif
