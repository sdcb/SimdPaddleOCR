using Sdcb.SimdOnnx.Decoding;
using System.Text;
using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Sdcb.SimdPaddleOCR.OnnxSharp;
using Sdcb.SimdPaddleOCR.Kernels;

namespace Sdcb.SimdPaddleOCR;

/// <summary>Pure managed PP-OCR CTC recognizer accepting BGR crop memory.</summary>
public sealed class PaddleOcrRecognizer : IDisposable
{
    private readonly Model _model;
    private readonly string[] _labels;
    private readonly int _maxLabelChars;
    private readonly bool _visualToLogical;
    private readonly PaddleOcrRecognizerOptions _options;
    private readonly OcrSessionFactory.StageBackend _backend;

    /// <summary>Backend of the last returned session, or the selected backend before first use.</summary>
    public OcrBackend EffectiveBackend => _backend.Effective;
    private readonly CompiledModel _compiled;
    private readonly bool _ownsModel;
    private readonly List<IOcrSession> _sessions = [];
    private readonly CtcFilterState? _defaultFilter;
    private readonly ConditionalWeakTable<PaddleOcrCharacterFilter, FilterBox> _filters = new();
    private readonly object _poolLock = new();
    // Cleared the first time a GPU session reports it has fallen back to CPU
    // (emission/compile failure for this model). PaddleOcrAll reads it to stop
    // picking GPU-shaped (fewer, wider) line batches.
    private volatile bool _gpuRecAlive = true;
    internal bool GpuRecAlive => _gpuRecAlive;
    private int _pooledCount;
    /// <summary>Tests: idle sessions in the pool.</summary>
    internal int PooledSessions => Volatile.Read(ref _pooledCount);
    private bool _disposed;

    public PaddleOcrRecognizer(Model model, ReadOnlySpan<byte> dictionaryUtf8, PaddleOcrRecognizerOptions? options = null)
        : this(model, dictionaryUtf8, options, ownsModel: false)
    {
    }

    public PaddleOcrRecognizer(Model model, Stream dictionaryUtf8, PaddleOcrRecognizerOptions? options = null)
        : this(model, ReadDictionary(dictionaryUtf8), options, ownsModel: false)
    {
    }

    /// <summary>Loads a recognizer model and dictionary from streams.</summary>
    public PaddleOcrRecognizer(Stream model, Stream dictionaryUtf8, PaddleOcrRecognizerOptions? options = null)
        : this(LoadOwned(model, dictionaryUtf8), options)
    {
    }

    /// <summary>Loads a recognizer model from a stream while accepting an in-memory dictionary.</summary>
    public PaddleOcrRecognizer(Stream model, ReadOnlySpan<byte> dictionaryUtf8,
        PaddleOcrRecognizerOptions? options = null)
        : this(Model.Load(model ?? throw new ArgumentNullException(nameof(model))),
            dictionaryUtf8, options, ownsModel: true)
    {
    }

    private PaddleOcrRecognizer((Model Model, byte[] Dictionary) loaded,
        PaddleOcrRecognizerOptions? options)
        : this(loaded.Model, loaded.Dictionary, options, ownsModel: true)
    {
    }

    private PaddleOcrRecognizer(Model model, ReadOnlySpan<byte> dictionaryUtf8,
        PaddleOcrRecognizerOptions? options, bool ownsModel)
        : this(model, dictionaryUtf8, options, ownsModel, intraOpThreads: options?.IntraOpThreads ?? 0)
    {
    }

    internal PaddleOcrRecognizer(Model model, ReadOnlySpan<byte> dictionaryUtf8,
        PaddleOcrRecognizerOptions? options, bool ownsModel, int intraOpThreads)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _ownsModel = ownsModel;
        try
        {
            _options = options ?? new PaddleOcrRecognizerOptions();
            _backend = new(_options.Backend);
            if (_options.MaxPooledSessions < 0) throw new ArgumentOutOfRangeException(nameof(options));
            if (_options.IntraOpThreads is < 0 or > Parallelism.MaxIntraOpThreads)
                throw new ArgumentOutOfRangeException(nameof(options), "IntraOpThreads must be 0 (auto) or 1 to 16.");
            // PaddleOcrAll passes the leftover cores after LineWorkerCount; a standalone
            // Recognizer passes its option, where 0 assumes one in-flight session.
            // CLS stays intra-op 1; the graph is too small to shard.
            int intraOp = intraOpThreads > 0
                ? MathCompat.Clamp(intraOpThreads, 1, 16)
                : Parallelism.ResolveRecognizerIntraOp(1);
            _compiled = new CompiledModel(_model, intraOpThreads: intraOp);
            if (_options.TargetWidth <= 0 || _options.TargetWidth > int.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(options));
            string text;
            try { text = EncodingCompat.GetString(new UTF8Encoding(false, true), dictionaryUtf8); }
            catch (DecoderFallbackException ex) { throw new InvalidDataException("Dictionary is not valid UTF-8.", ex); }
            if (text.Length > 0 && text[0] == '\uFEFF') text = text.Substring(1);
            string[] raw = text.Split('\n');
            // C's dictionary reader does not treat the final line terminator as
            // an additional empty label. Keep the managed class numbering aligned
            // when the dictionary file ends with LF (or CRLF).
            if (raw.Length > 0 && raw[^1].Length == 0)
                raw = raw.Take(raw.Length - 1).ToArray();
            _labels = [.. raw.Select(x => x.EndsWith("\r", StringComparison.Ordinal) ? x.Substring(0, x.Length - 1) : x)];
            if (_labels.Length == 0 || !_labels.Any(x => x.Length != 0))
                throw new InvalidDataException("Dictionary is empty.");
            _maxLabelChars = _labels.Max(static x => x.Length);
            _visualToLogical = _options.Bidi switch
            {
                PaddleOcrBidiMode.None => false,
                PaddleOcrBidiMode.VisualToLogical => true,
                PaddleOcrBidiMode.Auto => _labels.Any(PaddleOcrBidi.HasRightToLeft),
                _ => throw new ArgumentOutOfRangeException(nameof(options)),
            };
            if (_options.CharacterFilter is { } filter) _defaultFilter = CtcFilterState.Build(_labels, filter);
        }
        catch
        {
            _compiled?.Dispose();
            if (ownsModel) _model.Dispose();
            throw;
        }
    }

    private static byte[] ReadDictionary(Stream source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        using MemoryStream buffer = new();
        source.CopyTo(buffer);
        if (buffer.Length == 0) throw new InvalidDataException("Dictionary stream is empty.");
        return buffer.ToArray();
    }

    private static (Model Model, byte[] Dictionary) LoadOwned(Stream model, Stream dictionary)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        Model loaded = Model.Load(model);
        try
        {
            return (loaded, ReadDictionary(dictionary));
        }
        catch
        {
            loaded.Dispose();
            throw;
        }
    }

    public int ClassCount => checked(_labels.Length + 2);
    /// <summary>True when recognized text is reordered from visual to logical order (see <see cref="PaddleOcrRecognizerOptions.Bidi"/>).</summary>
    public bool ReordersRightToLeft => _visualToLogical;
    public int TargetWidth => _options.TargetWidth;

    /// <summary>
    /// Recognizes one text-line crop. <paramref name="options"/> can keep the CTC alignment
    /// (<see cref="PaddleOcrRunOptions.ReturnCtcAlignment"/>) or override the character filter for this call.
    /// </summary>
    public PaddleOcrRecognitionResult Recognize(ReadOnlySpan<byte> source, int sourceWidth, int sourceHeight,
        int sourceStride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24, PaddleOcrRunOptions? options = null)
        => Recognize(source, sourceWidth, sourceHeight, sourceStride, format, _compiled.IntraOpThreads,
            ResolveRequest(options));

    /// <summary>
    /// 2.x overload: same as <see cref="Recognize(ReadOnlySpan{byte}, int, int, int, ImagePixelFormat, PaddleOcrRunOptions)"/>
    /// with <see cref="PaddleOcrRunOptions.ReturnCtcAlignment"/> = <paramref name="returnCtcAlignment"/>.
    /// </summary>
    [Obsolete("Use Recognize(source, width, height, stride, format, new PaddleOcrRunOptions { ReturnCtcAlignment = true }). This overload may be removed in a future major version.")]
    public PaddleOcrRecognitionResult Recognize(ReadOnlySpan<byte> source, int sourceWidth, int sourceHeight,
        bool returnCtcAlignment, int sourceStride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
        => Recognize(source, sourceWidth, sourceHeight, sourceStride, format,
            returnCtcAlignment ? PaddleOcrRunOptions.CtcAlignment : null);

    /// <summary>Alignment flag and character filter of a call (the per-call filter, else the options default).</summary>
    internal CtcDecodeRequest ResolveRequest(PaddleOcrRunOptions? options) =>
        new(options?.ReturnCtcAlignment ?? false, ResolveFilter(options?.CharacterFilter));

    internal CtcFilterState? ResolveFilter(PaddleOcrCharacterFilter? filter)
    {
        if (filter is null || ReferenceEquals(filter, _options.CharacterFilter)) return _defaultFilter;
        if (filter.IsNone) return null;
        return _filters.GetValue(filter, f => new FilterBox(CtcFilterState.Build(_labels, f))).State;
    }

    private sealed class FilterBox
    {
        public FilterBox(CtcFilterState? state) => State = state;
        public CtcFilterState? State { get; }
    }

    /// <summary>
    /// Per-call intra-op override for the line stage: callers that own idle
    /// sibling workers (images whose line count is below the worker count)
    /// pass a larger budget so the session shards its convolutions across
    /// cores that would otherwise sit parked. Threading does not change any
    /// arithmetic, so results are identical at any budget.
    /// </summary>
    internal PaddleOcrRecognitionResult Recognize(ReadOnlySpan<byte> source, int sourceWidth, int sourceHeight,
        int sourceStride, ImagePixelFormat format, int intraOpThreads, CtcDecodeRequest request)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrRecognizer));
        sourceStride = ImagePixels.ResolveStride(sourceWidth, sourceStride, format);
        if ((long)sourceWidth * sourceHeight > _options.MaxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        bool profile = PipelineProfiler.Enabled;
        long t = profile ? PipelineProfiler.Now() : 0;
        int targetWidth = SelectTargetWidth(sourceWidth, sourceHeight);
        if (profile) PipelineProfiler.Add(PipelineProfiler.RecCacheGet, t);
        t = profile ? PipelineProfiler.Now() : 0;
        IOcrSession session = RentSession(1, targetWidth);
        try
        {
            // Rented sessions may carry a boosted budget from a previous pooled
            // call; always rebind so the compiled default is the fallback.
            session.IntraOpThreads = intraOpThreads;
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecRent, t);
            t = profile ? PipelineProfiler.Now() : 0;
            // inside the try: a session owns native memory, so it must go back even when this throws
            session.Reshape([1, 3, 48, targetWidth]);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecReshape, t);
            t = profile ? PipelineProfiler.Now() : 0;
            Span<float> inputSpan = session.InputData;
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecPool, t);
            // Reuse the request's resize scratch; safe because this request is
            // exclusively held for the duration of the call.
            long started = profile ? PipelineProfiler.Now() : 0;
            int resizedWidth = PPOCRPreprocess.Rec(source, sourceWidth, sourceHeight, sourceStride,
                targetWidth, inputSpan, session.InputIsNhwc, format);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecPreprocess, started);
            started = profile ? PipelineProfiler.Now() : 0;
            CtcDecodeInput decoded = RunCtcGraph(session, inputSpan, request.Filter);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecGraph, started);
            try
            {
                int[] shape = session.OutputShape.Dimensions;
                if (shape.Length != 3 || shape[0] != 1 || shape[2] != ClassCount)
                    throw new InvalidDataException("Recognizer output shape is incompatible with dictionary.");
                int timeSteps = shape[1];
                if (decoded.IsCompact
                    ? decoded.Indices.Length != timeSteps || decoded.Scores.Length != timeSteps
                    : decoded.Dense.Length != checked(timeSteps * ClassCount))
                    throw new InvalidDataException("Recognizer output size mismatch.");
                started = profile ? PipelineProfiler.Now() : 0;
                PaddleOcrRecognitionResult result = Decode(decoded.Dense, decoded.Indices,
                    decoded.Scores, timeSteps, resizedWidth, targetWidth, decoded.DenseIsLogits,
                    request);
                if (profile) PipelineProfiler.Add(PipelineProfiler.RecDecode, started);
                return result;
            }
            finally { decoded.Dispose(); }
        }
        finally
        {
            long started = profile ? PipelineProfiler.Now() : 0;
            if (!session.GpuAlive) _gpuRecAlive = false;
            ReturnSession(session);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecRelease, started);
        }
    }

    /// <summary>Recognizes one text-line crop and returns its raw per-time-step class scores instead of decoded text,
    /// for callers that run their own CTC decoding.</summary>
    /// <remarks>Preprocessing is that of Recognize, and so is the greedy argmax of every row. No character filter or
    /// right-to-left reordering applies: the scores cover every class, in visual order.</remarks>
    /// <returns>A copy of <c>TimeSteps * ClassCount * sizeof(float)</c> bytes that may be pooled; dispose it when done.
    /// Its <see cref="PaddleOcrFrameScores.Kind"/> says whether the values are known logits.</returns>
    public PaddleOcrFrameScores RecognizeFrameScores(ReadOnlySpan<byte> source, int sourceWidth, int sourceHeight,
        int sourceStride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        float[]? none = null;
        return RecognizeFrameScores(source, sourceWidth, sourceHeight, sourceStride, format, ref none, callerBuffer: false);
    }

    /// <summary>Same as <see cref="RecognizeFrameScores(ReadOnlySpan{byte}, int, int, int, ImagePixelFormat)"/>, but the
    /// scores go into <paramref name="buffer"/>, so that a loop over many lines does not allocate a matrix per line.</summary>
    /// <param name="buffer">Receives the scores; replaced by a larger array when null or too small. Keep passing the same
    /// variable, one per thread.</param>
    /// <returns>A view of <paramref name="buffer"/>: the next call that gets the same buffer overwrites it. Disposing it
    /// leaves the buffer to the caller.</returns>
    public PaddleOcrFrameScores RecognizeFrameScores(ReadOnlySpan<byte> source, int sourceWidth, int sourceHeight,
        ref float[]? buffer, int sourceStride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
        => RecognizeFrameScores(source, sourceWidth, sourceHeight, sourceStride, format, ref buffer, callerBuffer: true);

    private PaddleOcrFrameScores RecognizeFrameScores(ReadOnlySpan<byte> source, int sourceWidth, int sourceHeight,
        int sourceStride, ImagePixelFormat format, ref float[]? buffer, bool callerBuffer)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrRecognizer));
        sourceStride = ImagePixels.ResolveStride(sourceWidth, sourceStride, format);
        if ((long)sourceWidth * sourceHeight > _options.MaxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        int targetWidth = SelectTargetWidth(sourceWidth, sourceHeight);
        IOcrSession session = RentSession(1, targetWidth);
        try
        {
            session.IntraOpThreads = _compiled.IntraOpThreads;
            session.Reshape([1, 3, 48, targetWidth]);
            Span<float> input = session.InputData;
            int resizedWidth = PPOCRPreprocess.Rec(source, sourceWidth, sourceHeight, sourceStride,
                targetWidth, input, session.InputIsNhwc, format);
            ReadOnlySpan<float> dense = session.RunInternalSkipFinalSoftmax(input, out bool logits);
            int[] shape = session.OutputShape.Dimensions;
            if (shape.Length != 3 || shape[0] != 1 || shape[2] != ClassCount)
                throw new InvalidDataException("Recognizer output shape is incompatible with dictionary.");
            int timeSteps = shape[1];
            if (dense.Length != checked(timeSteps * ClassCount))
                throw new InvalidDataException("Recognizer output size mismatch.");
            float[] values;
            if (!callerBuffer) values = PooledArrays.Rent<float>(dense.Length);
            else if (buffer is not null && buffer.Length >= dense.Length) values = buffer;
            else buffer = values = new float[dense.Length];
            dense.CopyTo(values);
            return new PaddleOcrFrameScores(values, timeSteps, ClassCount, resizedWidth, targetWidth,
                logits ? PaddleOcrFrameScoreKind.Logits : PaddleOcrFrameScoreKind.ModelOutput, ownsValues: !callerBuffer);
        }
        finally
        {
            if (!session.GpuAlive) _gpuRecAlive = false;
            ReturnSession(session);
        }
    }

    private IOcrSession RentSession(int batch, int width)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrRecognizer));
        int volume = checked(batch * 3 * 48 * width);
        IOcrSession? session = TryTakeBestFit(volume);
        if (session is null)
        {
            session = _backend.Create(_compiled);
            // RunCtcGraph stops before the vocab MatMul; do not plan the
            // [T×vocab] logits/softmax planes that path never writes.
            session.PlanForCtcProjection = true;
        }
        return session;
    }

    // ConcurrentBag handed whatever session was on top, so each of the ~8
    // line workers independently ratcheted to the widest line it had ever
    // seen. Same photo, next request: a different worker ate that max and
    // grew again. Best-fit keeps the fat buffer on the sessions that
    // already paid for it.
    private IOcrSession? TryTakeBestFit(int volume)
    {
        lock (_poolLock)
        {
            int count = _sessions.Count;
            if (count == 0) return null;
            int bestFit = -1, largest = 0;
            int bestFitWater = int.MaxValue, largestWater = -1;
            for (int i = 0; i < count; i++)
            {
                int water = _sessions[i].HighWaterInputVolume;
                if (water > largestWater)
                {
                    largestWater = water;
                    largest = i;
                }
                if (water >= volume && water < bestFitWater)
                {
                    bestFitWater = water;
                    bestFit = i;
                }
            }
            int take = bestFit >= 0 ? bestFit : largest;
            IOcrSession session = _sessions[take];
            int last = count - 1;
            if (take != last) _sessions[take] = _sessions[last];
            _sessions.RemoveAt(last);
            Interlocked.Decrement(ref _pooledCount);
            return session;
        }
    }

    internal int SelectWidthForCrop(int sourceWidth, int sourceHeight) =>
        SelectTargetWidth(sourceWidth, sourceHeight);

    /// <summary>
    /// Recognizes several same-target-width crops in one batched graph run.
    /// Every kernel iterates the batch dimension with per-sample math, so each
    /// line's result is bit-identical to a standalone <see cref="Recognize(ReadOnlySpan{byte}, int, int, int, ImagePixelFormat, PaddleOcrRunOptions)"/>.
    /// </summary>
    internal void RecognizeBatch(byte[] cropBuffer, int[] offsets, int[] cropBytes,
        int[] widths, int[] heights, ReadOnlySpan<int> lineIndices, int targetWidth,
        PaddleOcrRecognitionResult[] results, int intraOpThreads, CtcDecodeRequest request)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrRecognizer));
        int n = lineIndices.Length;
        bool profile = PipelineProfiler.Enabled;
        long t = profile ? PipelineProfiler.Now() : 0;
        IOcrSession session = RentSession(n, targetWidth);
        int[] resizedWidths = [];
        try
        {
            session.IntraOpThreads = intraOpThreads;
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecRent, t);
            t = profile ? PipelineProfiler.Now() : 0;
            session.Reshape([n, 3, 48, targetWidth]);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecReshape, t);
            t = profile ? PipelineProfiler.Now() : 0;
            int sampleLength = checked(3 * 48 * targetWidth);
            Span<float> input = session.InputData;
            resizedWidths = PooledArrays.Rent<int>(n);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecPool, t);
            long started = profile ? PipelineProfiler.Now() : 0;
            for (int k = 0; k < n; k++)
            {
                int line = lineIndices[k];
                int sourceWidth = widths[line], sourceHeight = heights[line];
                if ((long)sourceWidth * sourceHeight > _options.MaxImagePixels)
                    throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
                resizedWidths[k] = PPOCRPreprocess.Rec(
                    cropBuffer.AsSpan(offsets[line], cropBytes[line]), sourceWidth, sourceHeight,
                    checked(sourceWidth * 3), targetWidth,
                    input.Slice(k * sampleLength, sampleLength), session.InputIsNhwc);
            }
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecPreprocess, started);
            started = profile ? PipelineProfiler.Now() : 0;
            CtcDecodeInput decoded = RunCtcGraph(session, input, request.Filter);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecGraph, started);
            try
            {
                int[] shape = session.OutputShape.Dimensions;
                if (shape.Length != 3 || shape[0] != n || shape[2] != ClassCount)
                    throw new InvalidDataException("Recognizer output shape is incompatible with dictionary.");
                int timeSteps = shape[1];
                int sampleOutput = checked(timeSteps * ClassCount);
                if (decoded.IsCompact
                    ? decoded.Indices.Length != checked(n * timeSteps) ||
                      decoded.Scores.Length != checked(n * timeSteps)
                    : decoded.Dense.Length != checked(n * sampleOutput))
                    throw new InvalidDataException("Recognizer output size mismatch.");
                started = profile ? PipelineProfiler.Now() : 0;
                for (int k = 0; k < n; k++)
                    results[lineIndices[k]] = Decode(
                        decoded.IsCompact ? [] : decoded.Dense.Slice(k * sampleOutput, sampleOutput),
                        decoded.IsCompact ? decoded.Indices.Slice(k * timeSteps, timeSteps) : [],
                        decoded.IsCompact ? decoded.Scores.Slice(k * timeSteps, timeSteps) : [],
                        timeSteps, resizedWidths[k], targetWidth, decoded.DenseIsLogits, request);
                if (profile) PipelineProfiler.Add(PipelineProfiler.RecDecode, started);
            }
            finally { decoded.Dispose(); }
        }
        finally
        {
            long started = profile ? PipelineProfiler.Now() : 0;
            PooledArrays.Return(resizedWidths);
            if (!session.GpuAlive) _gpuRecAlive = false;
            ReturnSession(session);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecRelease, started);
        }
    }

    /// <summary>
    /// GPU path: every unit (same-target-width line group) of one image runs
    /// in a single device submission via <see cref="IBatchedCtcSession"/>.
    /// Units keep their exact widths — no cross-unit padding, so each line's
    /// activations equal a standalone <see cref="RecognizeBatch"/> of its
    /// unit. Returns false when the rented session cannot batch (CPU backend /
    /// fallen back); callers then run the per-unit path, which rewrites every
    /// entry of <paramref name="results"/>.
    /// </summary>
    internal bool TryRecognizeUnitsBatched(byte[] cropBuffer, int[] offsets, int[] cropBytes,
        int[] widths, int[] heights, IReadOnlyList<int[]> units, int[] recWidths,
        PaddleOcrRecognitionResult[] results, int intraOpThreads, int preprocessWorkers,
        CtcDecodeRequest request)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrRecognizer));
        if (units.Count == 0) return true;
        bool profile = PipelineProfiler.Enabled;
        long t = profile ? PipelineProfiler.Now() : 0;
        var shapes = new int[units.Count][];
        long volume = 0;
        for (int u = 0; u < units.Count; u++)
        {
            shapes[u] = [units[u].Length, 3, 48, recWidths[units[u][0]]];
            volume += (long)units[u].Length * 3 * 48 * recWidths[units[u][0]];
        }
        IOcrSession session = RentSessionForVolume(checked((int)volume));
        session.IntraOpThreads = intraOpThreads;
        if (profile) PipelineProfiler.Add(PipelineProfiler.RecRent, t);
        try
        {
            if (session is not IBatchedCtcSession batched || !batched.CanRunMany) return false;
            t = profile ? PipelineProfiler.Now() : 0;
            Span<float> input = batched.ReshapeMany(shapes);
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecReshape, t);
            int total = 0;
            foreach (int[] unit in units) total += unit.Length;
            int[] resized = new int[total];
            int[] lineOf = new int[total], widthOf = new int[total];
            long[] posOf = new long[total];
            long started = profile ? PipelineProfiler.Now() : 0;
            long pos = 0;
            int k = 0;
            for (int u = 0; u < units.Count; u++)
            {
                int w = shapes[u][3];
                foreach (int line in units[u])
                {
                    if ((long)widths[line] * heights[line] > _options.MaxImagePixels)
                        throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
                    lineOf[k] = line; widthOf[k] = w; posOf[k] = pos;
                    pos += 3 * 48 * w;
                    k++;
                }
            }
            // Exclusive window between the GPU CLS and REC submissions: lines
            // resize into disjoint slices of the batched input, in parallel.
            unsafe
            {
                fixed (float* inputPtr = input)
                {
                    nint inputAddress = (nint)inputPtr;
                    bool nhwc = session.InputIsNhwc;
                    PPOCRPreprocess.ForLines(total, preprocessWorkers, j =>
                    {
                        int line = lineOf[j], sw = widths[line], sh = heights[line], w = widthOf[j];
                        var dst = new Span<float>((float*)inputAddress + posOf[j], 3 * 48 * w);
                        resized[j] = PPOCRPreprocess.Rec(
                            cropBuffer.AsSpan(offsets[line], cropBytes[line]), sw, sh,
                            checked(sw * 3), w, dst, nhwc);
                    });
                }
            }
            if (profile) PipelineProfiler.Add(PipelineProfiler.RecPreprocess, started);
            started = profile ? PipelineProfiler.Now() : 0;
            if (!batched.TryResolveManyHead(out int[] rows, out CtcHead head))
                return false;
            if (head.Columns != ClassCount)
                throw new InvalidDataException("Recognizer output shape is incompatible with dictionary.");
            int[] batches = new int[units.Count];
            int[] rowStart = new int[units.Count + 1], lineStart = new int[units.Count + 1];
            for (int u = 0; u < units.Count; u++)
            {
                batches[u] = units[u].Length;
                rowStart[u + 1] = rowStart[u] + units[u].Length * rows[u];
                lineStart[u + 1] = lineStart[u] + units[u].Length;
            }
            int totalRows = rowStart[units.Count];
            RestrictedCtcProjection? restricted = request.Filter?.For(head.Projection);
            int[] indices = PooledArrays.Rent<int>(totalRows);
            float[] scores = PooledArrays.Rent<float>(totalRows);
            try
            {
                // Batches of units arrive while later ones still run on the
                // GPU; each batch's activations are back to back, so one
                // ArgMax call covers it (same per-row kernel as a per-unit call).
                bool Ready(float[] acts, int[] offsets, int first, int count)
                {
                    int r0 = rowStart[first], r1 = rowStart[first + count];
                    for (int u = first; u < first + count; u++)
                        if (offsets[u] != rowStart[u] * head.Inner)
                            throw new InvalidOperationException("REC activations are not contiguous.");
                    if (restricted is not null)
                        restricted.ArgMaxUnits(acts.AsSpan(r0 * head.Inner, (r1 - r0) * head.Inner),
                            batches.AsSpan(first, count), rows.AsSpan(first, count),
                            indices.AsSpan(r0, r1 - r0), scores.AsSpan(r0, r1 - r0), intraOpThreads);
                    else if (!head.Projection.ArgMaxUnits(acts.AsSpan(r0 * head.Inner, (r1 - r0) * head.Inner),
                            batches.AsSpan(first, count), rows.AsSpan(first, count),
                            indices.AsSpan(r0, r1 - r0), scores.AsSpan(r0, r1 - r0), intraOpThreads))
                        return false;
                    for (int u = first; u < first + count; u++)
                    {
                        int T = rows[u];
                        for (int i = 0; i < units[u].Length; i++)
                        {
                            int row = rowStart[u] + i * T, line = lineStart[u] + i;
                            results[units[u][i]] = Decode([], indices.AsSpan(row, T), scores.AsSpan(row, T),
                                T, resized[line], shapes[u][3], false, request);
                        }
                    }
                    return true;
                }
                // false: GPU fell back or ArgMax declined — the caller's
                // per-unit path rewrites every result
                bool ok = batched.TryRunManyUntilCtcProjection(Ready);
                if (profile) PipelineProfiler.Add(PipelineProfiler.RecGraph, started);
                return ok;
            }
            finally
            {
                PooledArrays.Return(indices);
                PooledArrays.Return(scores);
            }
        }
        finally
        {
            if (!session.GpuAlive) _gpuRecAlive = false;
            ReturnSession(session);
        }
    }

    private IOcrSession RentSessionForVolume(int volume)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrRecognizer));
        IOcrSession? session = TryTakeBestFit(volume);
        if (session is null)
        {
            session = _backend.Create(_compiled);
            session.PlanForCtcProjection = true;
        }
        return session;
    }

    /// <summary>
    /// CTC graph + projection. Session stops before the vocab MatMul; this
    /// method owns compact ArgMax scratch via ArrayPool (Recognizer is
    /// concurrent across rented sessions, so instance fields are unsafe).
    /// </summary>
    private CtcDecodeInput RunCtcGraph(IOcrSession session, ReadOnlySpan<float> input, CtcFilterState? filter)
    {
        if (session.TryRunUntilCtcProjection(input, out CtcProjectionOperands ops))
        {
            int rowCount = ops.RowCount;
            int[] indices = PooledArrays.Rent<int>(rowCount);
            float[] scores = PooledArrays.Rent<float>(rowCount);
            long matMulStarted = session.IsProfilingEnabled ? Stopwatch.GetTimestamp() : 0;
            if (filter is not null && ops.Activations.Length == rowCount * ops.Inner)
            {
                // any head width: the restricted projection always produces compact rows
                filter.For(ops.Projection).ArgMax(ops.Activations, ops.Batch, ops.Rows,
                    indices.AsSpan(0, rowCount), scores.AsSpan(0, rowCount), session.IntraOpThreads);
                if (matMulStarted != 0)
                    session.NoteProfile("MatMul", matMulStarted);
                return CtcDecodeInput.Compact(indices, scores, rowCount);
            }
            if (ops.Projection.IsFused && ops.Activations.Length == rowCount * ops.Inner
                && ops.Projection.ArgMax(ops.Activations, ops.Batch, ops.Rows,
                indices.AsSpan(0, rowCount), scores.AsSpan(0, rowCount), session.IntraOpThreads))
            {
                if (matMulStarted != 0)
                    session.NoteProfile("MatMul", matMulStarted);
                return CtcDecodeInput.Compact(indices, scores, rowCount);
            }
            PooledArrays.Return(indices);
            PooledArrays.Return(scores);
        }

        ReadOnlySpan<float> dense = session.RunInternalSkipFinalSoftmax(input, out bool logits);
        return CtcDecodeInput.FromDense(dense, logits);
    }

    private void ReturnSession(IOcrSession session)
    {
        if (!_backend.CanPool(session))
        {
            session.Dispose();
            return;
        }
        lock (_poolLock)
        {
            if (_disposed || _sessions.Count >= _options.MaxPooledSessions)
            {
                session.Dispose();
                return;
            }
            _sessions.Add(session);
            _pooledCount = _sessions.Count;
        }
    }

    private PaddleOcrRecognitionResult Decode(ReadOnlySpan<float> dense,
        ReadOnlySpan<int> compactIndices, ReadOnlySpan<float> compactScores,
        int timeSteps, int resizedWidth, int tensorWidth, bool denseIsLogits, CtcDecodeRequest request)
    {
        PaddleOcrRecognitionResult result = DecodeCtc(_labels, _maxLabelChars, request.Capture,
            dense, compactIndices, compactScores, timeSteps, resizedWidth, tensorWidth, denseIsLogits,
            request.Allowed);
        return _visualToLogical ? result with { Text = PaddleOcrBidi.VisualToLogical(result.Text) } : result;
    }

    /// <summary>
    /// Greedy CTC decode. Each emitted token's span is the half-open run of
    /// that class: repeated frames are included, and blank frames are excluded.
    /// A run that reaches the last step keeps <paramref name="timeSteps"/> as
    /// its exclusive end.
    /// </summary>
    internal static PaddleOcrRecognitionResult DecodeCtc(string[] labels, int maxLabelChars, bool capture,
        ReadOnlySpan<float> dense, ReadOnlySpan<int> compactIndices, ReadOnlySpan<float> compactScores,
        int timeSteps, int resizedWidth, int tensorWidth, bool denseIsLogits,
        ReadOnlySpan<int> allowed = default)
    {
        bool compact = !compactIndices.IsEmpty;
        bool filtered = !allowed.IsEmpty;
        int classCount = checked(labels.Length + 2);
        int previous = 0, emitted = 0, textLength = 0, open = -1;
        double scoreSum = 0;
        // Rent scratch for this call so the recognizer stays thread-safe; only
        // the returned immutable string is allocated for the decoded text.
        // Alignment scratch is rented only when requested and holds no
        // references, so returning it does not keep dictionary strings alive.
        int requiredChars = checked(timeSteps * Math.Max(1, maxLabelChars));
        char[] rented = PooledArrays.Rent<char>(requiredChars);
        CtcRun[]? runs = capture && timeSteps > 0 ? PooledArrays.Rent<CtcRun>(timeSteps) : null;
        try
        {
            Span<char> textScratch = rented;
            for (int step = 0; step < timeSteps; step++)
            {
                ReadOnlySpan<float> rowValues = compact
                    ? []
                    : dense.Slice(step * classCount, classCount);
                int best;
                float bestValue;
                if (compact)
                {
                    best = compactIndices[step];
                    bestValue = compactScores[step];
                }
                else if (filtered) best = ArgMaxAllowed(rowValues, allowed, out bestValue);
                else best = CtcGreedyDecoder.ArgMax(rowValues, out bestValue);
                if (best != 0 && (step == 0 || best != previous))
                {
                    if (best == labels.Length + 1)
                        textScratch[textLength++] = ' ';
                    else
                    {
                        string label = labels[best - 1];
                        label.AsSpan().CopyTo(textScratch[textLength..]);
                        textLength += label.Length;
                    }
                    // Softmax is monotonic, so class selection used logits.
                    // Compact rows already carry the winner's softmax
                    // probability (the fused projection accumulates the
                    // denominator online). Dense logit rows compute only the
                    // probability that contributes to the result score; blank
                    // and CTC-repeat rows need no exp at all.
                    float probability = compact
                        ? bestValue
                        : filtered
                        ? AllowedProbability(rowValues, allowed, bestValue, denseIsLogits)
                        : denseIsLogits
                        ? CtcGreedyDecoder.MaxProbability(rowValues, bestValue)
                        : bestValue;
                    scoreSum += probability;
                    if (runs is not null)
                    {
                        if (open >= 0) runs[open].End = step;
                        runs[emitted] = new CtcRun
                        {
                            Start = step,
                            End = timeSteps,
                            Label = best == labels.Length + 1 ? -1 : best - 1,
                            Score = probability
                        };
                        open = emitted;
                    }
                    emitted++;
                }
                else if (runs is not null && open >= 0 && best != previous)
                {
                    // A blank ends the run. The blank frame is excluded;
                    // repeated frames of this class stayed inside until here.
                    runs[open].End = step;
                    open = -1;
                }
                previous = best;
            }
            PaddleOcrCtcSpan[]? spans = null;
            if (capture) spans = emitted == 0 ? [] : MaterializeRuns(labels, runs!, emitted);
            return new PaddleOcrRecognitionResult(new string(rented, 0, textLength),
                emitted == 0 ? 0 : (float)(scoreSum / emitted),
                emitted, resizedWidth, timeSteps)
            {
                TensorWidth = tensorWidth,
                CtcSpans = spans
            };
        }
        finally
        {
            PooledArrays.Return(rented);
            PooledArrays.Return(runs);
        }
    }

    // Dense rows under a character filter: argmax over the allowed classes (ascending, so ties keep
    // the lower class like the full argmax) and the winner's probability renormalized over them.
    private static int ArgMaxAllowed(ReadOnlySpan<float> row, ReadOnlySpan<int> allowed, out float max)
    {
        int best = allowed[0];
        max = row[best];
        for (int j = 1; j < allowed.Length; j++)
        {
            float v = row[allowed[j]];
            if (v > max) { max = v; best = allowed[j]; }
        }
        return best;
    }

    private static float AllowedProbability(ReadOnlySpan<float> row, ReadOnlySpan<int> allowed, float best, bool logits)
    {
        double sum = 0;
        if (logits)
        {
            foreach (int c in allowed) sum += Math.Exp(row[c] - best);
            return (float)(1 / sum);
        }
        foreach (int c in allowed) sum += row[c];
        return sum > 0 ? (float)(best / sum) : 0;
    }

    private static PaddleOcrCtcSpan[] MaterializeRuns(string[] labels, CtcRun[] runs, int emitted)
    {
        PaddleOcrCtcSpan[] spans = new PaddleOcrCtcSpan[emitted];
        for (int i = 0; i < emitted; i++)
        {
            CtcRun run = runs[i];
            string text = run.Label < 0 ? " " : labels[run.Label];
            spans[i] = new PaddleOcrCtcSpan(text, run.Score, run.Start, run.End);
        }
        return spans;
    }

    /// <summary>Pooled decode scratch. Label -1 is the CTC space token.</summary>
    private struct CtcRun
    {
        public int Start;
        public int End;
        public int Label;
        public float Score;
    }

    /// <summary>
    /// Widest adaptive tensor (a crop about 2700 times as wide as high). Far past any text line; the
    /// graph's arena already takes about 1 GB there and its size overflows not much further on.
    /// </summary>
    internal const int MaxAdaptiveWidth = 131_072;

    private int SelectTargetWidth(int sourceWidth, int sourceHeight)
    {
        if (!_options.AdaptiveWidth) return _options.TargetWidth;
        long scaled = ((long)48 * sourceWidth + sourceHeight - 1) / sourceHeight;
        // OpenVINO.NET's dynamic recognizer pads each batch to the next
        // multiple of 32. For the managed per-crop path, select the same
        // bucket. Adaptive mode deliberately has no 320-pixel upper cap:
        // long text lines retain their natural width instead of being
        // compressed into a fixed input tensor.
        long bucket = ((scaled + 31) / 32) * 32;
        bucket = Math.Max(bucket, 32L);
        if (bucket > MaxAdaptiveWidth)
            throw new InvalidOperationException(
                $"Text line crop {sourceWidth}x{sourceHeight} is too wide for its height to recognize (tensor width {bucket}, limit {MaxAdaptiveWidth}).");
        return (int)bucket;
    }

    public void Dispose()
    {
        IOcrSession[] draining;
        lock (_poolLock)
        {
            if (_disposed) return;
            _disposed = true;
            draining = _sessions.ToArray();
            _sessions.Clear();
            _pooledCount = 0;
        }
        foreach (IOcrSession session in draining)
            session.Dispose();
        _compiled.Dispose();
        if (_ownsModel) _model.Dispose();
    }

    /// <summary>
    /// CTC decode view: either session dense logits/probs or compact ArgMax
    /// buffers (class index + its softmax probability per step) rented for
    /// this call. Dispose returns rented arrays.
    /// </summary>
    private ref struct CtcDecodeInput
    {
        private int[]? _rentedIndices;
        private float[]? _rentedScores;
        private readonly int _compactLength;

        private CtcDecodeInput(ReadOnlySpan<float> dense, bool denseIsLogits)
        {
            Dense = dense;
            DenseIsLogits = denseIsLogits;
            _rentedIndices = null;
            _rentedScores = null;
            _compactLength = 0;
        }

        private CtcDecodeInput(int[] indices, float[] scores, int length)
        {
            Dense = [];
            DenseIsLogits = false;
            _rentedIndices = indices;
            _rentedScores = scores;
            _compactLength = length;
        }

        internal static CtcDecodeInput FromDense(ReadOnlySpan<float> dense, bool denseIsLogits)
            => new(dense, denseIsLogits);

        internal static CtcDecodeInput Compact(int[] indices, float[] scores, int length)
            => new(indices, scores, length);

        internal ReadOnlySpan<float> Dense { get; }
        internal ReadOnlySpan<int> Indices =>
            _rentedIndices is null ? [] : _rentedIndices.AsSpan(0, _compactLength);
        internal ReadOnlySpan<float> Scores =>
            _rentedScores is null ? [] : _rentedScores.AsSpan(0, _compactLength);
        internal bool DenseIsLogits { get; }
        internal bool IsCompact => _rentedIndices is not null;

        internal void Dispose()
        {
            if (_rentedIndices is not null)
            {
                PooledArrays.Return(_rentedIndices);
                _rentedIndices = null;
            }
            if (_rentedScores is not null)
            {
                PooledArrays.Return(_rentedScores);
                _rentedScores = null;
            }
        }
    }
}
