using System.Numerics;
using System.Runtime.InteropServices;
using Sdcb.SimdOnnx.Decoding;

namespace Sdcb.SimdPaddleOCR;

/// <summary>Per-call CTC decode request: alignment capture plus the resolved character filter (null = none).</summary>
internal readonly struct CtcDecodeRequest
{
    internal CtcDecodeRequest(bool capture, CtcFilterState? filter)
    {
        Capture = capture;
        Filter = filter;
    }

    internal bool Capture { get; }
    internal CtcFilterState? Filter { get; }
    internal ReadOnlySpan<int> Allowed => Filter is null ? [] : Filter.Allowed;
}

/// <summary>
/// A <see cref="PaddleOcrCharacterFilter"/> resolved against one dictionary: the allowed class
/// indices (ascending, blank first) and the projection restricted to them, built on first use.
/// </summary>
internal sealed class CtcFilterState
{
    private RestrictedCtcProjection? _head;

    private CtcFilterState(int[] allowed, bool allowsSpace)
    {
        Allowed = allowed;
        AllowsSpace = allowsSpace;
    }

    /// <summary>Allowed CTC classes in ascending order; [0] is the blank (class 0).</summary>
    internal int[] Allowed { get; }
    /// <summary>The CTC space token (last class) is allowed, so word-gap spaces may be inserted too.</summary>
    internal bool AllowsSpace { get; }

    /// <summary>Null when the filter restricts nothing for this dictionary (the unfiltered decode is used as is).</summary>
    internal static CtcFilterState? Build(string[] labels, PaddleOcrCharacterFilter filter)
    {
        if (filter.IsNone) return null;
        HashSet<char>? allow = filter.Allowed is null ? null : new HashSet<char>(filter.Allowed);
        HashSet<char>? block = filter.Blocked is null ? null : new HashSet<char>(filter.Blocked);
        bool Ok(string label)
        {
            foreach (char c in label)
                if (allow is not null && !allow.Contains(c) || block is not null && block.Contains(c))
                    return false;
            return true;
        }
        List<int> allowed = [0];
        for (int i = 0; i < labels.Length; i++)
            if (Ok(labels[i])) allowed.Add(i + 1);
        bool space = Ok(" ");
        if (space) allowed.Add(labels.Length + 1);
        return allowed.Count == labels.Length + 2 ? null : new CtcFilterState([.. allowed], space);
    }

    /// <summary>The projection restricted to <see cref="Allowed"/>; rebuilt only if a different projection shows up.</summary>
    internal RestrictedCtcProjection For(CtcProjection projection)
    {
        RestrictedCtcProjection? head = Volatile.Read(ref _head);
        if (head is not null && ReferenceEquals(head.Source, projection)) return head;
        head = new RestrictedCtcProjection(projection, Allowed);
        Volatile.Write(ref _head, head);
        return head;
    }
}

/// <summary>
/// The CTC projection over a subset of its classes: per row, the best allowed class (ties keep the
/// lower index, as the full argmax does) and its softmax probability over the allowed classes only.
/// Wide subsets (the fused kernel's 1024+ classes) reuse <see cref="CtcProjection"/> on the extracted
/// columns; narrow ones (digits, ASCII) take a dot product per allowed class, cheaper than the full head.
/// </summary>
internal sealed class RestrictedCtcProjection
{
    private readonly int[] _map;
    private readonly CtcProjection? _fused;
    private readonly float[] _transposed = [];   // [k, inner]
    private readonly float[]? _bias;

    internal RestrictedCtcProjection(CtcProjection source, int[] allowed)
    {
        Source = source;
        _map = allowed;
        int inner = source.Inner, columns = source.Columns, k = allowed.Length;
        if (allowed[^1] >= columns) throw new InvalidDataException("Recognizer output is incompatible with dictionary.");
        Inner = inner;
        float[] w = source.Weights;
        if (source.Bias is { } bias)
        {
            _bias = new float[k];
            for (int j = 0; j < k; j++) _bias[j] = bias[allowed[j]];
        }
        if (k >= 1024 && inner >= 64)
        {
            float[] sub = new float[checked(inner * k)];
            for (int r = 0; r < inner; r++)
                for (int j = 0; j < k; j++)
                    sub[r * k + j] = w[r * columns + allowed[j]];
            CtcProjection fused = new(sub, _bias, inner, k);
            if (fused.IsFused) { _fused = fused; return; }
        }
        _transposed = new float[checked(k * inner)];
        for (int j = 0; j < k; j++)
            for (int r = 0; r < inner; r++)
                _transposed[j * inner + r] = w[r * columns + allowed[j]];
    }

    internal CtcProjection Source { get; }
    internal int Inner { get; }

    internal void ArgMax(ReadOnlySpan<float> features, int batch, int rows,
        Span<int> indices, Span<float> probabilities, int threads)
    {
        int count = checked(batch * rows);
        if (_fused is not null && _fused.ArgMax(features, batch, rows, indices, probabilities, threads))
            Remap(indices.Slice(0, count));
        else Narrow(features, count, indices, probabilities, threads);
    }

    internal void ArgMaxUnits(ReadOnlySpan<float> features, ReadOnlySpan<int> batches, ReadOnlySpan<int> rows,
        Span<int> indices, Span<float> probabilities, int threads)
    {
        int count = 0;
        for (int u = 0; u < batches.Length; u++) count = checked(count + batches[u] * rows[u]);
        if (_fused is not null && _fused.ArgMaxUnits(features, batches, rows, indices, probabilities, threads))
            Remap(indices.Slice(0, count));
        else Narrow(features, count, indices, probabilities, threads);
    }

    private void Remap(Span<int> indices)
    {
        for (int i = 0; i < indices.Length; i++) indices[i] = _map[indices[i]];
    }

    private void Narrow(ReadOnlySpan<float> features, int count, Span<int> indices, Span<float> probabilities, int threads)
    {
        if (features.Length < (long)count * Inner || indices.Length < count || probabilities.Length < count)
            throw new ArgumentException("Projection buffers are too small.");
        int k = _map.Length;
        // a few rows per chunk amortizes the scratch; only shard when there is real work
        int chunks = threads <= 1 || (long)count * k * Inner < 1 << 18 ? 1 : Math.Min(threads, (count + 7) / 8);
        if (chunks <= 1)
        {
            NarrowRows(features, 0, count, indices, probabilities);
            return;
        }
        unsafe
        {
            fixed (float* f = features)
            fixed (int* ix = indices)
            fixed (float* px = probabilities)
            {
                nint fa = (nint)f, ia = (nint)ix, pa = (nint)px;
                int length = features.Length;
                Parallel.For(0, chunks, c =>
                {
                    int begin = (int)((long)count * c / chunks), end = (int)((long)count * (c + 1) / chunks);
                    NarrowRows(new ReadOnlySpan<float>((void*)fa, length), begin, end,
                        new Span<int>((void*)ia, count), new Span<float>((void*)pa, count));
                });
            }
        }
    }

    private void NarrowRows(ReadOnlySpan<float> features, int begin, int end, Span<int> indices, Span<float> probabilities)
    {
        int k = _map.Length, inner = Inner;
        float[] logits = PooledArrays.Rent<float>(k);
        try
        {
            for (int row = begin; row < end; row++)
            {
                ReadOnlySpan<float> a = features.Slice(row * inner, inner);
                int best = 0;
                float max = float.NegativeInfinity;
                for (int j = 0; j < k; j++)
                {
                    float v = Dot(a, _transposed.AsSpan(j * inner, inner)) + (_bias is null ? 0 : _bias[j]);
                    if (float.IsNaN(v) || float.IsInfinity(v)) throw new InvalidDataException("Recognizer output is invalid.");
                    logits[j] = v;
                    if (v > max) { max = v; best = j; }
                }
                double sum = 0;
                for (int j = 0; j < k; j++) sum += Math.Exp(logits[j] - max);
                indices[row] = _map[best];
                probabilities[row] = (float)(1 / sum);
            }
        }
        finally { PooledArrays.Return(logits); }
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int i = 0;
        float sum = 0;
        if (Vector.IsHardwareAccelerated && a.Length >= Vector<float>.Count)
        {
            ReadOnlySpan<Vector<float>> va = MemoryMarshal.Cast<float, Vector<float>>(a);
            ReadOnlySpan<Vector<float>> vb = MemoryMarshal.Cast<float, Vector<float>>(b);
            Vector<float> acc = Vector<float>.Zero;
            for (int v = 0; v < va.Length; v++) acc += va[v] * vb[v];
            sum = Vector.Dot(acc, Vector<float>.One);
            i = va.Length * Vector<float>.Count;
        }
        for (; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }
}
