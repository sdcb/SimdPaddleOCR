using System.Diagnostics;
using System.Globalization;
using System.Text;
using SimdPaddleOCR.Server.Contracts;

namespace SimdPaddleOCR.Server.Hosting;

/// <summary>Per-request stage times, for the <c>timings</c> member and the <c>Server-Timing</c> header.</summary>
public sealed class StageTimer
{
    private readonly long _start = Stopwatch.GetTimestamp();
    private long _mark = Stopwatch.GetTimestamp();

    public double QueueMs { get; private set; }
    public double DecodeMs { get; private set; }
    public double? OrientationMs { get; set; }
    public double? UnwarpMs { get; set; }
    public double? LayoutMs { get; private set; }
    public double InferenceMs { get; private set; }

    public double TotalMs => Ms(_start);

    /// <summary>Milliseconds since the previous mark, rounded to 0.1, and starts the next stage.</summary>
    public double Lap()
    {
        long now = Stopwatch.GetTimestamp();
        double ms = Math.Round(Stopwatch.GetElapsedTime(_mark, now).TotalMilliseconds, 1);
        _mark = now;
        return ms;
    }

    public void Queue() => QueueMs = Lap();
    public void Decode() => DecodeMs = Lap();
    public void Layout() => LayoutMs = Lap();
    public void Inference() => InferenceMs = Lap();

    /// <summary>Starts timing the next stage without recording the time since the last mark.</summary>
    public void Restart() => _mark = Stopwatch.GetTimestamp();

    public Timings ToTimings() => new(QueueMs, DecodeMs, OrientationMs, UnwarpMs, LayoutMs, InferenceMs, Math.Round(TotalMs, 1));

    public string ToHeader()
    {
        StringBuilder sb = new();
        void Add(string name, double? ms)
        {
            if (ms is null) return;
            if (sb.Length > 0) sb.Append(", ");
            sb.Append(name).Append(";dur=").Append(ms.Value.ToString("0.0", CultureInfo.InvariantCulture));
        }
        Add("queue", QueueMs);
        Add("decode", DecodeMs);
        Add("orientation", OrientationMs);
        Add("unwarp", UnwarpMs);
        Add("layout", LayoutMs);
        Add("inference", InferenceMs);
        Add("total", Math.Round(TotalMs, 1));
        return sb.ToString();
    }

    private static double Ms(long from) => Stopwatch.GetElapsedTime(from).TotalMilliseconds;
}
