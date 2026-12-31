using System.IO.Compression;
using System.Text;

namespace Sdcb.SimdPaddleOCR.UnitTests;

/// <summary>
/// <see cref="PaddleOcrRecognizer.RecognizeFrameScores"/> on the FusedCtcScore fixture, whose
/// logits are known in closed form (see <see cref="CtcProjectionScoreTests"/>): per step,
/// blank = s+4-4x, class 1 = s+3+4x+y, every other class = s, with x and y in {-1, +1}.
/// </summary>
public class FrameScoresTests
{
    private const int Width = 4, Height = 48, Steps = 8, Inner = 72, Classes = 1024;

    [Theory]
    [InlineData(-1024)]
    [InlineData(1024)]
    public void FrameScoresAreTheClosedFormSoftmax(int commonShift)
    {
        using var recognizer = CreateRecognizer();
        int[] emits = [1, 1, 0, 1, 1, 0, 1, 1];

        using PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(Crop(emits, commonShift), Width, Height);

        Assert.Equal(PaddleOcrFrameScoreKind.Logits, scores.Kind);
        Assert.Equal(Steps, scores.TimeSteps);
        Assert.Equal(Classes, scores.ClassCount);
        Assert.Equal(recognizer.ClassCount, scores.ClassCount);
        Assert.Equal(Width, scores.TensorWidth);
        Assert.Equal(Steps * Classes, scores.Values.Length);
        for (int step = 0; step < Steps; step++)
        {
            double[] expected = ExpectedProbabilities(commonShift, emits[step] == 1 ? 1 : -1, step % 2 == 0 ? 1 : -1);
            double[] actual = Softmax(ToDoubles(scores.GetRow(step)));
            for (int c = 0; c < Classes; c++)
                Assert.InRange(Math.Abs(actual[c] - expected[c]), 0, 1e-5);
        }
    }

    [Theory]
    [InlineData(-1024)]
    [InlineData(1024)]
    public void GraphWithoutSoftmaxReturnsItsOutputUnclassified(int commonShift)
    {
        // FusedCtcScore without its final Softmax (build/create-frame-score-fixture.cs).
        using var recognizer = CreateRecognizer("LinearCtcScore");
        int[] emits = [1, 1, 0, 1, 1, 0, 1, 1];

        using PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(Crop(emits, commonShift), Width, Height);

        Assert.Equal(PaddleOcrFrameScoreKind.ModelOutput, scores.Kind);
        Assert.Equal(Steps, scores.TimeSteps);
        Assert.Equal(Classes, scores.ClassCount);
        Assert.Equal(Steps * Classes, scores.Values.Length);
        for (int step = 0; step < Steps; step++)
        {
            double[] expected = ExpectedLogits(commonShift, emits[step] == 1 ? 1 : -1, step % 2 == 0 ? 1 : -1);
            double[] actual = ToDoubles(scores.GetRow(step));
            for (int c = 0; c < Classes; c++)
                Assert.InRange(Math.Abs(actual[c] - expected[c]), 0, 1e-3);
        }
    }

    [Fact]
    public void GreedyDecodeOfFrameScoresMatchesRecognize()
    {
        using var recognizer = CreateRecognizer();
        int[][] lines = [[1, 1, 0, 1, 1, 0, 1, 1], [1, 0, 1, 1, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0]];

        foreach (int[] emits in lines)
        {
            byte[] crop = Crop(emits, 0);
            PaddleOcrRecognitionResult decoded = recognizer.Recognize(crop, Width, Height,
                options: new() { ReturnCtcAlignment = true });
            using PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(crop, Width, Height);

            List<(int Start, int End)> runs = [];
            int previous = 0;
            for (int step = 0; step < scores.TimeSteps; step++)
            {
                int best = ArgMax(scores.GetRow(step));
                if (best != 0 && best != previous) runs.Add((step, step + 1));
                else if (best != 0) runs[^1] = (runs[^1].Start, step + 1);
                previous = best;
            }

            Assert.Equal(decoded.TimeSteps, scores.TimeSteps);
            Assert.Equal(decoded.ResizedWidth, scores.ResizedWidth);
            Assert.Equal(decoded.CtcSpans!.Select(s => (s.StartColumn, s.EndColumn)), runs);
        }
    }

    [Fact]
    public void CallerBufferIsGrownOnceAndReused()
    {
        using var recognizer = CreateRecognizer();
        byte[] first = Crop([1, 1, 0, 1, 1, 0, 1, 1], 0), second = Crop([1, 0, 1, 1, 1, 0, 0, 1], 0);
        float[]? buffer = new float[1];

        PaddleOcrFrameScores a = recognizer.RecognizeFrameScores(first, Width, Height, ref buffer);
        float[] grown = buffer!;
        Assert.Equal(Steps * Classes, grown.Length);
        using (PaddleOcrFrameScores own = recognizer.RecognizeFrameScores(first, Width, Height))
            Assert.Equal(own.Values.ToArray(), a.Values.ToArray());
        a.Dispose();
        Assert.Throws<ObjectDisposedException>(() => a.Values.Length);

        // a larger buffer than needed is kept, and only the scores are exposed
        buffer = new float[Steps * Classes + 100];
        float[] larger = buffer;
        using PaddleOcrFrameScores b = recognizer.RecognizeFrameScores(second, Width, Height, ref buffer);
        Assert.Same(larger, buffer);
        Assert.Equal(Steps * Classes, b.Values.Length);
        Assert.True(b.Values.Overlaps(larger));
        using (PaddleOcrFrameScores own = recognizer.RecognizeFrameScores(second, Width, Height))
            Assert.Equal(own.Values.ToArray(), b.Values.ToArray());
    }

    [Fact]
    public void RowOutsideTheTimeStepsThrows()
    {
        using var recognizer = CreateRecognizer();
        using PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(Crop(new int[Steps], 0), Width, Height);

        Assert.Throws<ArgumentOutOfRangeException>(() => scores.GetRow(Steps).Length);
        Assert.Throws<ArgumentOutOfRangeException>(() => scores.GetRow(-1).Length);
    }

    [Fact]
    public void DisposedScoresThrowAndDisposeTwiceIsHarmless()
    {
        using var recognizer = CreateRecognizer();
        PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(Crop([1, 1, 0, 1, 1, 0, 1, 1], 0), Width, Height);

        scores.Dispose();
        scores.Dispose();

        Assert.Throws<ObjectDisposedException>(() => scores.Values.Length);
    }

    private static PaddleOcrRecognizer CreateRecognizer(string fixtureName = "FusedCtcScore")
    {
        using Stream fixture = typeof(FrameScoresTests).Assembly.GetManifestResourceStream(
            $"Sdcb.SimdPaddleOCR.UnitTests.Fixtures.{fixtureName}.onnx.gz")!;
        using var onnx = new GZipStream(fixture, CompressionMode.Decompress);
        string dictionary = string.Join("\n", Enumerable.Repeat("A", Classes - 2));
        return new PaddleOcrRecognizer(onnx, Encoding.UTF8.GetBytes(dictionary),
            new PaddleOcrRecognizerOptions { TargetWidth = Width, AdaptiveWidth = false, Backend = OcrBackend.Cpu });
    }

    private static double[] ExpectedProbabilities(int shift, int x, int y) => Softmax(ExpectedLogits(shift, x, y));

    private static double[] ExpectedLogits(int shift, int x, int y)
    {
        double[] logits = Enumerable.Repeat((double)shift, Classes).ToArray();
        logits[0] = shift + 4 - 4 * x;
        logits[1] = shift + 3 + 4 * x + y;
        return logits;
    }

    private static double[] ToDoubles(ReadOnlySpan<float> row)
    {
        double[] values = new double[row.Length];
        for (int i = 0; i < row.Length; i++) values[i] = row[i];
        return values;
    }

    private static double[] Softmax(double[] logits)
    {
        double max = logits.Max();
        double[] exp = logits.Select(v => Math.Exp(v - max)).ToArray();
        double sum = exp.Sum();
        return exp.Select(v => v / sum).ToArray();
    }

    private static int ArgMax(ReadOnlySpan<float> row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++)
            if (row[i] > row[best]) best = i;
        return best;
    }

    private static byte[] Crop(int[] classes, int commonShift)
    {
        // Same construction as CtcProjectionScoreTests: bytes 0 / 255 normalize to -1 / +1, and
        // only x, the shared offset and y of each row have nonzero weights.
        byte[] pixels = new byte[Width * Height * 3];
        for (int step = 0; step < Steps; step++)
        {
            Put(step * Inner, classes[step] == 1);
            Put(step * Inner + 1, commonShift > 0);
            Put(step * Inner + 2, step % 2 == 0);
        }
        return pixels;

        void Put(int nchwIndex, bool positive)
        {
            int pixel = nchwIndex % (Width * Height);
            int channel = nchwIndex / (Width * Height);
            pixels[pixel * 3 + channel] = positive ? (byte)255 : (byte)0;
        }
    }
}
