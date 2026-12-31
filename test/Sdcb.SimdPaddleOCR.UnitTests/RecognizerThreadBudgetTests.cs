using System.IO.Compression;
using System.Reflection;
using System.Text;
using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR.UnitTests;

/// <summary><see cref="PaddleOcrRecognizerOptions.IntraOpThreads"/> of a standalone recognizer, on the FusedCtcScore fixture.</summary>
public class RecognizerThreadBudgetTests
{
    private const int Width = 4, Height = 48, Classes = 1024;

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(16)]
    public void ExplicitBudgetWins(int requested)
    {
        using PaddleOcrRecognizer recognizer = Create(requested);

        Assert.Equal(requested, ReadBudget(recognizer));
    }

    [Fact]
    public void ZeroKeepsTheAutomaticBudget()
    {
        using PaddleOcrRecognizer recognizer = Create(0);

        Assert.Equal(Parallelism.ResolveRecognizerIntraOp(1), ReadBudget(recognizer));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(17)]
    public void OutOfRangeBudgetThrows(int requested)
    {
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() => Create(requested));

        Assert.Contains(nameof(PaddleOcrRecognizerOptions.IntraOpThreads), error.Message);
    }

    [Fact]
    public void BudgetDoesNotChangeTheResult()
    {
        using PaddleOcrRecognizer automatic = Create(0), single = Create(1);
        byte[] crop = Enumerable.Range(0, Width * Height * 3).Select(i => (byte)(i * 7)).ToArray();

        using PaddleOcrFrameScores expected = automatic.RecognizeFrameScores(crop, Width, Height);
        using PaddleOcrFrameScores actual = single.RecognizeFrameScores(crop, Width, Height);
        for (int i = 0; i < expected.Values.Length; i++)
            Assert.InRange(Math.Abs(expected.Values[i] - actual.Values[i]), 0, 1e-3);
        Assert.Equal(automatic.Recognize(crop, Width, Height).Text, single.Recognize(crop, Width, Height).Text);
    }

    private static PaddleOcrRecognizer Create(int intraOpThreads)
    {
        using Stream fixture = typeof(RecognizerThreadBudgetTests).Assembly.GetManifestResourceStream(
            "Sdcb.SimdPaddleOCR.UnitTests.Fixtures.FusedCtcScore.onnx.gz")!;
        using var onnx = new GZipStream(fixture, CompressionMode.Decompress);
        string dictionary = string.Join("\n", Enumerable.Repeat("A", Classes - 2));
        return new PaddleOcrRecognizer(onnx, Encoding.UTF8.GetBytes(dictionary), new PaddleOcrRecognizerOptions
        {
            TargetWidth = Width, AdaptiveWidth = false, Backend = OcrBackend.Cpu, IntraOpThreads = intraOpThreads
        });
    }

    private static int ReadBudget(PaddleOcrRecognizer recognizer) =>
        ((CompiledModel)typeof(PaddleOcrRecognizer).GetField("_compiled", BindingFlags.Instance | BindingFlags.NonPublic)!
            .GetValue(recognizer)!).IntraOpThreads;
}
