using System.IO.Compression;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny;
using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR.UnitTests;

/// <summary>A session whose Reshape failed (out of memory, or a shape too large to plan) stays usable.</summary>
public class FailedReshapeTests
{
    private static readonly int[] s_small = [1, 3, 48, 64], s_large = [1, 3, 48, 640];

    [Fact]
    public void RetryOfAFailedShapeDoesNotReturnThePreviousBuffer()
    {
        using Model model = Model.Load(ChineseV6TinyModel.Recognition.OpenRead());
        using var compiled = new CompiledModel(model, intraOpThreads: 1);
        using var s = new CpuOcrSession(compiled) { PlanForCtcProjection = true };
        s.Reshape(s_small);

        s.GrowFault = _ => throw new OutOfMemoryException();
        for (int i = 0; i < 2; i++)
        {
            Assert.Throws<OutOfMemoryException>(() => s.Reshape(s_large));
            Assert.Equal(3 * 48 * 64, s.InputData.Length);   // never more than the arena holds
        }
        s.GrowFault = null;

        foreach (int[] shape in new[] { s_large, s_small })
        {
            s.Reshape(shape);
            Assert.Equal(3 * 48 * shape[3], s.InputData.Length);
            s.InputData.Fill(0.25f);
            using var fresh = new CpuOcrSession(compiled) { PlanForCtcProjection = true };
            fresh.Reshape(shape);
            fresh.InputData.Fill(0.25f);
            Assert.Equal(fresh.RunInternal(fresh.InputData).ToArray(), s.RunInternal(s.InputData).ToArray());
        }
    }

    // A session owns native memory and has no finalizer: one that is not returned is leaked for good.
    [Fact]
    public void RecognizerReturnsTheSessionWhenReshapeThrows()
    {
        const int tooWide = 8_000_000;   // the plan's arena size overflows, before anything is allocated
        byte[] crop = new byte[64 * 48 * 3];
        using PaddleOcrRecognizer fixedWidth = Recognizer(new() { AdaptiveWidth = false, TargetWidth = tooWide, Backend = OcrBackend.Cpu });
        for (int i = 0; i < 2; i++)
        {
            Assert.Throws<OverflowException>(() => fixedWidth.Recognize(crop, 64, 48));
            Assert.Equal(1, fixedWidth.PooledSessions);
            Assert.Throws<OverflowException>(() => fixedWidth.RecognizeFrameScores(crop, 64, 48));
            Assert.Equal(1, fixedWidth.PooledSessions);
        }

        using PaddleOcrRecognizer adaptive = Recognizer(new() { Backend = OcrBackend.Cpu });
        string expected = adaptive.Recognize(crop, 64, 48).Text;
        Assert.Throws<OverflowException>(() => adaptive.RecognizeBatch(crop, [0], [crop.Length], [64], [48], [0], tooWide,
            new PaddleOcrRecognitionResult[1], 1, default));
        Assert.Equal(1, adaptive.PooledSessions);
        Assert.Equal(expected, adaptive.Recognize(crop, 64, 48).Text);
    }

    [Fact]
    public void DetectorReturnsTheSessionWhenReshapeThrows()
    {
        // a graph that only accepts [n,3,48,4]: planning it for a detector input throws
        using Stream fixture = typeof(FailedReshapeTests).Assembly.GetManifestResourceStream(
            "Sdcb.SimdPaddleOCR.UnitTests.Fixtures.FusedCtcScore.onnx.gz")!;
        using var onnx = new GZipStream(fixture, CompressionMode.Decompress);
        using var detector = new PaddleOcrDetector(onnx, new PaddleOcrDetectorOptions { Backend = OcrBackend.Cpu });
        for (int i = 0; i < 2; i++)
        {
            var error = Assert.ThrowsAny<Exception>(() => detector.Detect(new byte[64 * 64 * 3], 64, 64));
            Assert.Contains("Reshape", error.StackTrace);
            Assert.Equal(1, detector.PooledSessions);
        }
    }

    [Fact]
    public void CropTooWideForItsHeightIsRejectedBeforeRentingASession()
    {
        using PaddleOcrRecognizer recognizer = Recognizer(new() { Backend = OcrBackend.Cpu });
        const int widest = PaddleOcrRecognizer.MaxAdaptiveWidth / 48;
        Assert.InRange(recognizer.SelectWidthForCrop(widest, 1), 1, PaddleOcrRecognizer.MaxAdaptiveWidth);

        byte[] crop = new byte[20_000 * 3];
        var error = Assert.Throws<InvalidOperationException>(() => recognizer.Recognize(crop, 20_000, 1));
        Assert.Contains("20000x1", error.Message);
        Assert.Throws<InvalidOperationException>(() => recognizer.RecognizeFrameScores(crop, 20_000, 1));
        Assert.Equal(0, recognizer.PooledSessions);
    }

    private static PaddleOcrRecognizer Recognizer(PaddleOcrRecognizerOptions options) =>
        new(ChineseV6TinyModel.Recognition.OpenRead(), ChineseV6TinyModel.Dictionary.OpenRead(), options);
}
