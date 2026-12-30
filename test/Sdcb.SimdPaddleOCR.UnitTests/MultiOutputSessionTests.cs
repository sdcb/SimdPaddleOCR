using System.IO.Compression;
using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR.UnitTests;

/// <summary>
/// Sessions over graphs with several outputs (the 3.0 layout and table models): every output after a run,
/// on the CPU and through the GPU session (which falls back to the CPU without a device).
/// </summary>
public class MultiOutputSessionTests
{
    private static Model Load()
    {
        using Stream gz = typeof(MultiOutputSessionTests).Assembly.GetManifestResourceStream("Fixtures.MultiOutput.onnx.gz")
            ?? throw new FileNotFoundException("Fixtures.MultiOutput.onnx.gz");
        using var onnx = new GZipStream(gz, CompressionMode.Decompress);
        return Model.Load(onnx);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllOutputs_AfterRun(bool auto)
    {
        var compiled = new CompiledModel(Load(), intraOpThreads: 1);
        using IOcrSession s = OcrSessionFactory.Create(compiled, auto ? OcrBackend.Auto : OcrBackend.Cpu);
        int[] shape = [2, 3, 4, 5];
        s.Reshape(shape);
        float[] x = Enumerable.Range(0, 120).Select(i => (i % 17 - 8) / 4f).ToArray();
        // the OCR plans take a channels-last input (InputIsNhwc); outputs are logical NCHW
        Span<float> dst = s.InputData;
        for (int n = 0; n < 2; n++)
            for (int c = 0; c < 3; c++)
                for (int hw = 0; hw < 20; hw++)
                    dst[s.InputIsNhwc ? (n * 20 + hw) * 3 + c : (n * 3 + c) * 20 + hw] = x[(n * 3 + c) * 20 + hw];
        ReadOnlySpan<float> y1 = s.RunInternal(s.InputData);
        Assert.Equal(3, s.OutputCount);
        Assert.Equal(x.Select(v => Math.Max(v, 0f)).ToArray(), y1.ToArray());
        Assert.Equal(x.Select(v => Math.Max(v, 0f)).ToArray(), s.GetOutput(0).ToArray());
        float[] y2 = s.GetOutput(1).ToArray();
        for (int i = 0; i < x.Length; i++)
            Assert.True(Math.Abs(y2[i] - 1f / (1f + MathF.Exp(-x[i]))) < 2e-3f, $"sigmoid[{i}] {y2[i]}");
        Assert.Equal([2f, 3f, 4f, 5f], s.GetOutput(2).ToArray());
        Assert.Equal(shape, s.GetOutputShape(1).Dimensions);
        Assert.Equal([4], s.GetOutputShape(2).Dimensions);
    }
}
