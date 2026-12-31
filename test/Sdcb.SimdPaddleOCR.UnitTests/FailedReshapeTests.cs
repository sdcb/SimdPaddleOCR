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
}
