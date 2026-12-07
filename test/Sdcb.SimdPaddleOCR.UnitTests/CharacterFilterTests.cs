using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
using Sdcb.SimdOnnx.Decoding;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny;

namespace Sdcb.SimdPaddleOCR.UnitTests;

/// <summary>Character white / black lists in CTC decoding (issue #50).</summary>
public class CharacterFilterTests
{
    [Fact]
    public void MaskKeepsBlankAndChecksEveryCharacterOfALabel()
    {
        // classes: 0 blank, 1..6 labels, 7 space
        string[] labels = ["a", "b", "1", "\U0001D7D8", "ab", "a1"];
        CtcFilterState state = CtcFilterState.Build(labels, new PaddleOcrCharacterFilter("ab"))!;
        Assert.Equal([0, 1, 2, 5], state.Allowed);
        Assert.False(state.AllowsSpace);

        state = CtcFilterState.Build(labels, new PaddleOcrCharacterFilter(blocked: "b"))!;
        Assert.Equal([0, 1, 3, 4, 6, 7], state.Allowed);
        Assert.True(state.AllowsSpace);

        // both lists: allowed minus blocked; a surrogate pair needs both of its units
        state = CtcFilterState.Build(labels, new PaddleOcrCharacterFilter("ab1 𝟘", blocked: "1"))!;
        Assert.Equal([0, 1, 2, 4, 5, 7], state.Allowed);

        // only the blank left
        Assert.Equal([0], CtcFilterState.Build(labels, new PaddleOcrCharacterFilter(""))!.Allowed);

        // nothing restricted: no filter state at all, so decoding is the unfiltered one
        Assert.Null(CtcFilterState.Build(labels, PaddleOcrCharacterFilter.None));
        Assert.Null(CtcFilterState.Build(labels, new PaddleOcrCharacterFilter("ab1 𝟘")));
        Assert.Null(CtcFilterState.Build(labels, new PaddleOcrCharacterFilter(blocked: "xyz")));
    }

    [Theory]
    [InlineData(11)]     // narrow: per-class dot products
    [InlineData(1100)]   // wide: the fused packed kernel on the extracted columns
    public void RestrictedProjectionMatchesMaskedSoftmax(int k)
    {
        const int Inner = 72, Columns = 2048, Batch = 2, Rows = 9;
        Random random = new(50 + k);
        float[] w = [.. Enumerable.Range(0, Inner * Columns).Select(_ => (float)(random.NextDouble() * 2 - 1))];
        float[] bias = [.. Enumerable.Range(0, Columns).Select(_ => (float)(random.NextDouble() - 0.5))];
        float[] features = [.. Enumerable.Range(0, Batch * Rows * Inner).Select(_ => (float)(random.NextDouble() * 2 - 1))];
        int[] allowed = [0, .. Enumerable.Range(1, Columns - 1).OrderBy(_ => random.Next()).Take(k - 1).OrderBy(c => c)];
        CtcProjection projection = new(w, bias, Inner, Columns);
        RestrictedCtcProjection restricted = new(projection, allowed);

        int count = Batch * Rows;
        int[] indices = new int[count];
        float[] probabilities = new float[count];
        restricted.ArgMax(features, Batch, Rows, indices, probabilities, threads: 2);
        int[] unitIndices = new int[count];
        float[] unitProbabilities = new float[count];
        restricted.ArgMaxUnits(features, [1, 1], [Rows, Rows], unitIndices, unitProbabilities, threads: 1);

        float[] dense = new float[count * Columns];
        for (int row = 0; row < count; row++)
        {
            for (int c = 0; c < Columns; c++)
            {
                double sum = bias[c];
                for (int i = 0; i < Inner; i++) sum += features[row * Inner + i] * w[i * Columns + c];
                dense[row * Columns + c] = (float)sum;
            }
            int best = allowed.OrderByDescending(c => dense[row * Columns + c]).ThenBy(c => c).First();
            double max = dense[row * Columns + best];
            double p = 1 / allowed.Sum(c => Math.Exp(dense[row * Columns + c] - max));
            Assert.Equal(best, indices[row]);
            Assert.Equal(p, probabilities[row], 1e-5);
            Assert.Equal(indices[row], unitIndices[row]);
            Assert.Equal(probabilities[row], unitProbabilities[row], 1e-6);
        }

        // the dense fallback (no projection operands) decodes the same text with the same score
        string[] labels = [.. Enumerable.Range(0, Columns - 2).Select(i => ((char)('A' + i % 26)).ToString() + i)];
        for (int b = 0; b < Batch; b++)
        {
            PaddleOcrRecognitionResult fromDense = PaddleOcrRecognizer.DecodeCtc(labels, 5, false,
                dense.AsSpan(b * Rows * Columns, Rows * Columns), [], [], Rows, 1, 1, true, allowed);
            PaddleOcrRecognitionResult fromCompact = PaddleOcrRecognizer.DecodeCtc(labels, 5, false,
                [], indices.AsSpan(b * Rows, Rows), probabilities.AsSpan(b * Rows, Rows), Rows, 1, 1, false);
            Assert.Equal(fromDense.Text, fromCompact.Text);
            Assert.Equal(fromDense.Score, fromCompact.Score, 1e-5);
        }
    }

    [Fact]
    public void DenseProbabilitiesAreRenormalizedOverAllowedClasses()
    {
        // one step, classes: blank, "a", "b", space; already softmaxed (no logits)
        float[] probs = [0.1f, 0.6f, 0.2f, 0.1f];
        PaddleOcrRecognitionResult r = PaddleOcrRecognizer.DecodeCtc(["a", "b"], 1, false,
            probs, [], [], 1, 1, 1, false, [0, 2]);
        Assert.Equal("b", r.Text);
        Assert.Equal(0.2f / 0.3f, r.Score, 1e-6);
    }

    [Fact]
    public void RecognizerAppliesDefaultAndPerCallFilters()
    {
        using PixelBuffer line = ImageCodecs.Decode(File.ReadAllBytes(
            Path.Combine(V3PostprocessTests.AssetDir, "rec", "en.png")), PixelFormat.Bgr24,
            cancellationToken: TestContext.Current.CancellationToken);
        using PaddleOcrModelSet models = PaddleOcrModelSet.Load(ChineseV6TinyModels.Default);
        PaddleOcrRecognizerOptions cpu = new() { Backend = OcrBackend.Cpu };
        using var plain = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span, cpu);
        using var digits = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span,
            new PaddleOcrRecognizerOptions { Backend = OcrBackend.Cpu, CharacterFilter = PaddleOcrCharacterFilter.Digits });

        PaddleOcrRecognitionResult Run(PaddleOcrRecognizer r, PaddleOcrRunOptions? o = null) =>
            r.Recognize(line.Pixels, line.Width, line.Height, line.Stride, ImagePixelFormat.Bgr24, o);

        PaddleOcrRecognitionResult unfiltered = Run(plain);
        Assert.Contains("2026", unfiltered.Text);

        PaddleOcrRecognitionResult onlyDigits = Run(digits);
        Assert.NotEmpty(onlyDigits.Text);
        Assert.All(onlyDigits.Text, c => Assert.InRange(c, '0', '9'));
        Assert.Contains("2026", onlyDigits.Text);
        Assert.InRange(onlyDigits.Score, 0f, 1f);

        // per call: the same filter on the plain recognizer, and None lifting the default
        Assert.Equal(onlyDigits.Text, Run(plain, new() { CharacterFilter = PaddleOcrCharacterFilter.Digits }).Text);
        PaddleOcrRecognitionResult lifted = Run(digits, new() { CharacterFilter = PaddleOcrCharacterFilter.None });
        Assert.Equal(unfiltered.Text, lifted.Text);
        Assert.Equal(unfiltered.Score, lifted.Score);

        // a filter that covers the whole dictionary is no filter: bit-identical
        string every = new(System.Text.Encoding.UTF8.GetString(models.DictionaryUtf8.ToArray())
            .Where(c => c != '\n' && c != '\r').Append(' ').Distinct().ToArray());
        PaddleOcrRecognitionResult all = Run(plain, new() { CharacterFilter = new PaddleOcrCharacterFilter(every) });
        Assert.Equal(unfiltered.Text, all.Text);
        Assert.Equal(unfiltered.Score, all.Score);

        // alignment spans follow the filtered decode
        PaddleOcrRecognitionResult aligned = Run(digits, new() { ReturnCtcAlignment = true });
        Assert.Equal(onlyDigits.Text, string.Concat(aligned.CtcSpans!.Select(s => s.Text)));

        // ASCII-only keeps an English line as it is
        Assert.Equal(unfiltered.Text, Run(plain, new() { CharacterFilter = PaddleOcrCharacterFilter.PrintableAscii }).Text);
    }

    [Fact]
    public void GpuFilteredTextMatchesCpu()
    {
        OcrBackend gpu = OperatingSystem.IsMacOS() ? OcrBackend.Metal : OcrBackend.Vulkan;
        using PixelBuffer page = ImageCodecs.Decode(File.ReadAllBytes(
            Path.Combine(V3PostprocessTests.AssetDir, "layout.jpg")), PixelFormat.Bgr24,
            cancellationToken: TestContext.Current.CancellationToken);
        PaddleOcrAll Load(OcrBackend b) => PaddleOcrAll.Load(ChineseV6TinyModels.Default, new PaddleOcrOptions
        {
            Detector = new() { Backend = b },
            Classifier = new() { Backend = b },
            Recognizer = new() { Backend = b },
        });
        PaddleOcrAll device;
        try { device = Load(gpu); }
        catch (Exception ex) when (ex is not OutOfMemoryException) { Assert.Skip($"no {gpu} device: {ex.Message}"); return; }
        using (device)
        using (PaddleOcrAll cpu = Load(OcrBackend.Cpu))
        {
            foreach (PaddleOcrCharacterFilter filter in new[] { PaddleOcrCharacterFilter.Digits, PaddleOcrCharacterFilter.PrintableAscii })
            {
                PaddleOcrRunOptions run = new() { CharacterFilter = filter };
                string[] a = [.. cpu.Run(page.Pixels, page.Width, page.Height, page.Stride, ImagePixelFormat.Bgr24, run).Lines.Select(l => l.Text)];
                string[] b = [.. device.Run(page.Pixels, page.Width, page.Height, page.Stride, ImagePixelFormat.Bgr24, run).Lines.Select(l => l.Text)];
                Assert.NotEmpty(a);
                Assert.All(a.Concat(b), t => Assert.True(t.All(c => filter.Allowed!.Contains(c)), t));
                // GPU activations differ from the CPU's in the last bits; allow a rare flipped line
                Assert.Equal(a.Length, b.Length);
                Assert.True(a.Zip(b).Count(p => p.First != p.Second) <= Math.Max(1, a.Length / 20),
                    string.Join(" | ", a.Zip(b).Where(p => p.First != p.Second)));
            }
        }
    }

    [Fact]
    public void PipelineFilterDropsWordGapSpacesWhenSpaceIsNotAllowed()
    {
        using PixelBuffer page = ImageCodecs.Decode(File.ReadAllBytes(
            Path.Combine(V3PostprocessTests.AssetDir, "rec", "en.png")), PixelFormat.Bgr24,
            cancellationToken: TestContext.Current.CancellationToken);
        using PaddleOcrAll ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default, new PaddleOcrOptions
        {
            SpaceGapRatio = 0.5f,
            Detector = new() { Backend = OcrBackend.Cpu },
            Classifier = new() { Backend = OcrBackend.Cpu },
            Recognizer = new() { Backend = OcrBackend.Cpu },
        });
        PaddleOcrResult r = ocr.Run(page.Pixels, page.Width, page.Height, page.Stride, ImagePixelFormat.Bgr24,
            new PaddleOcrRunOptions { CharacterFilter = PaddleOcrCharacterFilter.Digits });
        Assert.NotEmpty(r.Lines);
        Assert.All(r.Lines, l => Assert.All(l.Text, c => Assert.InRange(c, '0', '9')));
    }
}
