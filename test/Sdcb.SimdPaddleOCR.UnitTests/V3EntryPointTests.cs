using System.IO.Compression;
using System.Text;

namespace Sdcb.SimdPaddleOCR.UnitTests;

/// <summary>
/// 3.0 entry points on tiny stand-in models (build/create-orientation-test-fixtures.py,
/// build/create-v3-unit-fixtures.py). The real models are checked by the CLI smoke
/// (<c>--v3</c>) against PaddleX goldens.
/// </summary>
public class V3EntryPointTests
{
    private static Stream Fixture(string name)
    {
        var assembly = typeof(V3EntryPointTests).Assembly;
        Stream gz = assembly.GetManifestResourceStream($"Fixtures.{name}.onnx.gz")
            ?? assembly.GetManifestResourceStream($"Sdcb.SimdPaddleOCR.UnitTests.Fixtures.{name}.onnx.gz")
            ?? throw new FileNotFoundException(name);
        return new GZipStream(gz, CompressionMode.Decompress);
    }

    private static byte[] Solid(int width, int height, byte b, byte g, byte r)
    {
        byte[] image = new byte[width * height * 3];
        for (int i = 0; i < image.Length; i += 3) { image[i] = b; image[i + 1] = g; image[i + 2] = r; }
        return image;
    }

    // ------------------------------------------------------------------ table classification
    private static PaddleOcrTableClassifier Table(PaddleOcrTableClassifierOptions? options = null)
    {
        using Stream onnx = Fixture("DocOrientationTiny2");
        return new PaddleOcrTableClassifier(onnx, options ?? new() { Backend = OcrBackend.Cpu });
    }

    [Theory]
    [InlineData(0, 0, 255, PaddleOcrTableType.Wired)]    // red -> class 0
    [InlineData(0, 255, 0, PaddleOcrTableType.Wireless)] // green -> class 1
    public void TableClassifier_ReturnsArgmax(byte b, byte g, byte r, PaddleOcrTableType expected)
    {
        using var classifier = Table();
        PaddleOcrTableClassification result = classifier.Classify(Solid(60, 20, b, g, r), 60, 20);
        Assert.Equal(expected, result.Type);
        Assert.InRange(result.Score, 0.5f, 1f);
    }

    [Fact]
    public void TableClassifier_RejectsFourClassModelAndInvalidInput()
    {
        using (Stream four = Fixture("DocOrientationTiny4"))
            Assert.Throws<ArgumentException>(() => new PaddleOcrTableClassifier(four, new() { Backend = OcrBackend.Cpu }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Table(new() { Backend = OcrBackend.Cpu, IntraOpThreads = 17 }));
        using var classifier = Table();
        Assert.Throws<ArgumentException>(() => classifier.Classify(new byte[3], 2, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => classifier.Classify([], 0, 1));
        using var small = Table(new() { Backend = OcrBackend.Cpu, MaxImagePixels = 100 });
        Assert.Throws<InvalidOperationException>(() => small.Classify(new byte[11 * 10 * 3], 11, 10));
    }

    [Fact]
    public void TableClassifier_ConcurrentCalls()
    {
        using var classifier = Table(new() { Backend = OcrBackend.Cpu, IntraOpThreads = 1, MaxPooledSessions = 2 });
        byte[] red = Solid(40, 30, 0, 0, 255), green = Solid(30, 40, 0, 255, 0);
        Parallel.For(0, 64, i =>
        {
            bool even = i % 2 == 0;
            PaddleOcrTableClassification c = even ? classifier.Classify(red, 40, 30) : classifier.Classify(green, 30, 40);
            Assert.Equal(even ? PaddleOcrTableType.Wired : PaddleOcrTableType.Wireless, c.Type);
        });
    }

    // ------------------------------------------------------------------ layout analysis
    private static PaddleOcrLayoutDetector Layout(PaddleOcrLayoutDetectorOptions? options = null)
    {
        using Stream onnx = Fixture("LayoutTiny");
        return new PaddleOcrLayoutDetector(onnx, options ?? new() { Backend = OcrBackend.Cpu });
    }

    [Fact]
    public void LayoutDetector_ReadsThreeInputsAndThreeOutputs()
    {
        using var detector = Layout();
        Assert.Equal(25, detector.Labels.Count);
        // 64 x 40 page: the tiny model's detections are in source pixels already (scale_factor 1)
        PaddleOcrLayoutRegion[] regions = detector.Detect(Solid(64, 40, 0, 0, 255), 64, 40);
        Assert.Equal(2, regions.Length);
        PaddleOcrLayoutRegion text = regions[0], table = regions[1];
        Assert.Equal("text", text.Label);
        Assert.Equal(22, text.ClassId);
        Assert.Equal(1, text.Order);
        Assert.Equal((2, 4, 20, 30), (text.X1, text.Y1, text.X2, text.Y2));
        Assert.Equal(4, text.Polygon.Length);
        Assert.Equal("table", table.Label);
        Assert.Null(table.Order);
        Assert.Equal((40, 4, 60, 24), (table.X1, table.Y1, table.X2, table.Y2));
    }

    [Fact]
    public void LayoutDetector_RejectsAndValidates()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Layout(new() { Backend = OcrBackend.Cpu, ScoreThreshold = float.NaN }));
        Assert.Throws<ArgumentException>(() => Layout(new() { Backend = OcrBackend.Cpu, Labels = [] }));
        using (Stream sealOnnx = Fixture("SealTiny"))
            Assert.Throws<ArgumentException>(() => new PaddleOcrLayoutDetector(sealOnnx, new() { Backend = OcrBackend.Cpu }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Layout(new() { Backend = OcrBackend.Cpu, IntraOpThreads = 17 }));
        using var detector = Layout();
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.Detect([], 0, 1));
        using var small = Layout(new() { Backend = OcrBackend.Cpu, MaxImagePixels = 100 });
        Assert.Throws<InvalidOperationException>(() => small.Detect(new byte[11 * 10 * 3], 11, 10));
    }

    [Fact]
    public void LayoutDetector_ConcurrentCalls()
    {
        using var detector = Layout(new() { Backend = OcrBackend.Cpu, IntraOpThreads = 1, MaxPooledSessions = 2 });
        byte[] page = Solid(48, 32, 255, 255, 255);
        Parallel.For(0, 8, _ =>
        {
            PaddleOcrLayoutRegion[] regions = detector.Detect(page, 48, 32);
            Assert.Equal(2, regions.Length);
            Assert.Equal(1, regions[0].Order);
        });
    }

    // ------------------------------------------------------------------ seal detection
    private static PaddleOcrSealDetector Seal(PaddleOcrSealDetectorOptions? options = null)
    {
        using Stream onnx = Fixture("SealTiny");
        return new PaddleOcrSealDetector(onnx, options ?? new() { Backend = OcrBackend.Cpu });
    }

    [Fact]
    public void SealDetector_FindsTheRedRegionInSourcePixels()
    {
        const int width = 200, height = 120;
        byte[] image = new byte[width * height * 3];
        for (int y = 40; y < 80; y++)
            for (int x = 50; x < 150; x++)
                image[(y * width + x) * 3 + 2] = 255;
        using var detector = Seal();
        PaddleOcrSealRegion[] regions = detector.Detect(image, width, height);
        PaddleOcrSealRegion region = Assert.Single(regions);
        Assert.InRange(region.Score, 0.9f, 1f);
        float minX = region.Polygon.Min(p => p.X), maxX = region.Polygon.Max(p => p.X);
        float minY = region.Polygon.Min(p => p.Y), maxY = region.Polygon.Max(p => p.Y);
        // the outline is the square, unclipped outwards by area * 0.5 / perimeter (~6.7 px here)
        Assert.InRange(minX, 38, 52);
        Assert.InRange(maxX, 148, 162);
        Assert.InRange(minY, 28, 42);
        Assert.InRange(maxY, 78, 92);

        PaddleOcrImage line = PaddleOcrSealDetector.Rectify(image, width, height, region);
        Assert.Equal(line.Width * line.Height * 3, line.Pixels.Length);
        Assert.True(line.Width > line.Height, $"{line.Width}x{line.Height}");
        Assert.Empty(detector.Detect(new byte[width * height * 3], width, height));
    }

    [Fact]
    public void SealDetector_RejectsInvalidOptionsAndInput()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Seal(new() { Backend = OcrBackend.Cpu, Threshold = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Seal(new() { Backend = OcrBackend.Cpu, LimitSideLength = 8 }));
        using var detector = Seal();
        Assert.Throws<ArgumentException>(() => detector.Detect(new byte[3], 2, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.Detect([], 0, 1));
    }

    [Fact]
    public void SealDetector_RejectsNonPositiveUnclipAndDegenerateOutlines()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Seal(new() { Backend = OcrBackend.Cpu, UnclipRatio = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => Seal(new() { Backend = OcrBackend.Cpu, UnclipRatio = float.PositiveInfinity }));
        byte[] image = Solid(40, 30, 255, 255, 255);
        System.Numerics.Vector2[][] degenerate =
        [
            [],
            [new(5, 5), new(20, 5)],
            [new(5, 5), new(10, 5), new(20, 5), new(30, 5)],      // collinear
            [new(7, 7), new(7, 7), new(7, 7), new(7, 7)],         // one point
        ];
        foreach (System.Numerics.Vector2[] polygon in degenerate)
        {
            PaddleOcrImage line = PaddleOcrSealDetector.Rectify(image, 40, 30, new PaddleOcrSealRegion { Polygon = polygon, Score = 1 });
            Assert.True(line.IsEmpty);
            Assert.Empty(line.Pixels);
        }
        // an outline running off the image edge still crops
        PaddleOcrImage edge = PaddleOcrSealDetector.Rectify(image, 40, 30,
            new PaddleOcrSealRegion { Polygon = [new(-5, -5), new(45, -5), new(45, 10), new(-5, 10)], Score = 1 });
        Assert.False(edge.IsEmpty);
    }

    [Fact]
    public void TableMerge_WithoutLinesReturnsTheStructureHtml()
    {
        PaddleOcrTableStructure s = new()
        {
            Tokens = ["<html>", "<body>", "<table>", "<tr>", "<td></td>", "</tr>", "</table>", "</body>", "</html>"],
            Cells = [new PaddleOcrTableCell { X1 = 0, Y1 = 0, X2 = 10, Y2 = 10, Corners = [new(0, 0), new(10, 0), new(10, 10), new(0, 10)] }],
            Score = 1, ImageWidth = 10, ImageHeight = 10,
        };
        Assert.Equal(s.Html, PaddleOcrTableRecognition.Merge(s, Array.Empty<PaddleOcrLine>()));
        Assert.Equal(s.Html, PaddleOcrTableRecognition.Merge(s, Array.Empty<PaddleOcrTableText>(), 0, 0, 10, 10));
    }

    // ------------------------------------------------------------------ document unwarping
    [Theory]
    [InlineData(ImagePixelFormat.Bgr24)]
    [InlineData(ImagePixelFormat.Rgba32)]
    public void Unwarper_WritesTheModelImageInTheSourceFormat(ImagePixelFormat format)
    {
        const int width = 7, height = 5;
        int bpp = ImagePixels.BytesPerPixel(format), stride = width * bpp + 3;
        byte[] source = new byte[stride * height];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int o = y * stride + x * bpp;
                source[o] = (byte)(10 * x); source[o + 1] = (byte)(20 * y); source[o + 2] = 200;
                if (bpp == 4) source[o + 3] = 17;
            }
        using Stream onnx = Fixture("UnwarpTiny");
        using var unwarper = new PaddleOcrDocumentUnwarper(onnx, new() { Backend = OcrBackend.Cpu });
        byte[] flat = unwarper.Unwarp(source, width, height, stride, format);
        Assert.Equal(width * height * bpp, flat.Length);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int s = y * stride + x * bpp, d = (y * width + x) * bpp;
                for (int c = 0; c < 3; c++)
                    Assert.InRange(flat[d + c], 254 - source[s + c], 255 - source[s + c]); // (1 - v/255) * 255, truncated
                if (bpp == 4) Assert.Equal(255, flat[d + 3]);
            }
        Assert.Throws<InvalidOperationException>(() =>
        {
            using Stream again = Fixture("UnwarpTiny");
            using var small = new PaddleOcrDocumentUnwarper(again, new() { Backend = OcrBackend.Cpu, MaxImagePixels = 10 });
            small.Unwarp(source, width, height, stride, format);
        });
    }

    // ------------------------------------------------------------------ right-to-left recognition
    [Theory]
    [InlineData(PaddleOcrBidiMode.Auto, true)]
    [InlineData(PaddleOcrBidiMode.VisualToLogical, true)]
    [InlineData(PaddleOcrBidiMode.None, false)]
    public void Recognizer_ReordersRightToLeftText(PaddleOcrBidiMode mode, bool reordered)
    {
        // FusedCtcScore: 8 steps, class 1 (the first label) is emitted where x = 1, 1022 labels in total.
        // The first label is two Arabic letters (visual order "بج"); the line reads "بج" twice.
        const int width = 4, height = 48, steps = 8, inner = 72, classes = 1024;
        string dictionary = "بج\n" + string.Join("\n", Enumerable.Repeat("A", classes - 3));
        using Stream onnx = Fixture("FusedCtcScore");
        using var recognizer = new PaddleOcrRecognizer(onnx, Encoding.UTF8.GetBytes(dictionary),
            new PaddleOcrRecognizerOptions { TargetWidth = width, AdaptiveWidth = false, Backend = OcrBackend.Cpu, Bidi = mode });
        Assert.Equal(reordered, recognizer.ReordersRightToLeft);

        byte[] pixels = new byte[width * height * 3];
        int[] x = [1, 0, 0, 0, 1, 0, 0, 0];
        for (int step = 0; step < steps; step++)
            if (x[step] == 1)
            {
                int nchw = step * inner, pixel = nchw % (width * height), channel = nchw / (width * height);
                pixels[pixel * 3 + channel] = 255;
            }
        PaddleOcrRecognitionResult result = recognizer.Recognize(pixels, width, height);
        Assert.Equal(reordered ? "جبجب" : "بجبج", result.Text);
    }

    [Fact]
    public void Recognizer_AutoKeepsLeftToRightDictionaries()
    {
        const int classes = 1024;
        string dictionary = string.Join("\n", Enumerable.Repeat("A", classes - 2));
        using Stream onnx = Fixture("FusedCtcScore");
        using var recognizer = new PaddleOcrRecognizer(onnx, Encoding.UTF8.GetBytes(dictionary),
            new PaddleOcrRecognizerOptions { TargetWidth = 4, AdaptiveWidth = false, Backend = OcrBackend.Cpu });
        Assert.False(recognizer.ReordersRightToLeft);
    }
}
