namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Seal (stamp) text recognition, PaddleX's seal pipeline without layout analysis: detect the curved
/// text regions (<see cref="PaddleOcrSealDetector"/>), straighten each one
/// (<see cref="PaddleOcrSealDetector.Rectify"/>), then read it with an ordinary text-line recognizer:
/// <code>
/// using var detector = new PaddleOcrSealDetector(SealDetectionModel.OpenRead());
/// using var models = PaddleOcrModelSet.Load(ChineseV6MediumModels.Default);
/// using var recognizer = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span);
/// var seal = new PaddleOcrSealRecognition(detector, recognizer);
/// foreach (PaddleOcrSealLine line in seal.Run(bgr, width, height)) Console.WriteLine(line.Text);
/// </code>
/// The stages are borrowed, not owned: dispose them yourself. Thread-safe when the stages are.
/// </summary>
public sealed class PaddleOcrSealRecognition
{
    public PaddleOcrSealRecognition(PaddleOcrSealDetector detector, PaddleOcrRecognizer recognizer)
    {
        Detector = detector ?? throw new ArgumentNullException(nameof(detector));
        Recognizer = recognizer ?? throw new ArgumentNullException(nameof(recognizer));
    }

    public PaddleOcrSealDetector Detector { get; }
    public PaddleOcrRecognizer Recognizer { get; }

    /// <summary>Detects, straightens and reads every seal text region, in detection order.</summary>
    public PaddleOcrSealLine[] Run(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        PaddleOcrSealRegion[] regions = Detector.Detect(source, width, height, stride, format);
        PaddleOcrSealLine[] lines = new PaddleOcrSealLine[regions.Length];
        for (int i = 0; i < regions.Length; i++)
        {
            byte[] crop = PaddleOcrSealDetector.Rectify(source, width, height, regions[i], out int lw, out int lh, stride, format);
            PaddleOcrRecognitionResult r = lw > 0 && lh > 0
                ? Recognizer.Recognize(crop, lw, lh, 0, ImagePixelFormat.Bgr24)
                : new PaddleOcrRecognitionResult("", 0, 0, 0, 0);
            lines[i] = new PaddleOcrSealLine { Region = regions[i], LineWidth = lw, LineHeight = lh, Text = r.Text, Score = r.Score };
        }
        return lines;
    }
}
