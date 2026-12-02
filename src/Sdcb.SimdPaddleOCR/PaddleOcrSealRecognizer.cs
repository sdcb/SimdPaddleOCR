namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Seal (stamp) text recognition, PaddleX's seal pipeline without layout analysis: detect the curved
/// text regions (<see cref="PaddleOcrSealDetector"/>), straighten each one
/// (<see cref="PaddleOcrSealDetector.Rectify"/>), then read it with an ordinary text-line recognizer:
/// <code>
/// using var detector = new PaddleOcrSealDetector(SealDetectionModel.OpenRead());
/// using var models = PaddleOcrModelSet.Load(ChineseV6MediumModels.Default);
/// using var recognizer = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span);
/// var seal = new PaddleOcrSealRecognizer(detector, recognizer);
/// foreach (PaddleOcrSealLine line in seal.Run(bgr, width, height)) Console.WriteLine(line.Text);
/// </code>
/// The stages are borrowed, not owned: dispose them yourself. Thread-safe when the stages are.
/// </summary>
public sealed class PaddleOcrSealRecognizer
{
    /// <summary>Pairs a seal detector with a text-line recognizer; both stay owned by the caller.</summary>
    public PaddleOcrSealRecognizer(PaddleOcrSealDetector detector, PaddleOcrRecognizer recognizer)
    {
        Detector = detector ?? throw new ArgumentNullException(nameof(detector));
        Recognizer = recognizer ?? throw new ArgumentNullException(nameof(recognizer));
    }

    /// <summary>The seal text detector.</summary>
    public PaddleOcrSealDetector Detector { get; }
    /// <summary>The recognizer that reads each straightened line.</summary>
    public PaddleOcrRecognizer Recognizer { get; }

    /// <summary>Detects, straightens and reads every seal text region, in detection order.</summary>
    public PaddleOcrSealLine[] Run(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        PaddleOcrSealRegion[] regions = Detector.Detect(source, width, height, stride, format);
        PaddleOcrSealLine[] lines = new PaddleOcrSealLine[regions.Length];
        for (int i = 0; i < regions.Length; i++)
        {
            PaddleOcrImage crop = PaddleOcrSealDetector.Rectify(source, width, height, regions[i], stride, format);
            PaddleOcrRecognitionResult r = crop.IsEmpty
                ? new PaddleOcrRecognitionResult("", 0, 0, 0, 0)
                : Recognizer.Recognize(crop.Pixels, crop.Width, crop.Height, 0, ImagePixelFormat.Bgr24);
            lines[i] = new PaddleOcrSealLine { Region = regions[i], LineWidth = crop.Width, LineHeight = crop.Height, Text = r.Text, Score = r.Score };
        }
        return lines;
    }
}
