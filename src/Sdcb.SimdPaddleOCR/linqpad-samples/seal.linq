<Query Kind="Program">
  <NuGetReference>Sdcb.SimdPaddleOCR</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.ChineseV6Medium</NuGetReference>
  <NuGetReference Version="1.0.0-preview.1" Prerelease="true">Sdcb.SimdPaddleOCR.Models.SealDetection</NuGetReference>
  <NuGetReference Version="2.1.0">Sdcb.SimdCodecs</NuGetReference>
  <Namespace>Sdcb.SimdCodecs</Namespace>
  <Namespace>Sdcb.SimdCodecs.Abstractions</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.ChineseV6Medium</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.SealDetection</Namespace>
  <Namespace>System.Linq</Namespace>
  <Namespace>System.Net.Http</Namespace>
  <Namespace>System.Threading.Tasks</Namespace>
</Query>

async Task Main()
{
	// The 3.0 model packages are previews on the ProGet feed (not on nuget.org yet): add
	// https://proget.starworks.cc:88/nuget/test/v3/index.json in LINQPad (F4 > NuGet > Settings > Package sources).
	using HttpClient http = new();
	byte[] png = await http.GetByteArrayAsync("https://raw.githubusercontent.com/sdcb/SimdPaddleOCR/main/test/assets/v3/seal.png");
	using PixelBuffer image = ImageCodecs.Decode(png, PixelFormat.Bgr24);
	using PaddleOcrModelSet models = await PaddleOcrModelSet.LoadAsync(ChineseV6MediumModels.Default);

	using PaddleOcrRecognizer recognizer = new(models.RecognitionModel, models.DictionaryUtf8.Span);
	using PaddleOcrSealDetector detector = new(SealDetectionModel.OpenRead());
	// Detects the text regions of round / oval seals, unrolls curved text into a straight strip, then recognizes it.
	PaddleOcrSealRecognition seal = new(detector, recognizer);   // borrows both, does not dispose them
	PaddleOcrSealLine[] lines = seal.Run(image.Pixels, image.Width, image.Height, image.Stride);

	lines.Select(l => new
	{
		l.Text,
		Score = Math.Round(l.Score, 3),
		Detection = Math.Round(l.Region.Score, 3),
		Strip = $"{l.LineWidth}x{l.LineHeight}",
	}).Dump("Seal text");
}
