<Query Kind="Program">
  <NuGetReference>Sdcb.SimdPaddleOCR</NuGetReference>
  <NuGetReference Version="1.0.0-preview.1" Prerelease="true">Sdcb.SimdPaddleOCR.Models.DocLayoutV3</NuGetReference>
  <NuGetReference Version="2.1.0">Sdcb.SimdCodecs</NuGetReference>
  <Namespace>Sdcb.SimdCodecs</Namespace>
  <Namespace>Sdcb.SimdCodecs.Abstractions</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.DocLayoutV3</Namespace>
  <Namespace>System.Linq</Namespace>
  <Namespace>System.Net.Http</Namespace>
  <Namespace>System.Threading.Tasks</Namespace>
</Query>

async Task Main()
{
	// The 3.0 model packages are previews on the ProGet feed (not on nuget.org yet): add
	// https://proget.starworks.cc:88/nuget/test/v3/index.json in LINQPad (F4 > NuGet > Settings > Package sources).
	using HttpClient http = new();
	byte[] jpeg = await http.GetByteArrayAsync("https://raw.githubusercontent.com/sdcb/SimdPaddleOCR/main/test/assets/v3/layout.jpg");
	using PixelBuffer page = ImageCodecs.Decode(jpeg, PixelFormat.Bgr24, new DecodeOptions { ApplyOrientation = true });

	// PP-DocLayoutV3: 25 region classes, outlines from the masks, reading order. About 1 GB resident.
	using PaddleOcrLayoutDetector layout = new(DocLayoutV3Model.OpenRead());
	PaddleOcrLayoutRegion[] regions = layout.Detect(page.Pixels, page.Width, page.Height, page.Stride);

	regions.Select(r => new
	{
		Order = r.Order,               // 1-based reading order; null for titles, tables, images, headers, footers, ...
		r.Label,
		Score = Math.Round(r.Score, 3),
		Box = $"[{r.X1}, {r.Y1}, {r.X2}, {r.Y2}]",
		Points = r.Polygon.Length,
	}).Dump("Layout regions");
}
