<Query Kind="Program">
  <NuGetReference>Sdcb.SimdPaddleOCR</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.DocLayoutV4</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.TableStructure</NuGetReference>
  <NuGetReference Version="2.1.0">Sdcb.SimdCodecs</NuGetReference>
  <Namespace>Sdcb.SimdCodecs</Namespace>
  <Namespace>Sdcb.SimdCodecs.Abstractions</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.DocLayoutV4</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.TableStructure</Namespace>
  <Namespace>System.Linq</Namespace>
  <Namespace>System.Net.Http</Namespace>
  <Namespace>System.Threading.Tasks</Namespace>
</Query>

async Task Main()
{
	// a skewed phone photo of a page: PP-DocLayoutV4 also estimates how the page is deformed
	using HttpClient http = new();
	byte[] jpeg = await http.GetByteArrayAsync("https://raw.githubusercontent.com/sdcb/SimdPaddleOCR/main/test/assets/v3/unwarp.jpg");
	using PixelBuffer page = ImageCodecs.Decode(jpeg, PixelFormat.Bgr24, new DecodeOptions { ApplyOrientation = true });

	// PP-DocLayoutV4: 25 region classes, a quad per region, reading order, page deformation. About 1 GB resident.
	using PaddleOcrLayoutDetector layout = new(DocLayoutV4Model.OpenRead());
	PaddleOcrLayoutResult result = layout.Analyze(page.Pixels, page.Width, page.Height, page.Stride);
	result.Deformation.Dump("Page deformation (roll / shear in degrees, keystone)");

	// the correction PaddleOCR-VL applies before recognition: nothing, a lossless quarter turn per crop,
	// or one page homography that straightens every region
	PaddleOcrLayoutRectifier rectifier = new(result.Deformation, page.Width, page.Height);
	new { rectifier.Kind, rectifier.QuarterTurns, rectifier.Homography }.Dump("Planned correction");

	using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default);
	using PaddleOcrTableStructureRecognizer structure = new(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());
	foreach (PaddleOcrLayoutRegion r in result.Regions)
	{
		// BGR24 crop, straightened, white outside the region's quad
		PaddleOcrImage crop = rectifier.Crop(page.Pixels, page.Stride, r);
		if (crop.IsEmpty) continue;
		using MemoryStream png = new();
		ImageCodecs.Encode(crop.Pixels, crop.Width, crop.Height, PixelFormat.Bgr24, ImageFormat.Png, png);

		object content;
		if (r.Label == "table")
		{
			PaddleOcrTableStructure s = structure.Recognize(crop.Pixels, crop.Width, crop.Height);
			content = Util.RawHtml(PaddleOcrTableRecognition.Merge(s, ocr.Run(crop.Pixels, crop.Width, crop.Height).Lines));
		}
		else if (r.Label is "image" or "chart" or "seal") content = "";
		else content = ocr.Run(crop.Pixels, crop.Width, crop.Height).Text;

		Util.HorizontalRun(true, Util.Image(png.ToArray(), Util.ScaleMode.Unscaled), content)
			.Dump($"{r.Order?.ToString() ?? "-"} {r.Label} ({r.Score:0.00})");
	}
}
