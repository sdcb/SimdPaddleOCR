<Query Kind="Program">
  <NuGetReference>Sdcb.SimdPaddleOCR</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.DocLayoutV3</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.TableStructure</NuGetReference>
  <NuGetReference Version="2.1.0">Sdcb.SimdCodecs</NuGetReference>
  <Namespace>Sdcb.SimdCodecs</Namespace>
  <Namespace>Sdcb.SimdCodecs.Abstractions</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.DocLayoutV3</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.TableStructure</Namespace>
  <Namespace>System.Linq</Namespace>
  <Namespace>System.Net.Http</Namespace>
  <Namespace>System.Threading.Tasks</Namespace>
</Query>

async Task Main()
{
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

	// a region is a view into the page: slice at SourceOffset and keep the page stride (no copy)
	using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default);
	using PaddleOcrTableStructureRecognizer structure = new(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());
	foreach (PaddleOcrLayoutRegion table in regions.Where(r => r.Label == "table"))
	{
		ReadOnlySpan<byte> crop = page.Pixels.Slice(table.SourceOffset(page.Stride));
		PaddleOcrTableStructure s = structure.Recognize(crop, table.Width, table.Height, page.Stride);
		PaddleOcrResult text = ocr.Run(crop, table.Width, table.Height, page.Stride);
		Util.RawHtml(PaddleOcrTableRecognition.Merge(s, text.Lines)).Dump($"Table at [{table.X1}, {table.Y1}]");
	}
}
