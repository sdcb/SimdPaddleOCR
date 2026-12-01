<Query Kind="Program">
  <NuGetReference>Sdcb.SimdPaddleOCR</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny</NuGetReference>
  <NuGetReference Version="1.0.0-preview.1" Prerelease="true">Sdcb.SimdPaddleOCR.Models.TableClassification</NuGetReference>
  <NuGetReference Version="1.0.0-preview.1" Prerelease="true">Sdcb.SimdPaddleOCR.Models.TableStructure</NuGetReference>
  <NuGetReference Version="2.1.0">Sdcb.SimdCodecs</NuGetReference>
  <Namespace>Sdcb.SimdCodecs</Namespace>
  <Namespace>Sdcb.SimdCodecs.Abstractions</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.TableClassification</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.TableStructure</Namespace>
  <Namespace>System.Linq</Namespace>
  <Namespace>System.Net.Http</Namespace>
  <Namespace>System.Threading.Tasks</Namespace>
</Query>

async Task Main()
{
	// The 3.0 model packages are previews on the ProGet feed (not on nuget.org yet): add
	// https://proget.starworks.cc:88/nuget/test/v3/index.json in LINQPad (F4 > NuGet > Settings > Package sources).
	using HttpClient http = new();
	byte[] png = await http.GetByteArrayAsync("https://raw.githubusercontent.com/sdcb/SimdPaddleOCR/main/test/assets/v3/table-wireless.png");
	using PixelBuffer table = ImageCodecs.Decode(png, PixelFormat.Bgr24);
	using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default);

	using PaddleOcrTableClassifier tableCls = new(TableClassificationModel.OpenRead());
	using PaddleOcrTableStructureRecognizer structure = new(TableStructureModel.OpenRead(), TableStructureModel.ReadDictionary());

	// 1. wired (ruled) or wireless (borderless)
	PaddleOcrTableClassification kind = tableCls.Classify(table.Pixels, table.Width, table.Height, table.Stride);
	// 2. SLANet_plus: HTML structure tokens + one box per cell
	PaddleOcrTableStructure s = structure.Recognize(table.Pixels, table.Width, table.Height, table.Stride);
	// 3. read the text and put each line into the cell it overlaps most
	PaddleOcrTableText[] lines = ocr.Run(table.Pixels, table.Width, table.Height, table.Stride).Lines
		.Select(l => new PaddleOcrTableText(
			Math.Min(l.Box.X1, l.Box.X4), Math.Min(l.Box.Y1, l.Box.Y2),
			Math.Max(l.Box.X2, l.Box.X3), Math.Max(l.Box.Y3, l.Box.Y4), l.Text))
		.ToArray();
	string html = PaddleOcrTableRecognition.Merge(s, lines, 0, 0, table.Width, table.Height);

	Console.WriteLine($"{kind.Type} ({kind.Score:P1}), {s.Cells.Length} cells, structure score {s.Score:F3}");
	Util.RawHtml(html).Dump("Table");
}
