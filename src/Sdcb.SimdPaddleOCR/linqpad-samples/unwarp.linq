<Query Kind="Program">
  <NuGetReference>Sdcb.SimdPaddleOCR</NuGetReference>
  <NuGetReference>Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny</NuGetReference>
  <NuGetReference Version="1.0.0-preview.1" Prerelease="true">Sdcb.SimdPaddleOCR.Models.DocumentUnwarping</NuGetReference>
  <NuGetReference Version="2.1.0">Sdcb.SimdCodecs</NuGetReference>
  <Namespace>Sdcb.SimdCodecs</Namespace>
  <Namespace>Sdcb.SimdCodecs.Abstractions</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny</Namespace>
  <Namespace>Sdcb.SimdPaddleOCR.Models.DocumentUnwarping</Namespace>
  <Namespace>System.Linq</Namespace>
  <Namespace>System.Net.Http</Namespace>
  <Namespace>System.Threading.Tasks</Namespace>
</Query>

async Task Main()
{
	// The 3.0 model packages are previews on the ProGet feed (not on nuget.org yet): add
	// https://proget.starworks.cc:88/nuget/test/v3/index.json in LINQPad (F4 > NuGet > Settings > Package sources).
	using HttpClient http = new();
	byte[] jpeg = await http.GetByteArrayAsync("https://raw.githubusercontent.com/sdcb/SimdPaddleOCR/main/test/assets/v3/unwarp.jpg");
	using PixelBuffer photo = ImageCodecs.Decode(jpeg, PixelFormat.Bgr24, new DecodeOptions { ApplyOrientation = true });
	using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default);

	// UVDoc flattens a curved / creased / skewed page photo; the output has the same size and pixel format.
	using PaddleOcrDocumentUnwarper unwarper = new(DocumentUnwarpingModel.OpenRead());
	byte[] flat = unwarper.Unwarp(photo.Pixels, photo.Width, photo.Height, photo.Stride);

	using MemoryStream before = new(), after = new();
	ImageCodecs.Encode(photo.Pixels, photo.Width, photo.Height, PixelFormat.Bgr24, ImageFormat.Jpeg, before, photo.Stride);
	ImageCodecs.Encode(flat, photo.Width, photo.Height, PixelFormat.Bgr24, ImageFormat.Jpeg, after);
	Util.HorizontalRun(true, Util.Image(before.ToArray(), Util.ScaleMode.ResizeTo(500)), Util.Image(after.ToArray(), Util.ScaleMode.ResizeTo(500))).Dump("Before / after");

	Console.WriteLine(ocr.Run(flat, photo.Width, photo.Height).Text);
}
