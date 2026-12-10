using Ocr.Compare;
#if NET
using Sdcb.SimdCodecs;
using Sdcb.SimdCodecs.Abstractions;
#endif
using Sdcb.SimdPaddleOCR;
using Sdcb.SimdPaddleOCR.ModelProvider;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Medium;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Small;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny;

return Harness.Run("SimdPaddleOCR", args, (o, info) =>
{
    PaddleOcrModelBundle bundle = o.Model switch
    {
        "tiny" => ChineseV6TinyModels.Default,
        "small" => ChineseV6SmallModels.Default,
        "medium" => ChineseV6MediumModels.Default,
        _ => throw new ArgumentException($"unknown model {o.Model}"),
    };
    OcrBackend backend = o.Device switch
    {
        "cpu" => OcrBackend.Cpu,
        "vulkan" => OcrBackend.Vulkan,
        _ => throw new ArgumentException($"unknown device {o.Device}"),
    };
    info["package"] = "Sdcb.SimdPaddleOCR " + typeof(PaddleOcrAll).Assembly.GetName().Version;
    info["models"] = "PP-OCRv6 " + o.Model + " + PP-LCNet_x0_25_textline_ori";
    // library defaults, except the backend: Auto would pick the GPU for the CPU runs
    var options = new PaddleOcrOptions
    {
        Detector = new() { Backend = backend },
        Classifier = new() { Backend = backend },
        Recognizer = new() { Backend = backend },
    };
    return () => new SimdAdapter(PaddleOcrAll.Load(bundle, options));
});

sealed class SimdAdapter(PaddleOcrAll ocr) : IOcrAdapter
{
#if NET
    // SimdCodecs (net10.0 only)
    public object Decode(byte[] file) => ImageCodecs.Decode(file, PixelFormat.Bgr24, new DecodeOptions { ApplyOrientation = true });

    public string[] Run(object image)
    {
        var px = (PixelBuffer)image;
        return ocr.Run(px.Pixels, px.Width, px.Height, px.Stride).Lines.Select(l => l.Text).ToArray();
    }

    public void Release(object image) => ((PixelBuffer)image).Dispose();
#else
    // .NET Framework: System.Drawing + LockBits, as in examples/SystemDrawing.WinForms
    sealed record Bgr(byte[] Pixels, int Width, int Height, int Stride);

    public object Decode(byte[] file)
    {
        using var ms = new MemoryStream(file);
        using var bmp = new System.Drawing.Bitmap(ms);
        var rect = new System.Drawing.Rectangle(0, 0, bmp.Width, bmp.Height);
        var data = bmp.LockBits(rect, System.Drawing.Imaging.ImageLockMode.ReadOnly, System.Drawing.Imaging.PixelFormat.Format24bppRgb);
        try
        {
            byte[] pixels = new byte[data.Stride * data.Height];
            System.Runtime.InteropServices.Marshal.Copy(data.Scan0, pixels, 0, pixels.Length);
            return new Bgr(pixels, bmp.Width, bmp.Height, data.Stride);
        }
        finally { bmp.UnlockBits(data); }
    }

    public string[] Run(object image)
    {
        var px = (Bgr)image;
        return ocr.Run(px.Pixels, px.Width, px.Height, px.Stride).Lines.Select(l => l.Text).ToArray();
    }

    public void Release(object image) { }
#endif

    public void Dispose() => ocr.Dispose();
}
