using OpenCvSharp;
using Ocr.Compare;
using Sdcb.OpenVINO;
using Sdcb.OpenVINO.PaddleOCR;
using Sdcb.OpenVINO.PaddleOCR.Models;
using Sdcb.OpenVINO.PaddleOCR.Models.Online;

return Harness.Run("OpenVINO.NET", args, (o, info) =>
{
    OnlineFullModels online = o.Model switch
    {
        "tiny" => OnlineFullModels.ChineseV6Tiny,
        "small" => OnlineFullModels.ChineseV6Small,
        "medium" => OnlineFullModels.ChineseV6Medium,
        _ => throw new ArgumentException($"unknown model {o.Model}"),
    };
    string device = o.Device switch
    {
        "cpu" => "CPU",
        "gpu" => "GPU",   // Intel GPUs only
        _ => throw new ArgumentException($"unknown device {o.Device}"),
    };
    // not timed: download (cached under %AppData%\paddleocr-models)
    FullOcrModel model = online.DownloadAsync().GetAwaiter().GetResult();
    info["package"] = "Sdcb.OpenVINO.PaddleOCR " + typeof(PaddleOcrAll).Assembly.GetName().Version
        + ", OpenVINO runtime " + OVCore.Version;
    info["models"] = "PP-OCRv6 " + o.Model + " (ONNX, PaddleX) + " + model.ClassificationModel?.GetType().Name;
    return () => new OpenVinoAdapter(new PaddleOcrAll(model, new DeviceOptions(device))
    {
        // the dataset has upside-down lines; off by default
        Enable180Classification = true,
    });
});

sealed class OpenVinoAdapter(PaddleOcrAll ocr) : IOcrAdapter
{
    public object Decode(byte[] file) => Cv2.ImDecode(file, ImreadModes.Color);
    public string[] Run(object image) => ocr.Run((Mat)image).Regions.Select(r => r.Text).ToArray();
    public void Release(object image) => ((Mat)image).Dispose();
    public void Dispose() => ocr.Dispose();
}
