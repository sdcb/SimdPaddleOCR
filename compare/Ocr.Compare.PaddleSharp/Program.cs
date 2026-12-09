using System.Reflection;
using Sdcb.PaddleOCR.Models.Details;
using OpenCvSharp;
using Ocr.Compare;
using Sdcb.PaddleInference;
using Sdcb.PaddleOCR;
using Sdcb.PaddleOCR.Models;
using Sdcb.PaddleOCR.Models.Online;

return Harness.Run("PaddleSharp", args, (o, info) =>
{
    OnlineFullModels online = o.Model switch
    {
        "mobile" => OnlineFullModels.ChineseV5,
        "server" => OnlineFullModels.ChineseServerV5,
        _ => throw new ArgumentException($"unknown model {o.Model} (PaddleSharp has PP-OCRv5 mobile / server)"),
    };
    // cpuMathThreadCount 0 leaves Paddle's default of one thread; the other libraries use every core by default
    int threads = int.TryParse(Environment.GetEnvironmentVariable("PS_THREADS"), out int t) ? t : Environment.ProcessorCount;
    info["cpuMathThreads"] = threads;
    (Action<PaddleConfig> det, Action<PaddleConfig> rec) = o.Device switch
    {
        "mkldnn" => (PaddleDevice.Mkldnn(cpuMathThreadCount: threads), PaddleDevice.Mkldnn(cpuMathThreadCount: threads)),
        "blas" => (PaddleDevice.Blas(cpuMathThreadCount: threads), PaddleDevice.Blas(cpuMathThreadCount: threads)),
        "cuda" => (PaddleDevice.Gpu(), PaddleDevice.Gpu()),
        _ => throw new ArgumentException($"unknown device {o.Device}"),
    };
    // not timed: download (cached under %AppData%\paddleocr-models)
    FullOcrModel model = online.DownloadAsync().GetAwaiter().GetResult();
#if PADDLE_CUDA
    const string runtime = "Sdcb.PaddleInference.runtime.win64.cu118_cudnn89_sm86 3.3.1.70";
#else
    const string runtime = "Sdcb.PaddleInference.runtime.win64.mkl 3.3.1.70";
#endif
    string version = typeof(PaddleOcrAll).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion.Split('+')[0];
    info["package"] = "Sdcb.PaddleOCR " + version + ", " + runtime;
    info["models"] = "PP-OCRv5 " + o.Model + " (Paddle) + " + (model.ClassificationModel as FileClassificationModel)?.DirectoryPath.Split('\\', '/').Last();
    return () => new PaddleSharpAdapter(new PaddleOcrAll(model, det, det, rec)
    {
        // the dataset has upside-down lines; off by default
        Enable180Classification = true,
    });
});

sealed class PaddleSharpAdapter(PaddleOcrAll ocr) : IOcrAdapter
{
    public object Decode(byte[] file) => Cv2.ImDecode(file, ImreadModes.Color);
    public string[] Run(object image) => ocr.Run((Mat)image).Regions.Select(r => r.Text).ToArray();
    public void Release(object image) => ((Mat)image).Dispose();
    public void Dispose() => ocr.Dispose();
}

