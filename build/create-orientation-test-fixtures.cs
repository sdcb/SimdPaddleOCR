// Fixtures for test/Sdcb.SimdPaddleOCR.UnitTests/DocumentOrientationTests.cs.
//
// Usage: dotnet build/create-orientation-test-fixtures.cs   (Windows or Linux x64, for the OpenCV natives)
// - Assets/Orientation/preprocess.json: OpenCV golden values of the doc_ori preprocessing
//   (short side 256, center crop 224, RGB ImageNet normalization) on a 17 x 19 pattern.
// - Fixtures/DocOrientationTiny4.onnx.gz / DocOrientationTiny2.onnx.gz: tiny stand-ins for the
//   real 6.7 MB model, [1,3,224,224] -> GlobalAveragePool -> Reshape -> Gemm -> Softmax (the real
//   model's head). With the four-class weights a solid red / green / blue / black page scores class 0 / 1 / 2 / 3.
//
// Based on the fixture script of sdcb/SimdPaddleOCR#32 by hnlyf168.
#:project ../external/SimdOnnx/tools/ToolKit/ToolKit.csproj
#:package OpenCvSharp4@4.14.0.20261127
#:package OpenCvSharp4.runtime.win@4.14.0.20261127
#:package OpenCvSharp4.official.runtime.linux-x64@4.14.0.20261127
using OpenCvSharp;
using Sdcb.SimdOnnx.Tools;
using static Sdcb.SimdOnnx.Tools.OnnxFile;

string tests = Path.Combine(Script.Root, "test", "Sdcb.SimdPaddleOCR.UnitTests");

// non-square deterministic input so the crop offset after the resize is exercised
const int Width = 17, Height = 19, Crop = 224;
using var rgb = new Mat(Height, Width, MatType.CV_8UC3);
for (int i = 0; i < Width * Height; i++)
    rgb.Set(i / Width, i % Width, new Vec3b(Pattern(i * 3 + 2), Pattern(i * 3 + 1), Pattern(i * 3)));   // the pattern is BGR
double scale = 256.0 / Math.Min(Width, Height);
using var resized = new Mat();
Cv2.Resize(rgb, resized, new Size((int)Math.Round(Width * scale), (int)Math.Round(Height * scale)));
int top = (resized.Rows - Crop) / 2, left = (resized.Cols - Crop) / 2;
double[] mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
List<object> samples = [];
for (int c = 0; c < 3; c++)
    foreach (int x in new[] { 0, 1, 16, 57, 112, 173, 222, 223 })
        foreach (int y in new[] { 0, 7, 111, 222, 223 })
        {
            float value = resized.At<Vec3b>(top + y, left + x)[c] * (float)(1.0 / 255 / std[c]);
            value += (float)(-mean[c] / std[c]);
            samples.Add(new (string, object)[] { ("channel", c), ("x", x), ("y", y), ("value", value) });
        }
Script.WriteText(Path.Combine(tests, "Assets", "Orientation", "preprocess.json"), PyJson.Dump(samples, indent: 2));

foreach (int classes in new[] { 4, 2 })
{
    // channel means (R, G, B) of the normalized input -> logits; the last class rises when all are low
    float[] w = new float[3 * classes];
    for (int c = 0; c < Math.Min(3, classes); c++) w[c * classes + c] = 10;
    if (classes == 4)
        for (int c = 0; c < 3; c++) w[c * classes + 3] = -10;
    WriteFixture(Model(Graph($"doc-ori-tiny-{classes}",
        [
            Node("GlobalAveragePool", ["x"], ["pool"]),
            Node("Reshape", ["pool", "shape"], ["flat"]),
            Node("Gemm", ["flat", "w", "b"], ["logits"]),
            Node("Softmax", ["logits"], ["y"], ("axis", 1L)),
        ],
        [FloatValue("x", [1, 3, Crop, Crop])],
        [FloatValue("y", [1, classes])],
        Tensor("w", w, 3, classes), Tensor("b", new float[classes], classes), Tensor("shape", [1L, 3], 2))),
        Path.Combine(tests, "Fixtures", $"DocOrientationTiny{classes}.onnx.gz"));
}

static byte Pattern(int i) => (byte)((i * 37 + 11) % 256);
