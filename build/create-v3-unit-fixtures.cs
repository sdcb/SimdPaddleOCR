// Tiny stand-in models for the 3.0 entry-point unit tests (test/Sdcb.SimdPaddleOCR.UnitTests/Fixtures).
//
// - UnwarpTiny.onnx.gz: image -> 1 - image, same size (stands in for UVDoc).
// - SealTiny.onnx.gz: a DB-shaped seal detector, x [1,3,H,W] (dynamic H / W, ImageNet-normalized BGR)
//   -> sigmoid(5 * R - 2) as [1,1,H,W]: red pixels light up, black ones stay near 0.
// - LayoutTiny.onnx.gz: a PaddleX-shaped layout graph (im_shape [1,2], image [1,3,800,800],
//   scale_factor [1,2] -> boxes [300,7], count [1], masks [300,4,4]); two constant detections, and
//   both shape inputs are read (a NaN there would poison the boxes).
//
// Usage: dotnet build/create-v3-unit-fixtures.cs
#:project ../external/SimdOnnx/tools/ToolKit/ToolKit.csproj
using Sdcb.SimdOnnx.Tools;
using static Sdcb.SimdOnnx.Tools.OnnxFile;

string fixtures = Path.Combine(Script.Root, "test", "Sdcb.SimdPaddleOCR.UnitTests", "Fixtures");

WriteFixture(Model(Graph("seal-tiny",
    [
        Node("Conv", ["x", "w", "b"], ["logits"], ("kernel_shape", new long[] { 1, 1 })),
        Node("Sigmoid", ["logits"], ["y"]),
    ],
    [FloatValue("x", [1, 3, "h", "w"])],
    [FloatValue("y", [1, 1, "h", "w"])],
    Tensor("w", [0f, 0, 5], 1, 3, 1, 1),   // channel 2 is R (the seal preprocessing writes B, G, R)
    Tensor("b", [-2f], 1))), Path.Combine(fixtures, "SealTiny.onnx.gz"));

// an "unwarper" that inverts the image, image [1,3,H,W] -> 1 - image (same size)
WriteFixture(Model(Graph("unwarp-tiny",
    [Node("Sub", ["one", "image"], ["y"])],
    [FloatValue("image", [1, 3, "h", "w"])],
    [FloatValue("y", [1, 3, "h", "w"])],
    Tensor("one", [1f], 1))), Path.Combine(fixtures, "UnwarpTiny.onnx.gz"));

// PaddleX layout input signatures, constant detections. Each shape input is read (scaled by zero and
// added), so a plan that never writes them fails instead of passing quietly.
float[] boxes = new float[300 * 7];
new[] { 22, 0.9f, 2, 4, 20, 30, 0.4f }.CopyTo(boxes, 0);     // text, reading order 1
new[] { 21, 0.95f, 40, 4, 60, 24, 0.6f }.CopyTo(boxes, 7);   // table (kept out of the reading order)
WriteFixture(Model(Graph("layout-tiny",
    [
        Node("ReduceSum", ["scale_factor"], ["scale_sum"]),
        Node("Mul", ["scale_sum", "zero"], ["scale_zero"]),
        Node("Mul", ["ones_boxes", "scale_zero"], ["boxes_zero"]),
        Node("Add", ["boxes", "boxes_zero"], ["boxes_out"]),
        Node("ReduceSum", ["im_shape"], ["shape_sum"]),
        Node("Mul", ["shape_sum", "zero"], ["shape_zero"]),
        Node("Mul", ["ones_masks", "shape_zero"], ["masks_zero"]),
        Node("Add", ["masks", "masks_zero"], ["masks_out"]),
        // the engine keeps a graph output only when a node produces it
        Node("Add", ["count", "shape_zero"], ["count_out"]),
    ],
    [FloatValue("im_shape", [1, 2]), FloatValue("image", [1, 3, 800, 800]), FloatValue("scale_factor", [1, 2])],
    [FloatValue("boxes_out", [300, 7]), FloatValue("count_out", [1]), FloatValue("masks_out", [300, 4, 4])],
    Tensor("boxes", boxes, 300, 7), Tensor("masks", new float[300 * 16], 300, 4, 4),
    Tensor("count", [300f], 1),
    Tensor("zero", [0f]),
    Tensor("ones_boxes", Ones(300 * 7), 300, 7), Tensor("ones_masks", Ones(300 * 16), 300, 4, 4))),
    Path.Combine(fixtures, "LayoutTiny.onnx.gz"));

static float[] Ones(int count)
{
    float[] values = new float[count];
    Array.Fill(values, 1f);
    return values;
}
