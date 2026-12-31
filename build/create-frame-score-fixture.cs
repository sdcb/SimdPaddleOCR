// LinearCtcScore.onnx.gz: the FusedCtcScore recognizer without its final Softmax, so the graph
// output is the raw projection (test/Sdcb.SimdPaddleOCR.UnitTests/Fixtures, FrameScoresTests).
//
// Usage: dotnet build/create-frame-score-fixture.cs
#:project ../external/SimdOnnx/tools/ToolKit/ToolKit.csproj
using Onnx;
using Sdcb.SimdOnnx.Tools;

string fixtures = Path.Combine(Script.Root, "test", "Sdcb.SimdPaddleOCR.UnitTests", "Fixtures");
ModelProto model = OnnxFile.Parse(OnnxFile.ReadGzip(Path.Combine(fixtures, "FusedCtcScore.onnx.gz")));
GraphProto graph = model.Graph;
NodeProto softmax = graph.Node[^1];
graph.Node.RemoveAt(graph.Node.Count - 1);
if (softmax.OpType != "Softmax" || graph.Node[^1].OpType != "Add") throw new InvalidDataException("FusedCtcScore no longer ends in Add -> Softmax.");

string logits = softmax.Input[0];
graph.Output[0].Name = logits;   // [n,8,1024], the same shape as the Softmax output
foreach (ValueInfoProto value in graph.ValueInfo.Where(v => v.Name == logits).ToArray()) graph.ValueInfo.Remove(value);
graph.Name = "linear-ctc-score";
OnnxFile.WriteFixture(model, Path.Combine(fixtures, "LinearCtcScore.onnx.gz"));
