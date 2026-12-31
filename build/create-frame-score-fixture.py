"""LinearCtcScore.onnx.gz: the FusedCtcScore recognizer without its final Softmax, so the graph
output is the raw projection (test/Sdcb.SimdPaddleOCR.UnitTests/Fixtures, FrameScoresTests).

Usage: py -3.12 build/create-frame-score-fixture.py   (needs onnx)
"""
import gzip
from pathlib import Path

import onnx

fixtures = Path(__file__).resolve().parent.parent / "test" / "Sdcb.SimdPaddleOCR.UnitTests" / "Fixtures"

model = onnx.load_model_from_string(gzip.decompress((fixtures / "FusedCtcScore.onnx.gz").read_bytes()))
graph = model.graph
softmax = graph.node.pop()
assert softmax.op_type == "Softmax" and graph.node[-1].op_type == "Add"

logits = softmax.input[0]
graph.output[0].name = logits  # [n,8,1024], the same shape as the Softmax output
for i in reversed([i for i, value in enumerate(graph.value_info) if value.name == logits]):
    del graph.value_info[i]
graph.name = "linear-ctc-score"

onnx.checker.check_model(model, full_check=True)
(fixtures / "LinearCtcScore.onnx.gz").write_bytes(gzip.compress(model.SerializeToString(), mtime=0))
print("wrote LinearCtcScore.onnx.gz")
