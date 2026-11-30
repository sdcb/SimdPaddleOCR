"""Tiny stand-in models for the 3.0 entry-point unit tests (test/Sdcb.SimdPaddleOCR.UnitTests/Fixtures).

- UnwarpTiny.onnx.gz: image -> 1 - image, same size (stands in for UVDoc).
- SealTiny.onnx.gz: a DB-shaped seal detector, x [1,3,H,W] (dynamic H / W, ImageNet-normalized BGR)
  -> sigmoid(5 * R - 2) as [1,1,H,W]: red pixels light up, black ones stay near 0.

Usage: py -3.12 build/create-v3-unit-fixtures.py   (needs onnx + numpy)
"""
import gzip
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

fixtures = Path(__file__).resolve().parent.parent / "test" / "Sdcb.SimdPaddleOCR.UnitTests" / "Fixtures"

w = np.zeros((1, 3, 1, 1), np.float32)
w[0, 2, 0, 0] = 5  # channel 2 is R (the seal preprocessing writes B, G, R)
nodes = [
    helper.make_node("Conv", ["x", "w", "b"], ["logits"], kernel_shape=[1, 1]),
    helper.make_node("Sigmoid", ["logits"], ["y"]),
]
graph = helper.make_graph(
    nodes, "seal-tiny",
    [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, "h", "w"])],
    [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 1, "h", "w"])],
    [numpy_helper.from_array(w, "w"), numpy_helper.from_array(np.array([-2], np.float32), "b")])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model)
(fixtures / "SealTiny.onnx.gz").write_bytes(gzip.compress(model.SerializeToString(), mtime=0))

# UnwarpTiny.onnx.gz: an "unwarper" that inverts the image, image [1,3,H,W] -> 1 - image (same size)
graph = helper.make_graph(
    [helper.make_node("Sub", ["one", "image"], ["y"])], "unwarp-tiny",
    [helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, "h", "w"])],
    [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3, "h", "w"])],
    [numpy_helper.from_array(np.ones((1,), np.float32), "one")])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model)
(fixtures / "UnwarpTiny.onnx.gz").write_bytes(gzip.compress(model.SerializeToString(), mtime=0))
