"""Tiny stand-in models for the 3.0 entry-point unit tests (test/Sdcb.SimdPaddleOCR.UnitTests/Fixtures).

- UnwarpTiny.onnx.gz: image -> 1 - image, same size (stands in for UVDoc).
- SealTiny.onnx.gz: a DB-shaped seal detector, x [1,3,H,W] (dynamic H / W, ImageNet-normalized BGR)
  -> sigmoid(5 * R - 2) as [1,1,H,W]: red pixels light up, black ones stay near 0.
- LayoutTiny.onnx.gz: a PaddleX-shaped layout graph (im_shape [1,2], image [1,3,800,800],
  scale_factor [1,2] -> boxes [300,7], count [1], masks [300,4,4]); two constant detections, and
  both shape inputs are read (a NaN there would poison the boxes).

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


# LayoutTiny.onnx.gz: PaddleX layout input signatures, constant detections. Each shape input is read
# (scaled by zero and added), so a plan that never writes them fails instead of passing quietly.
boxes = np.zeros((300, 7), np.float32)
boxes[0] = [22, 0.9, 2, 4, 20, 30, 0.4]     # text, reading order 1
boxes[1] = [21, 0.95, 40, 4, 60, 24, 0.6]   # table (kept out of the reading order)
masks = np.zeros((300, 4, 4), np.float32)
zero = np.zeros((), np.float32)
ones_boxes = np.ones((300, 7), np.float32)
ones_masks = np.ones((300, 4, 4), np.float32)
nodes = [
    helper.make_node("ReduceSum", ["scale_factor"], ["scale_sum"]),
    helper.make_node("Mul", ["scale_sum", "zero"], ["scale_zero"]),
    helper.make_node("Mul", ["ones_boxes", "scale_zero"], ["boxes_zero"]),
    helper.make_node("Add", ["boxes", "boxes_zero"], ["boxes_out"]),
    helper.make_node("ReduceSum", ["im_shape"], ["shape_sum"]),
    helper.make_node("Mul", ["shape_sum", "zero"], ["shape_zero"]),
    helper.make_node("Mul", ["ones_masks", "shape_zero"], ["masks_zero"]),
    helper.make_node("Add", ["masks", "masks_zero"], ["masks_out"]),
    # the engine keeps a graph output only when a node produces it
    helper.make_node("Add", ["count", "shape_zero"], ["count_out"]),
]
graph = helper.make_graph(
    nodes, "layout-tiny",
    [
        helper.make_tensor_value_info("im_shape", onnx.TensorProto.FLOAT, [1, 2]),
        helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, 800, 800]),
        helper.make_tensor_value_info("scale_factor", onnx.TensorProto.FLOAT, [1, 2]),
    ],
    [
        helper.make_tensor_value_info("boxes_out", onnx.TensorProto.FLOAT, [300, 7]),
        helper.make_tensor_value_info("count_out", onnx.TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("masks_out", onnx.TensorProto.FLOAT, [300, 4, 4]),
    ],
    [
        numpy_helper.from_array(boxes, "boxes"), numpy_helper.from_array(masks, "masks"),
        numpy_helper.from_array(np.full((1,), 300.0, np.float32), "count"),
        numpy_helper.from_array(zero, "zero"),
        numpy_helper.from_array(ones_boxes, "ones_boxes"), numpy_helper.from_array(ones_masks, "ones_masks"),
    ])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model)
(fixtures / "LayoutTiny.onnx.gz").write_bytes(gzip.compress(model.SerializeToString(), mtime=0))
print("wrote LayoutTiny.onnx.gz")
