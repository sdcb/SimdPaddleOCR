"""Reference ("golden") outputs for the 3.0 models, produced by PaddleX itself.

Runs the official PaddleX 3.7.2 predictors with engine="onnxruntime" on the exact ONNX files the
Sdcb.SimdPaddleOCR.Models.* packages embed (../SimdPaddleOCR.Models/models/<name>), on the images in
test/assets/v3 (build/create-v3-test-images.ps1). For every model it records

  * a summary of the preprocessed input tensor (shape, sum, 256 seeded sample positions),
  * the raw ONNX Runtime outputs the predictor received (small ones verbatim, large ones as
    gzip'ed binaries next to the JSON), and
  * PaddleX's final, post-processed result.

The C# unit tests replay the raw outputs through the C# post-processing and compare with the final
results; the CLI smoke compares the whole C# pipeline (SimdOnnx inference included) with them.

Setup (any folder outside the repo; do not run from inside test/assets):
  python -m venv pxenv
  pxenv/Scripts/python -m pip install "paddlex[ocr]==3.7.2" onnxruntime==1.21.0
  PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True pxenv/Scripts/python build/create-v3-goldens.py \
      [--models ../SimdPaddleOCR.Models/models]

The table-recognition merge and the seal-recognition text use PP-OCRv5_mobile_det / _rec from
https://huggingface.co/PaddlePaddle/<name>_onnx (downloaded to the Hugging Face cache) as the OCR.
"""
import argparse
import copy
import gzip
import json
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

from huggingface_hub import snapshot_download  # noqa: E402
from paddlex import create_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "test" / "assets" / "v3"
OUT = ASSETS / "goldens"

V5_LANGS = {
    "korean": "korean_PP-OCRv5_mobile_rec",
    "eslav": "eslav_PP-OCRv5_mobile_rec",
    "cyrillic": "cyrillic_PP-OCRv5_mobile_rec",
    "arabic": "arabic_PP-OCRv5_mobile_rec",
    "th": "th_PP-OCRv5_mobile_rec",
    "el": "el_PP-OCRv5_mobile_rec",
    "devanagari": "devanagari_PP-OCRv5_mobile_rec",
    "ta": "ta_PP-OCRv5_mobile_rec",
    "te": "te_PP-OCRv5_mobile_rec",
    "latin": "latin_PP-OCRv5_mobile_rec",
    "en": "en_PP-OCRv5_mobile_rec",
}


class Capture:
    """Wraps a PaddleX runner and keeps the last inputs / outputs."""

    def __init__(self, runner):
        self.runner = runner
        self.calls = []

    def __call__(self, *args, **kwargs):
        out = self.runner(*args, **kwargs)
        inputs = list(args) + list(kwargs.values())
        if len(inputs) == 1 and isinstance(inputs[0], (list, tuple)):
            inputs = list(inputs[0])
        self.calls.append(([np.array(i) for i in inputs], [np.array(o) for o in out]))
        return out

    def __getattr__(self, name):
        return getattr(self.runner, name)


def model(name, model_dir):
    m = create_model(name, model_dir=str(model_dir), engine="onnxruntime")
    cap = Capture(m._predictor.runner)
    m._predictor.runner = cap
    return m, cap


def summary(t, samples=256):
    """Shape, sum and seeded samples of a float tensor (flat C order)."""
    t = np.asarray(t, dtype=np.float32)
    flat = t.reshape(-1)
    rng = np.random.RandomState(0)
    idx = np.sort(rng.choice(flat.size, size=min(samples, flat.size), replace=False))
    return {
        "shape": list(t.shape),
        "sum": float(flat.astype(np.float64).sum()),
        "absSum": float(np.abs(flat.astype(np.float64)).sum()),
        "samples": [[int(i), float(flat[i])] for i in idx],
    }


def write_bin(name, arrays):
    """gzip'ed little-endian blob: for each array, int32 rank, int32 dims..., int32 dtype
    (0 = float32, 1 = uint8, 2 = float16), then the raw data."""
    path = OUT / name
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as f:
        f.write(struct.pack("<i", len(arrays)))
        for a in arrays:
            a = np.ascontiguousarray(a)
            code = {np.float32: 0, np.uint8: 1, np.float16: 2}[a.dtype.type]
            f.write(struct.pack("<i", a.ndim))
            f.write(struct.pack(f"<{a.ndim}i", *a.shape))
            f.write(struct.pack("<i", code))
            f.write(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
    return name


def dump(name, obj):
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
        f.write("\n")
    print("wrote", OUT / name)


def tolist(x):
    return np.asarray(x).tolist()


def table_cls(models):
    m, cap = model("PP-LCNet_x1_0_table_cls", models / "PP-LCNet_x1_0_table_cls")
    res = []
    for img in ["table-wired.jpg", "table-wireless.png"]:
        cap.calls.clear()
        r = next(iter(m.predict(str(ASSETS / img))))
        (x,), (y,) = cap.calls[0][0], cap.calls[0][1]
        res.append({
            "image": img,
            "input": summary(x),
            "output": tolist(y),
            "label": list(np.ravel(r["label_names"]))[0],
            "classId": int(np.ravel(r["class_ids"])[0]),
            "score": float(np.ravel(r["scores"])[0]),
        })
    dump("table-cls.json", {"model": "PP-LCNet_x1_0_table_cls", "labels": ["wired_table", "wireless_table"], "results": res})


def layout(models):
    m, cap = model("PP-DocLayoutV3", models / "PP-DocLayoutV3")
    img = "layout.jpg"
    r = next(iter(m.predict(str(ASSETS / img))))
    inputs, outputs = cap.calls[0]
    im_shape, image, scale_factor = inputs
    boxes, nums, masks = outputs
    keep = np.where(boxes[:, 1] > 0.3)[0]
    write_bin("layout-raw.bin.gz", [boxes.astype(np.float32), keep.astype(np.float32),
                                    masks[keep].astype(np.uint8)])
    found = []
    for b in r["boxes"]:
        found.append({
            "label": b["label"], "classId": int(b["cls_id"]), "score": float(b["score"]),
            "box": [int(v) for v in b["coordinate"]],
            "order": None if b["order"] is None else int(b["order"]),
            "polygon": np.asarray(b["polygon_points"], dtype=np.float64).round(3).tolist(),
        })
    src = cv2.imread(str(ASSETS / img))
    dump("layout.json", {
        "model": "PP-DocLayoutV3", "image": img, "imageSize": [src.shape[1], src.shape[0]],
        "imShape": tolist(im_shape), "scaleFactor": tolist(scale_factor),
        "input": summary(image), "maskDtype": str(masks.dtype),
        "rawBoxesFile": "layout-raw.bin.gz", "boxCount": int(nums[0]),
        "regions": found,
    })


def layout_v4(models):
    """PP-DocLayoutV4 needs PaddleX 3.8 (run `create-v3-goldens.py layout_v4` in a 3.8 environment)."""
    import paddlex
    if tuple(int(v) for v in paddlex.__version__.split(".")[:2]) < (3, 8):
        raise SystemExit(f"layout_v4 needs paddlex>=3.8, this is {paddlex.__version__}")
    from paddlex.inference.pipelines.components import CropByBoxes
    from paddlex.inference.pipelines.components.common.page_rectify import plan_page_correction
    m, cap = model("PP-DocLayoutV4", models / "PP-DocLayoutV4")
    # a quarter-turned page (exercises the lossless rotation of the page correction)
    rot = ASSETS / "layout-rot90.jpg"
    if not rot.exists():
        cv2.imwrite(str(rot), np.ascontiguousarray(np.rot90(cv2.imread(str(ASSETS / "layout.jpg")))),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    pages = []
    for i, img in enumerate(["layout.jpg", "unwarp.jpg", "layout-rot90.jpg"]):
        cap.calls.clear()
        r = next(iter(m.predict(str(ASSETS / img))))
        inputs, outputs = cap.calls[0]
        im_shape, image, scale_factor = inputs
        boxes, nums, qi, rel, roor, warp = outputs
        # rows PaddleX could keep (score > 0.3 covers any threshold the tests use) and the relation
        # logits between their queries
        keep = np.where(boxes[:, 1] > 0.3)[0]
        q = np.unique(qi[0, keep].astype(np.int64))
        raw = f"layout-v4-raw-{i}.bin.gz"
        write_bin(raw, [boxes[keep].astype(np.float32), keep.astype(np.float32), qi[0, keep].astype(np.float32),
                        q.astype(np.float32), rel[0][np.ix_(q, q)].astype(np.float32),
                        roor[0][np.ix_(q, q)].astype(np.float32)])
        found = []
        for b in r["boxes"]:
            found.append({
                "label": b["label"], "classId": int(b["cls_id"]), "score": float(b["score"]),
                "box": [int(v) for v in b["coordinate"]],
                "order": None if b["order"] is None else int(b["order"]),
                "quad": np.asarray(b["quad"], dtype=np.float64).round(3).tolist(),
            })
        src = cv2.imread(str(ASSETS / img))
        # PaddleOCR-VL's region crops with the page correction on (use_layout_deform, default gates)
        correction = plan_page_correction(src.shape, r["warp_params"])
        kwargs = {} if correction is None else (
            {"page_homography": correction.homography} if correction.homography is not None
            else {"rot90_k": correction.rot90_k})
        crops = CropByBoxes()(src, r["boxes"], "auto", **kwargs)
        assert len(crops) == len(r["boxes"])
        crops_file = f"layout-v4-crops-{i}.bin.gz"
        write_bin(crops_file, [np.ascontiguousarray(c["img"]).astype(np.uint8) for c in crops])
        corr = {"kind": "none"} if correction is None else (
            {"kind": "homography", "homography": correction.homography.tolist()} if correction.homography is not None
            else {"kind": "rot90", "rot90k": int(correction.rot90_k)})
        pages.append({
            "image": img, "imageSize": [src.shape[1], src.shape[0]],
            "imShape": tolist(im_shape), "scaleFactor": tolist(scale_factor),
            "input": summary(image), "rawFile": raw, "boxCount": int(nums[0]),
            "warp": [float(v) for v in np.asarray(warp).reshape(-1)],
            "resultWarp": [float(v) for v in r["warp_params"]],
            "correction": corr, "cropsFile": crops_file,
            "regions": found,
        })
        print(img, len(found), "regions, warp", pages[-1]["warp"], "correction", corr["kind"])
    dump("layout-v4.json", {"model": "PP-DocLayoutV4", "paddlex": paddlex.__version__, "pages": pages})


def ocr_models():
    det = snapshot_download("PaddlePaddle/PP-OCRv5_mobile_det_onnx")
    rec = snapshot_download("PaddlePaddle/PP-OCRv5_mobile_rec_onnx")
    return (create_model("PP-OCRv5_mobile_det", model_dir=det, engine="onnxruntime"),
            create_model("PP-OCRv5_mobile_rec", model_dir=rec, engine="onnxruntime"))


def table_structure(models, ocr):
    from paddlex.inference.pipelines.table_recognition.table_recognition_post_processing import (
        get_html_result, match_table_and_ocr)
    from paddlex.inference.pipelines.components.common.crop_image_regions import CropByPolys

    m, cap = model("SLANet_plus", models / "SLANet_plus")
    det, rec = ocr
    res = []
    for i, img in enumerate(["table-wired.jpg", "table-wireless.png"]):
        cap.calls.clear()
        r = next(iter(m.predict(str(ASSETS / img))))
        (x,), outs = cap.calls[0]
        loc, prob = outs[0], outs[1]
        raw = write_bin(f"table-structure-{i}.bin.gz", [loc.astype(np.float32), prob.astype(np.float32)])
        # Table recognition (PaddleX table_recognition v1, the table being the whole image):
        # OCR lines -> rec_boxes (axis-aligned) -> match_table_and_ocr -> get_html_result.
        src = cv2.imread(str(ASSETS / img))
        d = next(iter(det.predict(src)))
        polys = [np.asarray(p) for p in d["dt_polys"]]
        crops = CropByPolys("quad")(src, polys)
        texts = [next(iter(rec.predict(c)))["rec_text"] for c in crops]
        rec_boxes = [[int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())] for p in polys]
        cells = np.asarray(r["bbox"], dtype=np.float64).reshape(-1, 4, 2)
        cell_boxes = np.concatenate([cells.min(axis=1), cells.max(axis=1)], axis=1)
        h, w = src.shape[:2]
        cell_boxes = np.clip(cell_boxes, 0, [w, h, w, h])
        matched = match_table_and_ocr(cell_boxes, rec_boxes)
        html = get_html_result(matched, texts, list(r["structure"]))
        res.append({
            "image": img, "imageSize": [w, h], "input": summary(x), "rawFile": raw,
            "structure": list(r["structure"]),
            "score": float(r["structure_score"]) if "structure_score" in r else None,
            "cells": [list(map(int, b)) for b in r["bbox"]],
            "ocr": [{"box": b, "text": t} for b, t in zip(rec_boxes, texts)],
            "cellBoxes": cell_boxes.tolist(),
            "matched": {str(k): v for k, v in matched.items()},
            "html": html,
        })
    import yaml
    with open(models / "SLANet_plus" / "inference.yml", encoding="utf-8") as f:
        dictionary = yaml.safe_load(f)["PostProcess"]["character_dict"]
    dump("table-structure.json", {"model": "SLANet_plus", "dictionary": dictionary,
                                   "vocabulary": list(m._predictor.postprocessors.character), "results": res})


def unwarp(models):
    m, cap = model("UVDoc", models / "UVDoc")
    img = "unwarp.jpg"
    r = next(iter(m.predict(str(ASSETS / img))))
    (x,), (y,) = cap.calls[0]
    out = np.ascontiguousarray(r["doctr_img"][:, :, ::-1])  # PaddleX returns RGB (DocTrPostProcess flips the BGR output)
    thumb = cv2.resize(out, (out.shape[1] // 4, out.shape[0] // 4), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "unwarp-quarter.png"), thumb)
    dump("unwarp.json", {
        "model": "UVDoc", "image": img, "input": summary(x), "output": summary(y),
        "imageSize": [out.shape[1], out.shape[0]],
        "channelMeans": out.reshape(-1, 3).mean(axis=0).tolist(),
        "quarterFile": "unwarp-quarter.png",
    })


def seal(models, ocr):
    from paddlex.inference.pipelines.components.common.crop_image_regions import CropByPolys

    m, cap = model("PP-OCRv4_mobile_seal_det", models / "PP-OCRv4_mobile_seal_det")
    img = "seal.png"
    r = next(iter(m.predict(str(ASSETS / img))))
    (x, *_), (y,) = cap.calls[0]
    write_bin("seal-map.bin.gz", [y.astype(np.float16)])
    src = cv2.imread(str(ASSETS / img))
    polys = [np.asarray(p) for p in r["dt_polys"]]
    crops = CropByPolys("poly")(src, copy.deepcopy(polys))
    _, rec = ocr
    lines = []
    for p, s, c in zip(polys, r["dt_scores"], crops):
        t = next(iter(rec.predict(c)))
        lines.append({"polygon": p.tolist(), "score": float(s), "cropSize": [c.shape[1], c.shape[0]],
                      "text": t["rec_text"], "textScore": float(t["rec_score"])})
    dump("seal.json", {
        "model": "PP-OCRv4_mobile_seal_det", "image": img, "imageSize": [src.shape[1], src.shape[0]],
        "input": summary(x), "mapFile": "seal-map.bin.gz", "mapShape": list(y.shape),
        "lines": lines,
    })


def rec_v5(models):
    res = []
    for lang, name in V5_LANGS.items():
        m, cap = model(name, models / name)
        img = f"rec/{lang}.png"
        r = next(iter(m.predict(str(ASSETS / img))))
        (x,), (y,) = cap.calls[0]
        ids = y[0].argmax(axis=-1)
        probs = y[0].max(axis=-1)
        chars = m._predictor.post_op.character
        used = sorted(set(int(i) for i in ids))
        res.append({
            "lang": lang, "model": name, "image": img,
            "truth": (ASSETS / f"rec/{lang}.txt").read_text(encoding="utf-8"),
            "input": summary(x), "classCount": int(y.shape[-1]),
            "ids": ids.tolist(), "probs": probs.astype(np.float64).round(6).tolist(),
            "chars": {str(i): chars[i] for i in used},
            "text": r["rec_text"], "score": float(r["rec_score"]),
        })
        print(lang, r["rec_text"])
    dump("rec-v5.json", {"results": res})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(ROOT.parent / "SimdPaddleOCR.Models" / "models"))
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    models = Path(a.models)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = set(a.only) or {"table_cls", "layout", "table", "unwarp", "seal", "rec"}
    ocr = ocr_models() if todo & {"table", "seal"} else None
    if "table_cls" in todo: table_cls(models)
    if "layout" in todo: layout(models)
    if "layout_v4" in todo: layout_v4(models)
    if "table" in todo: table_structure(models, ocr)
    if "unwarp" in todo: unwarp(models)
    if "seal" in todo: seal(models, ocr)
    if "rec" in todo: rec_v5(models)


if __name__ == "__main__":
    sys.exit(main())
