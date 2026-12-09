# Third-party notices

The source code written for this repository is released under the Apache
License, Version 2.0. The following files and assets are supplied under their
respective upstream terms.

## PP-OCRv6 and text-line orientation model assets

The ONNX model files and dictionaries in `models/` are derived from the
PaddleOCR/PP-OCR model distribution. The upstream model metadata identifies
these assets as Apache-2.0. The Apache License 2.0 text is included in the
repository root as [`LICENSE`](LICENSE).

Upstream attribution: Copyright (c) 2016 PaddlePaddle Authors. All Rights
Reserved.

Sources:

- <https://github.com/PaddlePaddle/PaddleOCR>
- <https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx>
- <https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx>
- <https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx>
- <https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx>
- <https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx>
- <https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx>
- <https://huggingface.co/PaddlePaddle/PP-LCNet_x0_25_textline_ori_onnx>

The model files are distributed for use with this project and remain subject
to the upstream model terms. PaddleOCR and PP-OCR are trademarks of their
respective owners; this project is not endorsed by or affiliated with them.

## 3.0 model packages

The tests and `examples/SimdPaddleOCR.Server` reference the `Sdcb.SimdPaddleOCR.Models.*` 3.0
packages built in <https://github.com/sdcb/SimdPaddleOCR.Models>. They embed PaddlePaddle models, marked
Apache-2.0 upstream (Copyright (c) PaddlePaddle Authors), with their official `inference.yml` and
dictionaries:

- `PP-DocLayoutV3`, `PP-DocLayoutV4`, `PP-LCNet_x1_0_table_cls`, `SLANet_plus`, `UVDoc`, and the PP-OCRv5 mobile recognition
  models `korean`, `eslav`, `cyrillic`, `arabic`, `th`, `el`, `devanagari`, `ta`, `te`, `latin` and `en`:
  official ONNX exports, byte for byte, from `https://huggingface.co/PaddlePaddle/<model>_onnx`.
- `PP-OCRv4_mobile_seal_det`: no official ONNX exists; converted with paddle2onnx from
  <https://huggingface.co/PaddlePaddle/PP-OCRv4_mobile_seal_det>.

Each package's `manifest.json` records the source repository, pinned revision and sha256.

## Ported pre- and post-processing

The 3.0 entry points reimplement in C# the pre- and post-processing of PaddleX
(<https://github.com/PaddlePaddle/PaddleX>, Apache-2.0): layout post-processing, `TableLabelDecode` and the
table / OCR cell matching, seal `DBPostProcess` (polygon mode) and `AutoRectifier`, and UVDoc output
conversion. `src/Sdcb.SimdPaddleOCR/Geometry/Contours.cs` and `Kernels/ResizeCubic.cs` are C# ports of the parts
of OpenCV that this post-processing relies on (`findContours`, `approxPolyDP`, `minAreaRect`, `INTER_CUBIC`
resize; <https://github.com/opencv/opencv>, Apache-2.0 since 4.5.0). `PaddleOcrBidi` reproduces what PaddleX gets
from python-bidi's `get_display` with its own compact implementation of the Unicode Bidirectional Algorithm
(UAX #9).

## 3.0 model test images

`test/assets/v3/layout.jpg`, `table-wired.jpg`, `seal.png` and `unwarp.jpg` are PaddleX demo
images (`layout.jpg`, `table_recognition.jpg`, `seal_text_det.png`, `doc_test.jpg` from
<https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/>, used in the Apache-2.0
PaddleX / PaddleOCR documentation); `layout.jpg` is re-encoded. `table-wireless.png` and
`rec/*.png` are rendered by `build/create-v3-test-images.ps1` with stock Windows fonts.
`test/assets/v3/goldens/` holds outputs of PaddleX 3.7.2 (3.8.0 for `layout-v4*`; Apache-2.0) run on the official
PaddlePaddle ONNX models (`build/create-v3-goldens.py`).

## Example dependencies

The example projects use third-party NuGet packages. They retain their own
licenses and notices, including Avalonia (MIT), SkiaSharp (MIT), OpenCvSharp5
(Apache-2.0), and Sdcb.SimdCodecs (MIT). Consult
the corresponding package distributions before redistributing an example
application.

The web app of `examples/SimdPaddleOCR.Server` (and so the `sdcb/simdpaddleocr` image) bundles these npm
packages under their own licenses: Vue, vue-router, Pinia, vue-i18n, Reka UI, VueUse, fflate and
markdown-it (MIT), Lucide and idb (ISC), highlight.js (BSD-3-Clause), DOMPurify (MPL-2.0 or Apache-2.0),
and the Inter and JetBrains Mono fonts (SIL Open Font License 1.1, via Fontsource). The exact versions
are in `examples/SimdPaddleOCR.Server/web/package-lock.json`.
