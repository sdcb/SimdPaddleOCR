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

## 3.0 model test images

`test/assets/v3/layout.jpg`, `table-wired.jpg`, `seal.png` and `unwarp.jpg` are PaddleX demo
images (`layout.jpg`, `table_recognition.jpg`, `seal_text_det.png`, `doc_test.jpg` from
<https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/>, used in the Apache-2.0
PaddleX / PaddleOCR documentation); `layout.jpg` is re-encoded. `table-wireless.png` and
`rec/*.png` are rendered by `build/create-v3-test-images.ps1` with stock Windows fonts.
`test/assets/v3/goldens/` holds outputs of PaddleX 3.7.2 (Apache-2.0) run on the official
PaddlePaddle ONNX models (`build/create-v3-goldens.py`).

## Example dependencies

The example projects use third-party NuGet packages. They retain their own
licenses and notices, including Avalonia (MIT), SkiaSharp (MIT), OpenCvSharp5
(Apache-2.0), and Sdcb.SimdCodecs (MIT). Consult
the corresponding package distributions before redistributing an example
application.
