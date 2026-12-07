# 3.0 model test assets

Small inputs for the 3.0 models (sdcb/SimdPaddleOCR#43–#48) and PaddleX reference outputs.

| File | Model | Source |
| --- | --- | --- |
| `layout.jpg` | PP-DocLayoutV3, PP-DocLayoutV4 | PaddleX demo `layout.jpg` (JPEG q85) |
| `table-wired.jpg` | PP-LCNet_x1_0_table_cls, SLANet_plus | PaddleX demo `table_recognition.jpg` |
| `table-wireless.png` | PP-LCNet_x1_0_table_cls, SLANet_plus | rendered (borderless table) |
| `seal.png` | PP-OCRv4_mobile_seal_det | PaddleX demo `seal_text_det.png` |
| `unwarp.jpg` | UVDoc, PP-DocLayoutV4 (a skewed photo: quads, deformation) | PaddleX demo `doc_test.jpg` |
| `layout-rot90.jpg` | PP-DocLayoutV4 (a quarter-turned page: lossless crop rotation) | `layout.jpg` turned with `np.rot90` (JPEG q85), made by `create-v3-goldens.py` |
| `rec/<lang>.png` + `.txt` | `<lang>_PP-OCRv5_mobile_rec` | rendered single line + its text |

Regenerate:

```powershell
pwsh -NoProfile -File build/create-v3-test-images.ps1      # images (Windows, GDI shaping)
pxenv/Scripts/python build/create-v3-goldens.py            # goldens/, see the script header
px38env/Scripts/python build/create-v3-goldens.py layout_v4  # layout-v4*: needs paddlex 3.8
```

`goldens/*.json` hold, per model, a summary of PaddleX's preprocessed input tensor (shape, sums,
256 seeded samples), the raw ONNX Runtime outputs (verbatim, or in `*.bin.gz`) and PaddleX's final
result. `goldens/unwarp-quarter.png` is the UVDoc output at quarter size, BGR (PaddleX's
`doctr_img` is RGB). The table / seal text comes from PP-OCRv5_mobile det + rec.
`goldens/layout-v4-crops-*.bin.gz` are PaddleOCR-VL's region crops (`plan_page_correction` +
`CropByBoxes` with the page correction on), uint8 BGR, one blob per region.
