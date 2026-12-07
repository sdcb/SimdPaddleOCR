# Docker deployment and HTTP API

[中文](../cn/docker.md) | **English**

`sdcb/simdpaddleocr` is the official container image, built from `examples/SimdCodecs.AspNetCore`:

- Pure C# with no native dependencies (`Sdcb.SimdPaddleOCR` + `Sdcb.SimdCodecs`), on the `noble-chiseled` base image.
- Ships the PP-OCRv6 Chinese `tiny` / `small` / `medium` models (with the text-line orientation CLS) and the page orientation model (`PP-LCNet_x1_0_doc_ori`), ready to use.
- Full OCR pipeline (with optional character white / black lists, page orientation correction and unwarping), and standalone detection / text-line classification / single-line recognition endpoints that share the loaded model weights.
- Extension models (loaded on first use, or ahead of time with `OCR__PreloadExtensions`): layout analysis (`PP-DocLayoutV4`), tables (`PP-LCNet_x1_0_table_cls` + `SLANet_plus` + OCR merged into HTML), document unwarping (`UVDoc`), seal text (`PP-OCRv4_mobile_seal_det`), and 11 PP-OCRv5 languages such as Korean, Cyrillic, Arabic and Thai (single lines, or full pages with v6 detection).
- `POST /api/document` parses a document in one call: orientation → unwarping → layout → per-region OCR / table / seal, returned as structured JSON in reading order.
- Multi-arch images for `linux/amd64` and `linux/arm64`.
- A web UI with five modes (OCR, document parsing, table, seal, unwarping), each with a sample image, plus a REST API and interactive Scalar OpenAPI docs.

## Quick start

```bash
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:latest
```

Then open:

- Web UI: `http://localhost:8080/`
- Interactive API docs (Scalar): `http://localhost:8080/scalar`
- OpenAPI spec: `http://localhost:8080/openapi/v1.json`
- Health check: `http://localhost:8080/health`

## Docker Compose

```yaml
services:
  ocr:
    image: sdcb/simdpaddleocr:latest
    ports:
      - "8080:8080"
    environment:
      OCR__DefaultModel: tiny
      OCR__PreloadModels: tiny
      OCR__MaxUploadBytes: 20971520
      OCR__MaxImagePixels: 40000000
      # OCR__ApiKey: your-secret-key
    restart: unless-stopped
```

## Image tags

| Tag | Meaning |
| --- | --- |
| `latest` | Latest release (updated when a release `v*` Git tag is pushed) |
| `3.0.0` / `3.0` | The release version (without pre-release suffixes) |
| `r-<run_number>` | Immutable build-number image from every `main` build or release, for pinning a build |

## Environment variables

All settings use the standard ASP.NET Core configuration keys `OCR__*`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `OCR__DefaultModel` | `tiny` | Model used when a request has no `model` (`tiny` / `small` / `medium`) |
| `OCR__PreloadModels` | empty (lazy) | Models to load at startup, comma-separated, e.g. `tiny`, `tiny,small` or `all` |
| `OCR__MaxUploadBytes` | `20971520` (20 MB) | Maximum upload size in bytes |
| `OCR__MaxImagePixels` | `40000000` (40M) | Maximum pixels per image (`width * height`) |
| `OCR__ApiKey` | empty (no auth) | When set, `/api/*` requires `X-API-Key: <key>` or `Authorization: Bearer <key>`; `/health` stays open |
| `OCR__Backend` | `Auto` | Inference backend (`Auto` / `Cpu` / `Vulkan`) |
| `OCR__LineWorkerCount` | `0` (auto) | Concurrent text-line CLS/REC workers (`0` means `min(ProcessorCount, 4)`) |
| `OCR__DetIntraOpThreads` | `0` (auto) | In-graph operator threads for detection |
| `OCR__UseDirectionClassification` | `true` | Enable 180° text-line orientation classification |
| `OCR__DefaultDocumentOrientation` | `false` | Whether `POST /api/ocr` detects and corrects page orientation when `documentOrientation` is not sent |
| `OCR__PreloadDocumentOrientation` | `false` | Load the page orientation model (`PP-LCNet_x1_0_doc_ori`) at startup |
| `OCR__PreloadExtensions` | empty (lazy) | Extension models to load at startup, comma-separated: `layout`, `table`, `unwarp`, `seal`, language codes (e.g. `korean`), or `all`. `layout` keeps about 1 GB resident |
| `OCR__DefaultLanguage` | empty (Chinese model) | PP-OCRv5 language used by `POST /api/ocr`, `/api/ocr/recognize` and `/api/document` when `language` is not sent (`korean` / `eslav` / `cyrillic` / `arabic` / `th` / `el` / `devanagari` / `ta` / `te` / `latin` / `en`) |

## HTTP API

### `GET /health`

Service status and the models currently loaded:

```json
{
  "status": "ok",
  "defaultModel": "tiny",
  "loadedModels": ["tiny"],
  "documentOrientationLoaded": false,
  "buildConfiguration": "Release",
  "loadedExtensions": ["layout", "korean"],
  "loadedLanguagePipelines": ["tiny:korean"],
  "backend": "Auto"
}
```

`loadedExtensions` lists the loaded extension models (`layout` / `table` / `unwarp` / `seal` / language codes); `loadedLanguagePipelines` lists the loaded full-page language pipelines (`model:language`); `backend` is the configured `OCR__Backend`.

### `GET /api/ocr/models`

Available models and the default:

```json
{
  "models": ["tiny", "small", "medium"],
  "default": "tiny",
  "languages": ["korean", "eslav", "cyrillic", "arabic", "th", "el", "devanagari", "ta", "te", "latin", "en"],
  "characterPresets": ["digits", "ascii"]
}
```

`languages` are the PP-OCRv5 languages accepted by the `language` field (`zh` selects the Chinese PP-OCRv6 model); `characterPresets` are the white-list presets accepted by `characterPreset`.

### `POST /api/ocr`

Upload an image as `multipart/form-data` and get the full OCR result:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Image file (JPEG / PNG / WebP / BMP / GIF / TIFF and more; EXIF orientation applied) |
| `model` | string | no | `tiny` / `small` / `medium`; defaults to `OCR__DefaultModel` |
| `characters` | boolean | no | When `true`, each line also returns per-character boxes in `characters`; default `false` |
| `documentOrientation` | boolean | no | When `true`, detects the 0°/90°/180°/270° page orientation and turns the page upright before OCR; the response has a `documentOrientation` field and boxes are mapped back to the original image. Defaults to `OCR__DefaultDocumentOrientation` (`false`) |
| `unwarp` | boolean | no | When `true`, flattens the page with UVDoc (after orientation) before OCR. Unwarped coordinates cannot be mapped back to the upload, so the response also has `processedImage` (JPEG base64) and the `lines` coordinates refer to it |
| `language` | string | no | `zh` (Chinese PP-OCRv6) or a PP-OCRv5 language code; a language code uses the v6 detection of `model` plus that language's recognizer (each `model:language` pair loads on first use). Defaults to `OCR__DefaultLanguage` (empty means `zh`) |
| `characterPreset` | string | no | White-list preset: `digits` (0-9) or `ascii` (printable ASCII); not together with `allowedCharacters` |
| `allowedCharacters` | string | no | White list: only these characters may be emitted (up to 20000 characters) |
| `blockedCharacters` | string | no | Black list: these characters are never emitted; can be combined with a white list |

See [options](options.md#character-white-list--black-list) for the filter rules and accuracy. The response `language` is the language used (`null` means Chinese PP-OCRv6).

#### curl

```bash
curl -X POST http://localhost:8080/api/ocr \
  -F "file=@sample.jpg" \
  -F "model=tiny" \
  -F "documentOrientation=true" \
  -F "characters=true"

# digits only
curl -X POST http://localhost:8080/api/ocr -F "file=@invoice.jpg" -F "characterPreset=digits"

# custom white list (use --form-string so curl does not treat @ / < as a file)
curl -X POST http://localhost:8080/api/ocr -F "file=@plate.jpg" \
  --form-string "allowedCharacters=0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"

# full-page Korean
curl -X POST http://localhost:8080/api/ocr -F "file=@korean-page.jpg" -F "language=korean"

# phone photo of a document: turn upright, then flatten
curl -X POST http://localhost:8080/api/ocr -F "file=@photo.jpg" \
  -F "documentOrientation=true" -F "unwarp=true"
```

With `OCR__ApiKey` set, add the header:

```bash
curl -X POST http://localhost:8080/api/ocr \
  -H "X-API-Key: your-secret-key" \
  -F "file=@sample.jpg"
```

### `POST /api/document`

Document parsing: after optional page orientation correction and unwarping, `PP-DocLayoutV4` splits the page into regions, each region is cropped and corrected for the page deformation (same as `PaddleOcrLayoutRectifier.Crop`), and then read by kind:

- `table`: table classification + structure + OCR merge, returned as HTML;
- `seal`: seal recognition (always with the Chinese PP-OCRv6 recognizer);
- `image`, `chart`, `header_image`, `footer_image`, `display_formula`, `inline_formula`: not read, region only;
- every other region (body text, titles, headers / footers, footnotes, ...): OCR.

The response is structured JSON only; no Markdown is generated. The first call loads the layout model (about 131 MB, about 1 GB resident), the table models and the seal detector.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Document image |
| `model` | string | no | `tiny` / `small` / `medium`, for text, table text and seals |
| `language` | string | no | Language for text regions and tables (same as `POST /api/ocr`) |
| `documentOrientation` | boolean | no | Correct the page orientation first; defaults to `OCR__DefaultDocumentOrientation` |
| `unwarp` | boolean | no | Flatten the page after orientation |
| `table` | boolean | no | `false` reads table regions as plain text; default `true` |
| `seal` | boolean | no | `false` skips seal regions; default `true` |

```bash
curl -X POST http://localhost:8080/api/document -F "file=@page.jpg" -F "documentOrientation=true"
```

```json
{
  "width": 760,
  "height": 865,
  "text": "Learning Curve\nOne of the fundamental questions …",
  "regions": [
    { "label": "paragraph_title", "kind": "text", "order": 1, "score": 0.971, "box": [33, 335, 154, 352], "polygon": [[x, y], …],
      "text": "Learning Curve", "lines": [ { "text": "Learning Curve", "score": 0.99, "box": [[x, y], …] } ] },
    { "label": "table", "kind": "table", "order": null, "score": 0.991, "box": [73, 105, 323, 300], "polygon": [[x, y], …],
      "text": "Class-count\n11\n…",
      "table": { "type": "Wireless", "typeScore": 0.80, "structureScore": 0.99, "html": "<html><body><table>…</table></body></html>", "cells": [ { "box": [x1, y1, x2, y2] }, … ] } },
    { "label": "seal", "kind": "seal", "order": 1, "score": 0.98, "box": […], "polygon": […],
      "text": "发票专用章\n天津君和缘商贸有限公司", "seal": [ { "text": "发票专用章", "score": 0.99, "detectionScore": 0.98, "polygon": [[x, y], …] } ] }
  ],
  "deformation": { "rollDegrees": -0.021, "quadrantConfidence": 1.0, "shearDegrees": -0.545, "keystoneX": -0.001, "keystoneY": 0.0 },
  "correction": { "kind": "none", "quarterTurns": 0, "homography": null },
  "model": "tiny",
  "language": null,
  "documentOrientation": { "label": 0, "orientationDegrees": 0, "score": 0.93 },
  "buildConfiguration": "Release",
  "elapsedMs": { "decode": 9.1, "orientation": 9.4, "unwarp": null, "layout": 575.4, "regions": 599.0, "total": 1225.3 }
}
```

- `regions` come in reading order (`order`) first, then the regions outside the reading order (`order` is `null`, e.g. tables, images, captions) in model output order; `text` joins the region texts in this order.
- `kind` is how the region was handled: `text`, `table`, `seal`, or `skipped` (a class that is not read, or an empty region).
- A region's `box` / `polygon` are page coordinates after processing; `lines`, `table.cells` and `seal[].polygon` inside a region are relative to that region's crop.
- When the page was rotated or unwarped, `processedImage` (JPEG base64) is returned and every coordinate refers to it.

### `POST /api/ocr/orientation`

Page orientation classification on its own (`PP-LCNet_x1_0_doc_ori`, 0° / 90° / 180° / 270°):

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Image file (EXIF orientation applied) |

```bash
curl -X POST http://localhost:8080/api/ocr/orientation \
  -F "file=@rotated.jpg"
```

Response:

```json
{
  "label": 1,
  "orientationDegrees": 90,
  "score": 0.9998,
  "width": 669,
  "height": 841,
  "buildConfiguration": "Release",
  "elapsedMs": { "decode": 3.2, "inference": 9.8, "total": 13.1 }
}
```

> `orientationDegrees` is how far the page is turned clockwise from upright. It is also the counterclockwise angle `PaddleOcrDocumentRotation.Rotate` needs to turn it upright.

### `POST /api/ocr/detect`

Text detection (DET) only, sharing the detection weights already loaded for `POST /api/ocr` (no extra memory):

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Image file |
| `model` | string | no | `tiny` / `small` / `medium`; defaults to `OCR__DefaultModel` |

```bash
curl -X POST http://localhost:8080/api/ocr/detect \
  -F "file=@sample.jpg" \
  -F "model=tiny"
```

### `POST /api/ocr/classify`

Text-line 0° / 180° orientation classification (CLS) only, on a single-line crop. It reuses the classifier weights of the loaded `PaddleOcrAll`; with `OCR__UseDirectionClassification=false` a standalone classifier is loaded on demand:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Single text-line crop |

```bash
curl -X POST http://localhost:8080/api/ocr/classify \
  -F "file=@line-crop.png"
```

### `POST /api/ocr/recognize`

Single-line text recognition (REC) only, on a single-line crop, sharing the recognition weights already loaded for `POST /api/ocr` (no extra memory):

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Single text-line crop |
| `model` | string | no | `tiny` / `small` / `medium`; defaults to `OCR__DefaultModel` |
| `characters` | boolean | no | When `true`, also returns per-character boxes in `characters`; default `false` |
| `language` | string | no | PP-OCRv5 language: `korean`, `eslav`, `cyrillic`, `arabic`, `th`, `el`, `devanagari`, `ta`, `te`, `latin`, `en`. When set, `model` is ignored and the response `model` is `v5-<language>`; `zh` forces the Chinese `model`; defaults to `OCR__DefaultLanguage` (empty means the Chinese `model`). Right-to-left scripts such as Arabic are returned in logical order |
| `characterPreset` / `allowedCharacters` / `blockedCharacters` | string | no | Character white / black list, same as `POST /api/ocr` |

```bash
curl -X POST http://localhost:8080/api/ocr/recognize \
  -F "file=@line-crop.png" \
  -F "model=tiny" \
  -F "characters=true"

# a Korean line
curl -X POST http://localhost:8080/api/ocr/recognize \
  -F "file=@korean-line.png" \
  -F "language=korean"
```

### `POST /api/ocr/layout`

Layout analysis (`PP-DocLayoutV4`): splits a page into 25 region classes (`text`, `paragraph_title`, `doc_title`, `table`, `image`, `display_formula`, `seal`, `header`, `footer`, ...) with the reading order and the page deformation. Regions are listed in the same order as PaddleX 3.8 (below: the first 4 regions of `test/assets/v3/layout.jpg`). The first call loads the 131 MB model, which keeps about 1 GB resident.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Page image |

```bash
curl -X POST http://localhost:8080/api/ocr/layout -F "file=@page.jpg"
```

```json
{
  "width": 760,
  "height": 865,
  "regions": [
    { "label": "figure_title", "classId": 7, "score": 0.976, "box": [33, 18, 362, 79], "polygon": [[33.4, 18.3], [362.0, 18.2], [362.1, 79.1], [33.5, 79.3]], "order": null },
    { "label": "table", "classId": 21, "score": 0.991, "box": [73, 105, 323, 300], "polygon": [[73.3, 105.4], [323.0, 106.5], [323.3, 299.7], [73.7, 298.7]], "order": null },
    { "label": "figure_title", "classId": 7, "score": 0.976, "box": [385, 18, 715, 78], "polygon": [[385.0, 18.4], [714.8, 18.2], [714.9, 78.3], [385.0, 78.5]], "order": null },
    { "label": "table", "classId": 21, "score": 0.994, "box": [436, 105, 665, 315], "polygon": [[436.3, 104.8], [665.2, 105.3], [665.3, 314.7], [436.4, 314.2]], "order": null }
  ],
  "deformation": { "rollDegrees": -0.021, "quadrantConfidence": 1.0, "shearDegrees": -0.545, "keystoneX": -0.001, "keystoneY": 0.0 },
  "correction": { "kind": "none", "quarterTurns": 0, "homography": null },
  "buildConfiguration": "Release",
  "elapsedMs": { "decode": 6.2, "inference": 540.0, "total": 546.5 }
}
```

`order` is the 1-based reading order; titles, tables, images, headers, footers and other regions outside the reading flow have `null` (as in PaddleX). `polygon` is the quadrilateral the model predicts for each region (clockwise from top-left, not clamped to the image).

`deformation` is the model's estimate of page roll, shear and keystone. `correction` is the region correction planned with PaddleOCR-VL's default thresholds (quadrant confidence ≥ 0.9; residual roll, shear or keystone ≥ 2°), the same as `PaddleOcrLayoutRectifier` in the library:

- `none`: the deformation is negligible; crop by `box`.
- `quarter_turn`: the page is turned by a multiple of 90°; crop, then rotate counterclockwise `quarterTurns` times (lossless).
- `homography`: the page is skewed or in perspective; every region is resampled through `homography` (source pixels to corrected pixels; each region is then translated and scaled on its own).

The service returns only the plan. To get the corrected region images, apply the same matrix on the client, or call `PaddleOcrLayoutRectifier.Crop` in .NET.

### `POST /api/ocr/table`

Table recognition on a table crop (find `table` regions with `/api/ocr/layout` first): wired / wireless classification (`PP-LCNet_x1_0_table_cls`), table structure (`SLANet_plus`) and Chinese OCR, with the text filled into the cells, returned as HTML.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Table crop |
| `model` | string | no | Chinese model for the cell text, `tiny` / `small` / `medium`; defaults to `OCR__DefaultModel` |

```bash
curl -X POST http://localhost:8080/api/ocr/table -F "file=@table.png" -F "model=small"
```

```json
{
  "type": "Wireless",
  "typeScore": 0.80,
  "structureScore": 0.99,
  "html": "<html><body><table><tr><td>Item</td><td>Qty</td>…</tr>…</table></body></html>",
  "structureHtml": "<html><body><table><tr><td></td><td></td>…",
  "cells": [ { "box": [x1, y1, x2, y2] }, … ],
  "ocrLines": 22,
  "model": "small",
  "buildConfiguration": "Release",
  "elapsedMs": { "decode": 15.1, "inference": 52.5, "total": 67.6 }
}
```

### `POST /api/ocr/unwarp`

Document unwarping (`UVDoc`): flattens curved, creased or perspective-distorted document photos and by default **returns the image** (same size as the input). Stage timings are in the `X-Elapsed-Ms` response header (e.g. `decode=11.4;inference=116.4;total=276.2`). Up to 16M pixels.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Document photo |
| `format` | string | no | `png` (default), `jpeg`, or `json`: returns `{ "image": { "width", "height", "contentType": "image/jpeg", "base64" }, "buildConfiguration", "elapsedMs" }` |

```bash
curl -X POST http://localhost:8080/api/ocr/unwarp -F "file=@photo.jpg" -o unwarped.png
```

The flattened image can then go to `POST /api/ocr`, or pass `unwarp=true` to `POST /api/ocr` / `POST /api/document` directly.

### `POST /api/ocr/seal`

Seal text recognition: detects text regions on round / oval seals (`PP-OCRv4_mobile_seal_det`), unrolls the curved text along its outline into a horizontal strip, and recognizes it with the Chinese model.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `file` | file | yes | Image containing a seal |
| `model` | string | no | Chinese recognition model `tiny` / `small` / `medium`; defaults to `OCR__DefaultModel`. `medium` is recommended for seals |

```bash
curl -X POST http://localhost:8080/api/ocr/seal -F "file=@seal.png" -F "model=medium"
```

```json
{
  "lines": [
    { "text": "天津君和缘商贸有限公司", "score": 0.99, "detectionScore": 0.97, "polygon": [[x, y], …] },
    { "text": "发票专用章", "score": 0.99, "detectionScore": 0.98, "polygon": [[x, y], …] }
  ],
  "model": "medium",
  "buildConfiguration": "Release",
  "elapsedMs": { "decode": 5.2, "inference": 86.4, "total": 92.1 }
}
```

### Clients

#### Python

```python
import requests

with open("sample.jpg", "rb") as f:
    resp = requests.post(
        "http://localhost:8080/api/ocr",
        files={"file": f},
        data={"model": "tiny", "characters": "false"},
        timeout=30,
    )
resp.raise_for_status()
data = resp.json()
print(data["text"])
```

#### C#

```csharp
using var http = new HttpClient();
using var form = new MultipartFormDataContent();
form.Add(new ByteArrayContent(await File.ReadAllBytesAsync("sample.jpg")), "file", "sample.jpg");
form.Add(new StringContent("tiny"), "model");

using var resp = await http.PostAsync("http://localhost:8080/api/ocr", form);
resp.EnsureSuccessStatusCode();
Console.WriteLine(await resp.Content.ReadAsStringAsync());
```

## Building the image locally (no Dockerfile)

The image is built directly with the .NET 10 SDK `PublishContainer` target:

```bash
# build and load into the local Docker daemon
dotnet publish examples/SimdCodecs.AspNetCore/SimdCodecs.AspNetCore.csproj \
  -c Release \
  /t:PublishContainer \
  -p:ContainerImageTag=local
```
