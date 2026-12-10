# Docker deployment and HTTP API

[中文](../cn/docker.md) | **English**

`sdcb/simdpaddleocr` is the official container image, built from `examples/SimdPaddleOCR.Server`:

- A web app for people and an HTTP API (`/api/v1`) for programs, in one container on the `noble-chiseled` base image. Pure C# (`Sdcb.SimdPaddleOCR` + `Sdcb.SimdCodecs`), no native dependencies, no calls out of your network.
- Text recognition with PP-OCRv6 `tiny` / `small` / `medium` and 11 PP-OCRv5 languages (Korean, Latin, Cyrillic, Arabic, Thai, Greek, Indic scripts, …).
- Document parsing in one call: page orientation, unwarping, PP-DocLayoutV4 layout and reading order, then OCR, tables (HTML) and seals per region, returned as JSON and Markdown.
- Standalone endpoints for layout, tables, seals, unwarping, page orientation, and the three OCR stages.
- Images for `linux/amd64` and `linux/arm64`.

## Quick start

```bash
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:latest
```

Then open:

| | |
| --- | --- |
| Web app | `http://localhost:8080/` |
| API reference (Scalar) | `http://localhost:8080/scalar` |
| OpenAPI document | `http://localhost:8080/openapi/v1.json` |
| Health checks | `http://localhost:8080/health/live`, `http://localhost:8080/health/ready` |

The web app has a page per capability, batch processing with zip export, a local history (kept only in the browser), a server status page and an API page with code samples. It follows the browser language: Chinese for `zh*`, English otherwise.

## Docker Compose

```yaml
services:
  ocr:
    image: sdcb/simdpaddleocr:latest
    ports:
      - "8080:8080"
    environment:
      OCR__Preload: tiny,orientation
      OCR__MaxConcurrency: 4
      # OCR__ApiKey: your-secret-key
    restart: unless-stopped
```

The chiseled image has no shell or curl for a Compose `healthcheck`; probe from outside instead. In Kubernetes, point the liveness probe at `/health/live` and the readiness probe at `/health/ready`.

## Image tags

| Tag | Meaning |
| --- | --- |
| `latest` | Latest release (updated when a release `v*` Git tag is pushed) |
| `3.0.0` / `3.0` | The release version (without pre-release suffixes) |
| `r-<run_number>` | Immutable build-number image from every `main` build or release, for pinning a build |

## Configuration

Settings are ASP.NET Core configuration keys under `OCR`, so as environment variables they are `OCR__<Name>`. Invalid values stop the server at startup with a message naming the setting.

| Variable | Default | Meaning |
| --- | --- | --- |
| `OCR__DefaultModel` | `tiny` | OCR model when a request sends no `model`: `tiny`, `small` or `medium` |
| `OCR__DefaultLanguage` | `zh` | Language when a request sends no `language`: `zh` (PP-OCRv6: Chinese, English, Japanese) or a PP-OCRv5 code |
| `OCR__DefaultOrientation` | `false` | Whether `/ocr` and `/document` correct pages rotated by 90/180/270° when a request sends no `orientation` |
| `OCR__Preload` | empty | Models to load at startup, comma separated, or `all`. Ids as in `GET /api/v1/models`: `tiny`, `small`, `medium`, `orientation`, `layout`, `table`, `seal`, `unwarp` and the language codes. `/health/ready` returns 200 once they are loaded. `layout` keeps about 1 GB resident |
| `OCR__MaxUploadBytes` | `20971520` (20 MB) | Largest upload in bytes; larger requests get 413 |
| `OCR__MaxImagePixels` | `40000000` | Largest image in pixels (width × height); larger images get 422 |
| `OCR__MaxConcurrency` | `4` | Inference requests that run at the same time |
| `OCR__MaxQueue` | `64` | Requests that may wait for a slot; beyond that the server answers 503 with `Retry-After` |
| `OCR__ApiKey` | empty | When set, `/api/*` requires `X-API-Key: <key>` or `Authorization: Bearer <key>`. The web app asks for the key. `/health/*`, `/openapi` and `/scalar` stay open |
| `OCR__Backend` | `Auto` | Inference backend: `Auto`, `Cpu`, `Vulkan` or `Metal` |
| `OCR__LineWorkerCount` | `0` (automatic) | Text-line classification / recognition workers per OCR request |
| `OCR__DetIntraOpThreads` | `0` (automatic) | Operator threads of the detection model |
| `OCR__UseDirectionClassification` | `true` | 180° text-line orientation classification inside OCR |

Models not preloaded load on first use; `POST /api/v1/models/{id}/load` or the System page loads them ahead of time.

## HTTP API

All endpoints are under `/api/v1`. The same reference, with every field and schema, is served at `/scalar`.

### Sending an image

Every inference endpoint takes the image in either of two ways:

- `multipart/form-data` with the image in the `file` field and the options as further fields:

  ```bash
  curl -F file=@page.jpg --form-string model=small http://localhost:8080/api/v1/ocr
  ```

- The image itself as the request body (`image/*` or `application/octet-stream`), options in the query string:

  ```bash
  curl -H "Content-Type: image/jpeg" --data-binary @page.jpg "http://localhost:8080/api/v1/ocr?model=small"
  ```

Booleans accept `true` / `false` / `1` / `0`. An unknown field is an error (400), so a misspelled option does not go unnoticed. Use `--form-string` rather than `-F` for text values: curl reads `-F` values starting with `@` or `<` as files.

Supported formats: JPEG, PNG, WebP, BMP, GIF and TIFF. EXIF orientation is applied.

### Coordinates

- Geometry is given twice: `polygon` (`[[x, y], …]`; for a text line, clockwise from the start of the text) and `bbox` (`[x1, y1, x2, y2]`).
- Coordinates are pixels of the uploaded image after EXIF orientation. `page.coordinateSpace` says which image they refer to:
  - `source`: the upload. Also when the page was turned upright with `orientation=true`; the boxes are mapped back.
  - `unwarped`: with `unwarp=true`, the flattened page. Send `returnImage=true` to get that page as a JPEG in `page.image`.
- In `/document`, region outlines and the lines, table cells and seal outlines inside a region are all page coordinates.

### Responses

Every response has `page` and `timings`:

```json
"page": { "width": 500, "height": 500, "coordinateSpace": "source", "unwarped": false },
"timings": { "queueMs": 0.2, "decodeMs": 18.2, "inferenceMs": 191, "totalMs": 213.5 }
```

`page.orientation` (`{degrees, score}`) is present when orientation correction ran. `timings` may also hold `orientationMs`, `unwarpMs` and `layoutMs`. The same durations are in the `Server-Timing` response header. Each response carries `X-Request-Id` (a request id sent by the client is kept).

### Errors

Errors are `application/problem+json` (RFC 9457):

```json
{
  "type": "https://github.com/sdcb/SimdPaddleOCR/blob/main/docs/en/docker.md#errors",
  "title": "Bad Request",
  "status": 400,
  "detail": "One or more fields are invalid; see errors.",
  "code": "invalid_argument",
  "errors": { "model": ["Must be one of tiny, small, medium."] },
  "traceId": "0HNQLONLQGDU4:00000001"
}
```

Program against `code`; `detail` is English text for people. `traceId` equals the `X-Request-Id` header and appears in the server log.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `invalid_argument` | A field is invalid or unknown; `errors` names it |
| 401 | `unauthorized` | `OCR__ApiKey` is set and the key is missing or wrong |
| 404 | `not_found` | No such endpoint or model id |
| 405 | `method_not_allowed` | Wrong HTTP method; the `Allow` header lists the right one |
| 413 | `payload_too_large` | The upload exceeds `OCR__MaxUploadBytes` |
| 415 | `unsupported_media_type` | Neither multipart with `file` nor an image body |
| 422 | `image_decode_failed` | The image cannot be decoded |
| 422 | `image_too_large` | The image exceeds `OCR__MaxImagePixels` |
| 503 | `server_busy` | The queue is full; retry after `Retry-After` seconds |
| 500 | `internal_error` | Unexpected; the details are only in the server log |

### Endpoints

| Method | Path | |
| --- | --- | --- |
| POST | `/api/v1/ocr` | All text on an image |
| POST | `/api/v1/document` | Parse a page: regions in reading order, text and Markdown |
| POST | `/api/v1/layout` | Layout regions and reading order |
| POST | `/api/v1/table` | One table as HTML |
| POST | `/api/v1/seal` | Text of round and oval seals |
| POST | `/api/v1/unwarp` | Flatten a photographed page |
| POST | `/api/v1/orientation` | Page rotation: 0, 90, 180 or 270° |
| POST | `/api/v1/detect` | OCR stage 1: text-line boxes |
| POST | `/api/v1/classify` | OCR stage 2: is a cropped line upside down |
| POST | `/api/v1/recognize` | OCR stage 3: text of one cropped line |
| GET | `/api/v1/system` | Version, runtime, CPU, memory, limits, queue |
| GET | `/api/v1/models` | Models and their state, languages, defaults |
| POST | `/api/v1/models/{id}/load` | Load a model now |
| GET | `/health/live` | 200 while the process serves requests |
| GET | `/health/ready` | 200 once the `OCR__Preload` models are loaded, 503 before |

#### `POST /api/v1/ocr`

| Field | Values | Default |
| --- | --- | --- |
| `model` | `tiny` / `small` / `medium` | `OCR__DefaultModel` |
| `language` | `zh`, `en`, `latin`, `korean`, `eslav`, `cyrillic`, `arabic`, `th`, `el`, `devanagari`, `ta`, `te` | `OCR__DefaultLanguage` |
| `orientation` | Turn a page rotated by 90/180/270° upright first | `OCR__DefaultOrientation` |
| `unwarp` | Flatten a curved page first (coordinates then refer to the flattened page) | `false` |
| `characters` | Also return a box per character | `false` |
| `characterPreset` | Allow-list preset: `digits` (0-9) or `ascii` | none |
| `allowedCharacters` | Only these characters may be output (not with `characterPreset`) | |
| `blockedCharacters` | These characters are never output | |
| `returnImage` | With `unwarp=true`, return the flattened page in `page.image` | `false` |

```json
{
  "text": "纯臻营养护发素\n产品信息/参数\n…",
  "lines": [
    {
      "text": "纯臻营养护发素",
      "score": 0.9995,
      "polygon": [[23, 33], [307, 33], [307, 74], [23, 74]],
      "bbox": [23, 33, 307, 74],
      "detectionScore": 0.9402,
      "angle": 0,
      "angleScore": 1
    }
  ],
  "page": { "width": 500, "height": 500, "coordinateSpace": "source", "unwarped": false },
  "model": "tiny",
  "language": "zh",
  "timings": { "queueMs": 0.2, "decodeMs": 18.2, "inferenceMs": 191, "totalMs": 213.5 }
}
```

`angle` is 180 for a line that was upside down. With `characters=true` every line has `characters: [{text, score, polygon, bbox}]`. Lines left with no text, for example because a character filter removed everything, are omitted.

```bash
# digits only
curl -F file=@meter.jpg --form-string characterPreset=digits http://localhost:8080/api/v1/ocr

# a Korean page
curl -F file=@korean.png --form-string language=korean http://localhost:8080/api/v1/ocr

# a phone photo of a document: upright, flattened, and the flattened page back
curl -F file=@photo.jpg --form-string orientation=true --form-string unwarp=true \
  --form-string returnImage=true http://localhost:8080/api/v1/ocr
```

#### `POST /api/v1/document`

Fields: `model`, `language`, `orientation`, `unwarp` and `returnImage` as for `/ocr`, plus:

| Field | Meaning | Default |
| --- | --- | --- |
| `tables` | Read table regions as tables (HTML); `false` reads them as text | `true` |
| `seals` | Read seal regions; `false` skips them | `true` |

```json
{
  "text": "Learning Curve\n\nOne of the fundamental questions related to any dataset is …",
  "markdown": "## Learning Curve\n\nOne of the fundamental questions …\n\n<table>…</table>\n",
  "regions": [
    {
      "label": "paragraph_title",
      "kind": "text",
      "order": 1,
      "score": 0.971,
      "polygon": [[34.2, 329.9], [144.1, 329.8], [144.1, 346.1], [34.2, 346.1]],
      "bbox": [34.2, 329.8, 144.1, 346.1],
      "text": "Learning Curve",
      "lines": [{ "text": "Learning Curve", "score": 0.9954, "polygon": [[37, 331], [142, 331], [142, 345], [37, 345]], "bbox": [37, 331, 142, 345] }]
    }
  ],
  "layout": { "deformation": { "rollDegrees": -0.02, "shearDegrees": -0.55, … }, "correction": { "kind": "none", "quarterTurns": 0 } },
  "page": { "width": 760, "height": 865, "coordinateSpace": "source", "unwarped": false },
  "model": "tiny",
  "language": "zh",
  "timings": { "queueMs": 0, "decodeMs": 8.3, "layoutMs": 183.2, "inferenceMs": 427.9, "totalMs": 619.8 }
}
```

- `regions` come in reading order (`order` from 1), followed by regions outside the reading flow (`order: null`, e.g. page numbers).
- `kind` is how a region was read: `text`, `table` (with `table: {type, html, cells, …}`), `seal` (with `seal: [lines]`) or `skipped` (images, charts, formulas).
- The text of text and table regions comes from one OCR run on the whole page: each line goes to the region covering most of it (as in PP-StructureV3), ordered line by line within the region. Only table structure and seals are read from region crops. `layout.correction` is the correction PaddleOCR-VL would apply, for information; a page off by quarter turns is turned upright before it is read.
- A region's `text` keeps one OCR line per line. The page `text` joins each text region into one paragraph and leaves out headers, footers and page numbers.
- `markdown`: `doc_title` becomes `#`, `paragraph_title` `##`; tables are HTML blocks, seals quotes, and skipped regions HTML comments. Markdown characters in the OCR text are escaped.

#### `POST /api/v1/layout`

No fields. PP-DocLayoutV4 regions (25 classes) with `label`, `classId`, `score`, `order`, `polygon` and `bbox`, plus the measured page deformation and the planned correction in `layout`.

#### `POST /api/v1/table`

Field: `model`. For an image of one table; for tables inside a page use `/document`.

```json
{
  "type": "wired",
  "typeScore": 0.8448,
  "structureScore": 0.9999,
  "html": "<html><body><table><tr><td colspan=\"4\">CRuncover</td></tr>…</table></body></html>",
  "structureHtml": "<html><body><table><tr><td colspan=\"4\"></td></tr>…",
  "cells": [{ "polygon": [[6, 1], [542, 1], [542, 28], [6, 28]], "bbox": [5, 1, 542, 28] }],
  "text": "CRuncover\nDres\n…",
  …
}
```

`type` is `wired` (ruled) or `wireless` (borderless). `html` has the text merged into the cells; `structureHtml` is the empty structure.

#### `POST /api/v1/seal`

Field: `model` (`medium` reads seals best). Returns `text` and `lines: [{text, score, detectionScore, polygon, bbox}]`, one per curved text band.

#### `POST /api/v1/unwarp`

Field: `format`: `png` (default) or `jpeg` returns the flattened image as the body, with the timings in `Server-Timing`; `json` returns `{"image": {"contentType", "width", "height", "data"}, "page", "timings"}` with base64 JPEG data. The result has the size of the input.

```bash
curl -F file=@photo.jpg -o flat.png http://localhost:8080/api/v1/unwarp
```

#### `POST /api/v1/orientation`

No fields. `{"degrees": 270, "score": 0.927, …}`: the page is rotated clockwise by `degrees`; rotating it counter-clockwise by the same amount makes it upright.

#### `POST /api/v1/detect`, `/classify`, `/recognize`

The three stages of `/ocr`, for pipelines that crop or cache themselves.

- `/detect` (field `model`): `boxes: [{score, polygon, bbox}]`.
- `/classify` (no fields, one cropped line): `{"angle": 0 | 180, "score"}`.
- `/recognize` (one cropped line; fields `model`, `language`, `characters`, `characterPreset`, `allowedCharacters`, `blockedCharacters`): `{"text", "score", …}`.

#### `GET /api/v1/system`, `GET /api/v1/models`, `POST /api/v1/models/{id}/load`

`/system` returns the version, runtime, CPU (name, cores, instruction sets), configured backend, memory, limits, the inference queue (`active`, `queued`, `completed`, `rejected`, `canceled`, `faulted`, `averageMs`) and whether an API key is required.

`/models` lists every model with `id`, `kind`, `name`, `status` (`unloaded` / `loading` / `loaded` / `failed`), `sizeBytes` and `loadMs`, the languages with English and native names, the character presets and the defaults.

`/models/{id}/load` returns once the model is loaded; loading a loaded model returns at once.

### Clients

#### Python

```python
import requests

with open("page.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8080/api/v1/document",
        files={"file": f},
        data={"model": "small"},
        # headers={"X-API-Key": "your-secret-key"},
        timeout=60,
    )
if not response.ok:
    problem = response.json()
    raise RuntimeError(f"{problem['code']}: {problem['detail']}")
print(response.json()["markdown"])
```

#### C#

```csharp
using System.Text.Json;

using HttpClient http = new() { BaseAddress = new Uri("http://localhost:8080") };
// http.DefaultRequestHeaders.Add("X-API-Key", "your-secret-key");
using MultipartFormDataContent form = new()
{
    { new StreamContent(File.OpenRead("page.jpg")), "file", "page.jpg" },
    { new StringContent("small"), "model" },
};
using HttpResponseMessage response = await http.PostAsync("/api/v1/ocr", form);
response.EnsureSuccessStatusCode();
using JsonDocument result = JsonDocument.Parse(await response.Content.ReadAsStreamAsync());
Console.WriteLine(result.RootElement.GetProperty("text").GetString());
```

The API page of the web app (`/developers`) generates curl, Python, C# and JavaScript for every endpoint, and each workbench shows the request for the current run.

## Upgrading from 2.x

3.0 replaces the API. The old routes are gone:

| 2.x | 3.0 |
| --- | --- |
| `GET /health` | `GET /health/live`, `GET /health/ready`; status details in `GET /api/v1/system` |
| `GET /api/ocr/models` | `GET /api/v1/models` |
| `POST /api/ocr` | `POST /api/v1/ocr` (`documentOrientation` is now `orientation`) |
| `POST /api/document` | `POST /api/v1/document` |
| `POST /api/ocr/{orientation,detect,classify,recognize,layout,table,unwarp,seal}` | `POST /api/v1/{same name}` |

- Errors are problem documents with a `code` instead of `{"error": "…"}`.
- Geometry is `polygon` + `bbox` everywhere instead of `box`.
- `/api/v1/document` maps region outlines back to the upload when the page was rotated.
- `buildConfiguration` moved from every response to `/api/v1/system`.
- Configuration: `OCR__PreloadModels`, `OCR__PreloadExtensions` and `OCR__PreloadDocumentOrientation` are now one `OCR__Preload`; `OCR__DefaultDocumentOrientation` is `OCR__DefaultOrientation`; `OCR__DefaultLanguage` defaults to `zh`. New: `OCR__MaxConcurrency`, `OCR__MaxQueue`.

## Building the image locally (no Dockerfile)

The image is built by the .NET SDK `PublishContainer` target. The web app is built by npm during the build, so Node.js 22 or later must be on `PATH`:

```bash
dotnet publish examples/SimdPaddleOCR.Server -c Release /t:PublishContainer -p:ContainerImageTag=local
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:local
```

To develop the web app, run the server with `dotnet run --project examples/SimdPaddleOCR.Server -p:WebBuild=false` (port 5180) and `npm run dev` in `examples/SimdPaddleOCR.Server/web`; Vite forwards the API to the server.
