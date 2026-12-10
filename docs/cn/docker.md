# Docker 部署与 HTTP API 文档

**中文** | [English](../en/docker.md)

`sdcb/simdpaddleocr` 是基于 `examples/SimdPaddleOCR.Server` 构建的官方容器镜像：

- 一个容器同时提供给人用的 Web 界面和给程序用的 HTTP API（`/api/v1`），基础镜像为 `noble-chiseled`。纯 C#（`Sdcb.SimdPaddleOCR` + `Sdcb.SimdCodecs`），零原生依赖，不访问内网以外的任何地址。
- 文字识别：PP-OCRv6 `tiny` / `small` / `medium`，以及 11 个 PP-OCRv5 语种（韩文、拉丁、西里尔、阿拉伯、泰文、希腊文、印度系文字等）。
- 文档解析一次完成：整页方向、展平、PP-DocLayoutV4 版面与阅读顺序，再按区域做 OCR、表格（HTML）和印章识别，返回 JSON 和 Markdown。
- 版面、表格、印章、展平、页面方向，以及 OCR 的三个阶段，都有独立接口。
- 提供 `linux/amd64` 与 `linux/arm64` 镜像。

## 快速启动

```bash
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:latest
```

然后打开：

| | |
| --- | --- |
| Web 界面 | `http://localhost:8080/` |
| API 参考（Scalar） | `http://localhost:8080/scalar` |
| OpenAPI 文档 | `http://localhost:8080/openapi/v1.json` |
| 健康检查 | `http://localhost:8080/health/live`、`http://localhost:8080/health/ready` |

Web 界面每项能力一个页面，另有批量处理（可打包 zip 下载）、本地历史记录（只存在浏览器里）、系统状态页，以及带代码示例的 API 页。界面语言跟随浏览器：`zh*` 显示中文，其余显示英文。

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

chiseled 镜像里没有 shell 和 curl，无法在 Compose 里写 `healthcheck`，请从外部探测。Kubernetes 中把存活探针指向 `/health/live`，就绪探针指向 `/health/ready`。

## 镜像标签

| 标签 | 含义 |
| --- | --- |
| `latest` | 最新正式版（推送 `v*` 版本 Git tag 时更新） |
| `3.0.0` / `3.0` | 正式版本号（不含预发布后缀） |
| `r-<run_number>` | 每次 `main` 构建或发布时生成的不可变构建号镜像，用于锁定某次构建 |

## 配置

配置项是 ASP.NET Core `OCR` 节下的键，写成环境变量就是 `OCR__<名称>`。取值非法时服务启动失败，并在消息里指出是哪一项。

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `OCR__DefaultModel` | `tiny` | 请求没带 `model` 时使用的 OCR 模型：`tiny`、`small` 或 `medium` |
| `OCR__DefaultLanguage` | `zh` | 请求没带 `language` 时使用的语种：`zh`（PP-OCRv6：中文、英文、日文）或某个 PP-OCRv5 语种代码 |
| `OCR__DefaultOrientation` | `false` | 请求没带 `orientation` 时，`/ocr` 和 `/document` 是否矫正旋转了 90/180/270° 的页面 |
| `OCR__Preload` | 空 | 启动时加载的模型，逗号分隔，或 `all`。取值与 `GET /api/v1/models` 中的 id 相同：`tiny`、`small`、`medium`、`orientation`、`layout`、`table`、`seal`、`unwarp` 和各语种代码。全部加载完成后 `/health/ready` 才返回 200。`layout` 常驻约 1 GB 内存 |
| `OCR__MaxUploadBytes` | `20971520`（20 MB） | 上传大小上限（字节），超出返回 413 |
| `OCR__MaxImagePixels` | `40000000` | 图片像素上限（宽 × 高），超出返回 422 |
| `OCR__MaxConcurrency` | `4` | 同时执行的推理请求数 |
| `OCR__MaxQueue` | `64` | 可以排队等待的请求数；再多则返回 503 并带 `Retry-After` |
| `OCR__ApiKey` | 空 | 设置后，`/api/*` 需要 `X-API-Key: <key>` 或 `Authorization: Bearer <key>`，Web 界面会提示输入。`/health/*`、`/openapi` 和 `/scalar` 不受限 |
| `OCR__Backend` | `Auto` | 推理后端：`Auto`、`Cpu`、`Vulkan` 或 `Metal` |
| `OCR__LineWorkerCount` | `0`（自动） | 每个 OCR 请求中文本行分类 / 识别的并行数 |
| `OCR__DetIntraOpThreads` | `0`（自动） | 检测模型的算子线程数 |
| `OCR__UseDirectionClassification` | `true` | OCR 中是否做文本行 180° 方向分类 |

没有预加载的模型在首次使用时加载；也可以调用 `POST /api/v1/models/{id}/load` 或在“系统状态”页提前加载。

## HTTP API

所有接口都在 `/api/v1` 下。包含全部字段和结构的同一份参考也在 `/scalar` 上提供。

### 发送图片

每个推理接口都接受两种方式：

- `multipart/form-data`：图片放在 `file` 字段，选项作为其它字段：

  ```bash
  curl -F file=@page.jpg --form-string model=small http://localhost:8080/api/v1/ocr
  ```

- 图片本身作为请求体（`image/*` 或 `application/octet-stream`），选项放在查询字符串里：

  ```bash
  curl -H "Content-Type: image/jpeg" --data-binary @page.jpg "http://localhost:8080/api/v1/ocr?model=small"
  ```

布尔值接受 `true` / `false` / `1` / `0`。未知字段会返回 400，拼错的选项不会被悄悄忽略。文本值请用 `--form-string` 而不是 `-F`：curl 会把 `-F` 中以 `@` 或 `<` 开头的值当成文件。

支持 JPEG、PNG、WebP、BMP、GIF 和 TIFF，会应用 EXIF 方向。

### 坐标

- 几何信息同时给出两种形式：`polygon`（`[[x, y], …]`；文本行从文字起点开始顺时针）和 `bbox`（`[x1, y1, x2, y2]`）。
- 坐标是上传图片（应用 EXIF 方向后）的像素坐标。`page.coordinateSpace` 说明坐标所在的图片：
  - `source`：上传的图片。用 `orientation=true` 转正页面时也是如此，结果会映射回原图。
  - `unwarped`：`unwarp=true` 时，为展平后的页面。传 `returnImage=true` 可以在 `page.image` 中拿到这张页面的 JPEG。
- `/document` 中区域轮廓、区域内的文本行、表格单元格和印章轮廓都是页面坐标。

### 响应

每个响应都带 `page` 和 `timings`：

```json
"page": { "width": 500, "height": 500, "coordinateSpace": "source", "unwarped": false },
"timings": { "queueMs": 0.2, "decodeMs": 18.2, "inferenceMs": 191, "totalMs": 213.5 }
```

做了方向矫正时会有 `page.orientation`（`{degrees, score}`）。`timings` 还可能包含 `orientationMs`、`unwarpMs` 和 `layoutMs`，同样的耗时也写在 `Server-Timing` 响应头里。每个响应都带 `X-Request-Id`（客户端传入的会原样沿用）。

<a id="errors"></a>

### 错误

错误一律是 `application/problem+json`（RFC 9457）：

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

程序请按 `code` 判断；`detail` 是给人看的英文说明。`traceId` 与 `X-Request-Id` 响应头相同，服务端日志里也能查到。

| 状态码 | `code` | 场景 |
| --- | --- | --- |
| 400 | `invalid_argument` | 字段非法或未知，`errors` 中给出字段名 |
| 401 | `unauthorized` | 设置了 `OCR__ApiKey`，但没传 Key 或 Key 错误 |
| 404 | `not_found` | 接口或模型 id 不存在 |
| 405 | `method_not_allowed` | HTTP 方法不对，`Allow` 响应头给出正确的方法 |
| 413 | `payload_too_large` | 上传超过 `OCR__MaxUploadBytes` |
| 415 | `unsupported_media_type` | 既不是带 `file` 的 multipart，也不是图片请求体 |
| 422 | `image_decode_failed` | 图片无法解码 |
| 422 | `image_too_large` | 图片超过 `OCR__MaxImagePixels` |
| 503 | `server_busy` | 队列已满，请在 `Retry-After` 秒后重试 |
| 500 | `internal_error` | 意外错误，细节只写在服务端日志里 |

### 接口一览

| 方法 | 路径 | |
| --- | --- | --- |
| POST | `/api/v1/ocr` | 识别图片上的全部文字 |
| POST | `/api/v1/document` | 解析文档页面：按阅读顺序的区域、全文和 Markdown |
| POST | `/api/v1/layout` | 版面区域与阅读顺序 |
| POST | `/api/v1/table` | 把一张表格识别为 HTML |
| POST | `/api/v1/seal` | 圆形、椭圆形印章的文字 |
| POST | `/api/v1/unwarp` | 展平拍摄的页面 |
| POST | `/api/v1/orientation` | 页面旋转角度：0、90、180 或 270° |
| POST | `/api/v1/detect` | OCR 第 1 步：文本行框 |
| POST | `/api/v1/classify` | OCR 第 2 步：裁出的文本行是否倒置 |
| POST | `/api/v1/recognize` | OCR 第 3 步：识别裁好的单行文字 |
| GET | `/api/v1/system` | 版本、运行时、CPU、内存、限制、队列 |
| GET | `/api/v1/models` | 模型及其状态、语种、默认值 |
| POST | `/api/v1/models/{id}/load` | 立即加载模型 |
| GET | `/health/live` | 进程能处理请求时返回 200 |
| GET | `/health/ready` | `OCR__Preload` 中的模型加载完成后返回 200，之前返回 503 |

#### `POST /api/v1/ocr`

| 字段 | 取值 | 默认值 |
| --- | --- | --- |
| `model` | `tiny` / `small` / `medium` | `OCR__DefaultModel` |
| `language` | `zh`、`en`、`latin`、`korean`、`eslav`、`cyrillic`、`arabic`、`th`、`el`、`devanagari`、`ta`、`te` | `OCR__DefaultLanguage` |
| `orientation` | 先把旋转了 90/180/270° 的页面转正 | `OCR__DefaultOrientation` |
| `unwarp` | 先展平弯曲的页面（坐标改为相对展平后的页面） | `false` |
| `characters` | 同时返回每个字符的框 | `false` |
| `characterPreset` | 白名单预设：`digits`（0-9）或 `ascii` | 无 |
| `allowedCharacters` | 只输出这些字符（不能与 `characterPreset` 同用） | |
| `blockedCharacters` | 从不输出这些字符 | |
| `returnImage` | `unwarp=true` 时，在 `page.image` 中返回展平后的页面 | `false` |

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

倒置的行 `angle` 为 180。`characters=true` 时每行带 `characters: [{text, score, polygon, bbox}]`。没有剩下任何文字的行（例如字符过滤去掉了全部字符）不会返回。

```bash
# 只要数字
curl -F file=@meter.jpg --form-string characterPreset=digits http://localhost:8080/api/v1/ocr

# 整页韩文
curl -F file=@korean.png --form-string language=korean http://localhost:8080/api/v1/ocr

# 手机拍的文档：转正、展平，并返回展平后的页面
curl -F file=@photo.jpg --form-string orientation=true --form-string unwarp=true \
  --form-string returnImage=true http://localhost:8080/api/v1/ocr
```

#### `POST /api/v1/document`

字段：`model`、`language`、`orientation`、`unwarp` 和 `returnImage` 与 `/ocr` 相同，另有：

| 字段 | 含义 | 默认值 |
| --- | --- | --- |
| `tables` | 把表格区域识别为表格（HTML）；`false` 时按文字读取 | `true` |
| `seals` | 识别印章区域；`false` 时跳过 | `true` |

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

- `regions` 先按阅读顺序排列（`order` 从 1 开始），再列出阅读流之外的区域（`order: null`，例如页码）。
- `kind` 表示区域的读取方式：`text`、`table`（带 `table: {type, html, cells, …}`）、`seal`（带 `seal: [lines]`）或 `skipped`（图片、图表、公式）。
- 文字和表格的文本来自整页的一次 OCR：每个文本行归入覆盖它最多的区域（与 PP-StructureV3 相同），区域内按行排序。只有表格结构和印章在区域裁剪图上识别。`layout.correction` 是 PaddleOCR-VL 会采用的校正方式，仅供参考；页面转了 90° 的倍数时会先整页转正再识别。
- 区域的 `text` 保留 OCR 的逐行结果；整页 `text` 把每个文字区域连成一段，并去掉页眉、页脚和页码。
- `markdown`：`doc_title` 转为 `#`，`paragraph_title` 转为 `##`；表格为 HTML 块，印章为引用块，跳过的区域写成 HTML 注释。OCR 文本中的 Markdown 字符会被转义。

#### `POST /api/v1/layout`

没有字段。返回 PP-DocLayoutV4 的区域（25 类），含 `label`、`classId`、`score`、`order`、`polygon` 和 `bbox`；`layout` 中给出测得的页面形变和规划的矫正方式。

#### `POST /api/v1/table`

字段：`model`。用于只含一张表格的图片；页面中的表格请用 `/document`。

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

`type` 为 `wired`（有框线）或 `wireless`（无框线）。`html` 已把文字填入单元格；`structureHtml` 是不含文字的结构。

#### `POST /api/v1/seal`

字段：`model`（`medium` 识别印章效果最好）。返回 `text` 和 `lines: [{text, score, detectionScore, polygon, bbox}]`，每条弧形文字带一项。

#### `POST /api/v1/unwarp`

字段：`format`。`png`（默认）或 `jpeg` 时响应体就是展平后的图片，耗时在 `Server-Timing` 里；`json` 时返回 `{"image": {"contentType", "width", "height", "data"}, "page", "timings"}`，`data` 是 base64 的 JPEG。结果与输入尺寸相同。

```bash
curl -F file=@photo.jpg -o flat.png http://localhost:8080/api/v1/unwarp
```

#### `POST /api/v1/orientation`

没有字段。返回 `{"degrees": 270, "score": 0.927, …}`：页面顺时针旋转了 `degrees` 度，逆时针转回同样的角度即为正向。

#### `POST /api/v1/detect`、`/classify`、`/recognize`

`/ocr` 的三个阶段，适合自己裁图或做缓存的流水线。

- `/detect`（字段 `model`）：`boxes: [{score, polygon, bbox}]`。
- `/classify`（没有字段，输入一行裁好的文字）：`{"angle": 0 | 180, "score"}`。
- `/recognize`（输入一行裁好的文字；字段 `model`、`language`、`characters`、`characterPreset`、`allowedCharacters`、`blockedCharacters`）：`{"text", "score", …}`。

#### `GET /api/v1/system`、`GET /api/v1/models`、`POST /api/v1/models/{id}/load`

`/system` 返回版本、运行时、CPU（型号、核数、指令集）、配置的后端、内存、限制、推理队列（`active`、`queued`、`completed`、`rejected`、`canceled`、`faulted`、`averageMs`），以及是否需要 API Key。

`/models` 列出每个模型的 `id`、`kind`、`name`、`status`（`unloaded` / `loading` / `loaded` / `failed`）、`sizeBytes` 和 `loadMs`，以及带英文名和本族语名的语种、字符预设和默认值。

`/models/{id}/load` 在模型加载完成后返回；已加载的模型立即返回。

### 客户端示例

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

Web 界面的 API 页（`/developers`）为每个接口生成 curl、Python、C# 和 JavaScript 代码；每个工作台也会显示当前这次运行对应的请求。

## 从 2.x 升级

3.0 换了一套 API，旧路由已删除：

| 2.x | 3.0 |
| --- | --- |
| `GET /health` | `GET /health/live`、`GET /health/ready`；状态详情见 `GET /api/v1/system` |
| `GET /api/ocr/models` | `GET /api/v1/models` |
| `POST /api/ocr` | `POST /api/v1/ocr`（`documentOrientation` 改名为 `orientation`） |
| `POST /api/document` | `POST /api/v1/document` |
| `POST /api/ocr/{orientation,detect,classify,recognize,layout,table,unwarp,seal}` | `POST /api/v1/{同名}` |

- 错误改为带 `code` 的 problem 文档，不再是 `{"error": "…"}`。
- 几何信息统一为 `polygon` + `bbox`，不再用 `box`。
- 页面旋转时，`/api/v1/document` 的区域轮廓也会映射回上传的图片。
- `buildConfiguration` 从每个响应移到了 `/api/v1/system`。
- 配置：`OCR__PreloadModels`、`OCR__PreloadExtensions` 和 `OCR__PreloadDocumentOrientation` 合并为 `OCR__Preload`；`OCR__DefaultDocumentOrientation` 改名为 `OCR__DefaultOrientation`；`OCR__DefaultLanguage` 默认值为 `zh`。新增 `OCR__MaxConcurrency` 和 `OCR__MaxQueue`。

## 本地构建镜像（无需 Dockerfile）

镜像由 .NET SDK 的 `PublishContainer` 目标直接构建。构建时会用 npm 构建 Web 界面，所以 `PATH` 上需要 Node.js 22 或更高版本：

```bash
dotnet publish examples/SimdPaddleOCR.Server -c Release /t:PublishContainer -p:ContainerImageTag=local
docker run --rm -p 8080:8080 sdcb/simdpaddleocr:local
```

开发 Web 界面时，用 `dotnet run --project examples/SimdPaddleOCR.Server -p:WebBuild=false` 启动服务（端口 5180），再在 `examples/SimdPaddleOCR.Server/web` 下运行 `npm run dev`；Vite 会把 API 请求转发给服务端。
