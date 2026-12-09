/**
 * Chinese text of the API reference, keyed by the English of the OpenAPI document (the source of truth).
 * tests/api-zh.test.ts fails when the document gains or changes a sentence, so this cannot go stale silently.
 */
export const API_ZH: Record<string, string> = {
  // operations: summary, then description
  'Read all text on an image': '识别图片上的全部文字',
  'Detects text lines, straightens upside-down lines and recognizes them. Optional steps first: whole-page orientation correction (coordinates still refer to the upload) and unwarping (coordinates then refer to the unwarped page). Restrict the output with characterPreset / allowedCharacters / blockedCharacters; read another script with language.':
    '检测文本行，把倒置的行转正后识别。可先做两步预处理：整页方向矫正（坐标仍相对上传的图片）和展平（坐标改为相对展平后的页面）。用 characterPreset / allowedCharacters / blockedCharacters 限制输出字符；用 language 识别其它文字。',
  'Parse a document page': '解析文档页面',
  "Orientation and unwarping (optional), then PP-DocLayoutV4 splits the page into regions; each is cut out with the page's deformation corrected and read by the matching model: text with OCR, tables as HTML, seals with the seal model; images, charts and formulas are skipped. Returns the regions in reading order, the whole text and Markdown. Region outlines are page coordinates; lines, cells and seal outlines inside a region are relative to its crop.":
    '可选先做方向矫正和展平，然后由 PP-DocLayoutV4 把页面分成区域；每个区域按页面形变矫正后裁出，交给对应模型读取：文字用 OCR，表格转成 HTML，印章用印章模型；图片、图表和公式跳过。返回按阅读顺序排列的区域、全文和 Markdown。区域轮廓是页面坐标；区域内的文本行、单元格和印章轮廓相对该区域的裁剪图。',
  'Analyze the layout of a page': '分析页面版面',
  'PP-DocLayoutV4: 25 region classes (titles, text, tables, images, formulas, seals, headers, …) with outlines and reading order, plus the page deformation (rotation, shear, perspective) and the correction planned from it.':
    'PP-DocLayoutV4：25 类区域（标题、正文、表格、图片、公式、印章、页眉等）及其轮廓和阅读顺序，另外给出页面形变（旋转、错切、透视）和据此规划的矫正。',
  'Recognize a table': '识别表格',
  'For an image of one table: classifies it as wired or wireless, recognizes its structure (SLANet_plus), reads the text with OCR and merges it into the cells. For tables inside a page, use /document.':
    '用于只含一张表格的图片：判断有框线还是无框线，识别结构（SLANet_plus），用 OCR 读出文字并填入单元格。页面中的表格请用 /document。',
  'Read seal text': '识别印章文字',
  'Detects the curved text bands of round and oval seals, straightens each and recognizes it. medium reads seals best.':
    '检测圆形和椭圆形印章上的弧形文字带，逐条拉直后识别。medium 模型识别印章效果最好。',
  'Flatten a photographed page': '展平拍摄的页面',
  'UVDoc flattens curved, folded or skewed pages. The result has the size of the input. With format png or jpeg the response body is the image; with json it is an UnwarpResponse.':
    'UVDoc 把弯曲、折叠或倾斜的页面展平，结果与输入尺寸相同。format 为 png 或 jpeg 时响应体就是图片；为 json 时是 UnwarpResponse。',
  'Detect page orientation': '检测页面方向',
  'Whether a page is rotated by 0, 90, 180 or 270 degrees (PP-LCNet_x1_0_doc_ori).': '判断页面旋转了 0、90、180 还是 270 度（PP-LCNet_x1_0_doc_ori）。',
  'Detect text lines': '检测文本行',
  'Only the detection stage of /ocr: a quad per text line, no recognition.': '只运行 /ocr 的检测阶段：每个文本行一个四边形，不做识别。',
  'Classify text-line orientation': '判断文本行方向',
  'Only the text-line classification stage of /ocr: whether a cropped line is upright (0) or upside down (180).': '只运行 /ocr 的文本行方向分类：裁出的一行是正向（0）还是倒置（180）。',
  'Recognize one text line': '识别单行文字',
  'Only the recognition stage of /ocr, on an image of one cropped text line.': '只运行 /ocr 的识别阶段，输入是裁好的单行文字图片。',
  'Server status': '服务状态',
  'Version, runtime, CPU, memory, limits and the live state of the inference queue.': '版本、运行时、CPU、内存、限制，以及推理队列的实时状态。',
  'List models': '模型列表',
  'Every model with its load state, the recognition languages and the defaults. Models load on first use, or at startup with OCR:Preload.':
    '所有模型及其加载状态、可识别的语种和默认值。模型在首次使用时加载，也可以用 OCR:Preload 在启动时加载。',
  'Load a model now': '立即加载模型',
  'Loads a model so the first request that needs it does not wait. Returns when it is loaded; loading a loaded model returns at once. For an OCR model this also prepares its Chinese pipeline.':
    '预先加载模型，用到它的第一个请求就不必等待。加载完成后返回；已加载的模型立即返回。对 OCR 模型还会一并准备中文流水线。',
  Liveness: '存活检查',
  '200 while the process serves requests. Never needs an API key.': '进程能处理请求时返回 200。不需要 API Key。',
  Readiness: '就绪检查',
  '200 once the OCR:Preload models are loaded, 503 before. Never needs an API key.': 'OCR:Preload 中的模型加载完成后返回 200，之前返回 503。不需要 API Key。',

  // fields
  'Chinese recognition model when language is zh: tiny, small or medium. Ignored for PP-OCRv5 languages.': 'language 为 zh 时使用的中文识别模型：tiny、small 或 medium。PP-OCRv5 语种忽略此项。',
  'OCR model: tiny (fastest), small or medium (most accurate). Defaults to OCR:DefaultModel.': 'OCR 模型：tiny（最快）、small 或 medium（最准）。默认取 OCR:DefaultModel。',
  'Recognition language: zh (PP-OCRv6: Chinese, English, Japanese) or a PP-OCRv5 code. Defaults to OCR:DefaultLanguage.': '识别语种：zh（PP-OCRv6：中文、英文、日文）或某个 PP-OCRv5 语种代码。默认取 OCR:DefaultLanguage。',
  'Detect a page rotated by 90, 180 or 270 degrees and straighten it first. Coordinates still refer to the uploaded image. Defaults to OCR:DefaultOrientation.':
    '先检测页面是否旋转了 90、180 或 270 度并转正。坐标仍相对上传的图片。默认取 OCR:DefaultOrientation。',
  'Flatten a curved or folded page with UVDoc first (after orientation). Coordinates then refer to the unwarped page.': '先用 UVDoc 展平弯曲或折叠的页面（在方向矫正之后）。坐标改为相对展平后的页面。',
  'Also return a box per character.': '同时返回每个字符的框。',
  'Allow-list preset: digits (0-9) or ascii (printable ASCII). Cannot be combined with allowedCharacters.': '白名单预设：digits（0-9）或 ascii（可打印 ASCII）。不能与 allowedCharacters 同时使用。',
  'Allow-list: only these characters may be output.': '白名单：只输出这些字符。',
  'Block-list: these characters are never output. Can be combined with an allow-list.': '黑名单：从不输出这些字符。可以与白名单同时使用。',
  'With unwarp=true, also return the unwarped page (the image the coordinates refer to) as JPEG in page.image.': 'unwarp=true 时，同时在 page.image 中以 JPEG 返回展平后的页面（即坐标所在的图片）。',
  'Read table regions as tables (HTML). When false they are read as text.': '把表格区域识别为表格（HTML）。为 false 时按文字读取。',
  'Read seal regions. When false they are skipped.': '识别印章区域。为 false 时跳过。',
  'png or jpeg: the response is the image itself (timings in the Server-Timing header). json: a JSON body with the JPEG in base64.': 'png 或 jpeg：响应就是图片本身（耗时在 Server-Timing 响应头里）。json：JSON 响应体，JPEG 以 base64 内嵌。',
}
