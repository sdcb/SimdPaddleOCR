using System.ComponentModel;
using System.Text.Json.Serialization;

namespace SimdCodecs.AspNetCore;

public sealed record OcrElapsedMs(
    [property: Description("图片解码耗时（毫秒）。")] double Decode,
    [property: Description("OCR 推理耗时（毫秒）。")] double Ocr,
    [property: Description("请求总耗时（毫秒）。")] double Total)
{
    [Description("整页方向分类与旋转耗时（毫秒）；仅当启用 documentOrientation=true 时返回。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? Orientation { get; init; }

    [Description("文档展平耗时（毫秒）；仅当启用 unwarp=true 时返回。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? Unwarp { get; init; }
}

public sealed record StageElapsedMs(
    [property: Description("图片解码耗时（毫秒）。")] double Decode,
    [property: Description("模型推理耗时（毫秒）。")] double Inference,
    [property: Description("请求总耗时（毫秒）。")] double Total);

public sealed record OcrDocumentOrientationDto(
    [property: Description("类别编号：0(0°)、1(90°)、2(180°)、3(270°)。")] uint Label,
    [property: Description("页面顺时针偏转角度（0 / 90 / 180 / 270），同时也是将页面扶正所需的逆时针旋转角度。")] int OrientationDegrees,
    [property: Description("方向分类置信度（0~1）。")] float Score);

public sealed record OcrCharacterDto(
    [property: Description("单字文本。")] string Text,
    [property: Description("单字置信度（0~1）。")] float Score,
    [property: Description("单字四边形 4 个顶点坐标 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]。")] float[][] Box);

public sealed record OcrLineDto(
    [property: Description("识别出的整行文本。")] string Text,
    [property: Description("文本识别置信度（0~1）。")] float RecognitionScore,
    [property: Description("文本行检测框 4 个顶点坐标 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]（始终在原图坐标系中）。")] float[][] Box,
    [property: Description("文本检测置信度（0~1）。")] float DetectionScore,
    [property: Description("文本行方向分类置信度（0~1）。")] float ClassificationScore,
    [property: Description("文本行方向分类应用的旋转角度（0 或 180）。")] int AppliedRotationDegrees)
{
    [Description("逐字检测框列表；仅当请求字段 characters=true 时返回。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public OcrCharacterDto[]? Characters { get; init; }
}

public sealed record OcrResponse(
    [property: Description("按行拼接的完整识别文本。")] string Text,
    [property: Description("检测到的文本框数量。")] int DetectedCount,
    [property: Description("实际使用的模型名称（tiny / small / medium）。")] string Model,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] OcrElapsedMs ElapsedMs,
    [property: Description("逐行识别结果列表。")] OcrLineDto[] Lines)
{
    [Description("整页方向分类结果；仅当启用 documentOrientation=true 时返回。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public OcrDocumentOrientationDto? DocumentOrientation { get; init; }

    [Description("识别用的 PP-OCRv5 语种代码；null 表示中文 PP-OCRv6 识别模型。")]
    public string? Language { get; init; }

    [Description("展平后实际参与识别的图片（JPEG）；仅当 unwarp=true 时返回，此时 lines 的坐标相对这张图。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ProcessedImageDto? ProcessedImage { get; init; }
}

public sealed record DocumentOrientationResponse(
    [property: Description("类别编号：0(0°)、1(90°)、2(180°)、3(270°)。")] uint Label,
    [property: Description("页面顺时针偏转角度（0 / 90 / 180 / 270），同时也是将页面扶正所需的逆时针旋转角度。")] int OrientationDegrees,
    [property: Description("方向分类置信度（0~1）。")] float Score,
    [property: Description("输入图片宽度（应用 EXIF 方向后）。")] int Width,
    [property: Description("输入图片高度（应用 EXIF 方向后）。")] int Height,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] StageElapsedMs ElapsedMs);

public sealed record OcrDetectionBoxDto(
    [property: Description("文本框 4 个顶点坐标 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]。")] float[][] Box,
    [property: Description("文本检测置信度（0~1）。")] float Score);

public sealed record OcrDetectResponse(
    [property: Description("检测到的文本框数量。")] int DetectedCount,
    [property: Description("检测器缩放后的输入宽度。")] int ResizedWidth,
    [property: Description("检测器缩放后的输入高度。")] int ResizedHeight,
    [property: Description("实际使用的模型名称（tiny / small / medium）。")] string Model,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] StageElapsedMs ElapsedMs,
    [property: Description("检测到的文本框列表。")] OcrDetectionBoxDto[] Boxes);

public sealed record OcrClassifyResponse(
    [property: Description("类别编号：0(0°)、1(180°)。")] uint Label,
    [property: Description("文本行方向角度（0 或 180）。")] int OrientationDegrees,
    [property: Description("方向分类置信度（0~1）。")] float Score,
    [property: Description("分类器缩放后的输入宽度。")] int ResizedWidth,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] StageElapsedMs ElapsedMs);

public sealed record OcrRecognizeResponse(
    [property: Description("识别出的文本行内容。")] string Text,
    [property: Description("文本识别置信度（0~1）。")] float Score,
    [property: Description("CTC 解码输出的 token 数量。")] int EmittedCount,
    [property: Description("识别器缩放后的内容宽度。")] int ResizedWidth,
    [property: Description("CTC 时间步数量。")] int TimeSteps,
    [property: Description("实际使用的模型名称（tiny / small / medium）。")] string Model,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] StageElapsedMs ElapsedMs)
{
    [Description("逐字检测框列表；仅当请求字段 characters=true 时返回。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public OcrCharacterDto[]? Characters { get; init; }
}

public sealed record OcrError(
    [property: Description("错误说明。")] string Error);

public sealed record OcrModelList(
    [property: Description("支持的模型列表。")] string[] Models,
    [property: Description("未指定 model 时的默认模型。")] string Default)
{
    [Description("/api/ocr、/api/ocr/recognize、/api/document 可用的 PP-OCRv5 语种（字段 language）。")]
    public string[] Languages { get; init; } = [];

    [Description("字段 characterPreset 可用的白名单预设。")]
    public string[] CharacterPresets { get; init; } = [];
}

public sealed record HealthResponse(
    [property: Description("服务健康状态。")] string Status,
    [property: Description("当前默认模型。")] string DefaultModel,
    [property: Description("已加载到内存的模型列表。")] string[] LoadedModels,
    [property: Description("整页方向分类模型是否已加载到内存。")] bool DocumentOrientationLoaded,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration)
{
    [Description("已加载的 3.0 扩展模型（layout / table / unwarp / seal / 语种代码）。")]
    public string[] LoadedExtensions { get; init; } = [];

    [Description("已加载的整页多语种流水线（v6 检测 + PP-OCRv5 识别），格式为 model:language。")]
    public string[] LoadedLanguagePipelines { get; init; } = [];

    [Description("配置的推理后端（OCR__Backend：Auto / Cpu / Vulkan / Metal）。Auto 时没有可用 GPU 会留在 CPU。")]
    public string Backend { get; init; } = "";
}

public sealed record LayoutRegionDto(
    [property: Description("区域类别（PP-DocLayoutV4 的 25 类之一，如 text、paragraph_title、table、image、seal）。")] string Label,
    [property: Description("类别编号。")] int ClassId,
    [property: Description("置信度（0~1）。")] float Score,
    [property: Description("外接矩形 [x1, y1, x2, y2]（原图像素）。")] int[] Box,
    [property: Description("模型预测的四边形 4 个角点 [[x,y], ...]（左上起顺时针，原图像素，可能略超出图像）。")] float[][] Polygon,
    [property: Description("阅读顺序（从 1 开始）；标题、表格、图片、页眉页脚等不参与排序时为 null。")] int? Order);

public sealed record PageDeformationDto(
    [property: Description("页面旋转角（度，含 90° 的整数倍）。")] float RollDegrees,
    [property: Description("象限（90° 倍数）判断的置信度（0~1）；低于 0.9 时不做矫正。")] float QuadrantConfidence,
    [property: Description("剪切角（度）。")] float ShearDegrees,
    [property: Description("水平方向透视（梯形）系数。")] float KeystoneX,
    [property: Description("垂直方向透视（梯形）系数。")] float KeystoneY);

public sealed record PageCorrectionDto(
    [property: Description("none：直接裁剪；quarter_turn：裁剪后无损旋转 90° 的倍数；homography：每个区域经页面单应矩阵重采样拉正。")] string Kind,
    [property: Description("quarter_turn 时每个裁剪图逆时针旋转的 90° 次数（1~3），否则为 0。")] int QuarterTurns,
    [property: Description("homography 时的 3×3 页面单应矩阵（行主序，原图像素到矫正后像素），否则为 null。")] double[]? Homography);

public sealed record LayoutResponse(
    [property: Description("输入图片宽度。")] int Width,
    [property: Description("输入图片高度。")] int Height,
    [property: Description("按阅读顺序排列的区域列表。")] LayoutRegionDto[] Regions,
    [property: Description("模型估计的页面形变。")] PageDeformationDto Deformation,
    [property: Description("按形变规划的区域矫正方式（PaddleOCR-VL 的默认阈值）。")] PageCorrectionDto Correction,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] StageElapsedMs ElapsedMs);

public sealed record TableCellDto(
    [property: Description("单元格外接矩形 [x1, y1, x2, y2]（原图像素）。")] int[] Box);

public sealed record TableResponse(
    [property: Description("表格类型：Wired（有线表）或 Wireless（无线表）。")] string Type,
    [property: Description("表格分类置信度（0~1）。")] float TypeScore,
    [property: Description("结构识别置信度（0~1）。")] float StructureScore,
    [property: Description("合并 OCR 文本后的完整 HTML 表格。")] string Html,
    [property: Description("只含结构 token 的 HTML 骨架。")] string StructureHtml,
    [property: Description("单元格列表（与结构 token 中的 <td> 顺序一致）。")] TableCellDto[] Cells,
    [property: Description("参与合并的 OCR 文本行数。")] int OcrLines,
    [property: Description("用于 OCR 的模型（tiny / small / medium）。")] string Model,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] StageElapsedMs ElapsedMs);

public sealed record SealLineDto(
    [property: Description("印章上的一段文字（弧形文字已拉直后识别）。")] string Text,
    [property: Description("识别置信度（0~1）。")] float Score,
    [property: Description("检测置信度（0~1）。")] float DetectionScore,
    [property: Description("文字区域轮廓 [[x,y], ...]（原图像素）。")] float[][] Polygon);

public sealed record SealResponse(
    [property: Description("检测到的印章文字区域列表。")] SealLineDto[] Lines,
    [property: Description("识别用的模型（tiny / small / medium）。")] string Model,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] StageElapsedMs ElapsedMs);

public sealed record UnwarpResponse(
    [property: Description("展平后的图片（JPEG）。")] ProcessedImageDto Image,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] StageElapsedMs ElapsedMs);

public sealed record DocumentLineDto(
    [property: Description("文本行内容。")] string Text,
    [property: Description("识别置信度（0~1）。")] float Score,
    [property: Description("文本行 4 个顶点坐标（相对区域裁剪图）。")] float[][] Box);

public sealed record DocumentTableDto(
    [property: Description("表格类型：Wired（有线表）或 Wireless（无线表）。")] string Type,
    [property: Description("表格分类置信度（0~1）。")] float TypeScore,
    [property: Description("结构识别置信度（0~1）。")] float StructureScore,
    [property: Description("合并 OCR 文本后的完整 HTML 表格。")] string Html,
    [property: Description("单元格外接矩形（相对区域裁剪图）。")] TableCellDto[] Cells);

public sealed record DocumentRegionDto(
    [property: Description("区域类别（PP-DocLayoutV4 的 25 类之一）。")] string Label,
    [property: Description("处理方式：text（OCR）、table（表格识别）、seal（印章识别）、skipped（图片、图表、公式等不识别，或区域为空）。")] string Kind,
    [property: Description("阅读顺序（从 1 开始）；不参与排序的区域为 null。")] int? Order,
    [property: Description("版面检测置信度（0~1）。")] float Score,
    [property: Description("外接矩形 [x1, y1, x2, y2]（处理后整页的像素坐标）。")] int[] Box,
    [property: Description("区域四边形角点 [[x,y], ...]（处理后整页的像素坐标）。")] float[][] Polygon)
{
    [Description("区域文字（text / table / seal）。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Text { get; init; }

    [Description("文字区域的逐行结果。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public DocumentLineDto[]? Lines { get; init; }

    [Description("表格区域的识别结果。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public DocumentTableDto? Table { get; init; }

    [Description("印章区域的文字。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public SealLineDto[]? Seal { get; init; }
}

public sealed record DocumentElapsedMs(
    [property: Description("图片解码耗时（毫秒）。")] double Decode,
    [property: Description("整页方向分类与旋转耗时（毫秒）；未启用时为 null。")] double? Orientation,
    [property: Description("文档展平耗时（毫秒）；未启用时为 null。")] double? Unwarp,
    [property: Description("版面分析耗时（毫秒）。")] double Layout,
    [property: Description("各区域裁剪与识别耗时（毫秒，含首次加载模型）。")] double Regions,
    [property: Description("请求总耗时（毫秒）。")] double Total);

public sealed record DocumentResponse(
    [property: Description("处理后（扶正 / 展平后）的页面宽度。")] int Width,
    [property: Description("处理后的页面高度。")] int Height,
    [property: Description("按阅读顺序拼接的所有区域文字。")] string Text,
    [property: Description("区域列表：先按阅读顺序，再是不参与排序的区域。")] DocumentRegionDto[] Regions,
    [property: Description("模型估计的页面形变。")] PageDeformationDto Deformation,
    [property: Description("区域裁剪采用的矫正方式。")] PageCorrectionDto Correction,
    [property: Description("OCR 模型（tiny / small / medium）。")] string Model,
    [property: Description("服务编译配置（Release / Debug）。")] string BuildConfiguration,
    [property: Description("各阶段耗时统计（毫秒）。")] DocumentElapsedMs ElapsedMs)
{
    [Description("识别用的 PP-OCRv5 语种代码；null 表示中文 PP-OCRv6。")]
    public string? Language { get; init; }

    [Description("整页方向分类结果；仅当启用 documentOrientation 时返回。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public OcrDocumentOrientationDto? DocumentOrientation { get; init; }

    [Description("旋转或展平后实际参与分析的页面（JPEG）；页面未变化时不返回。坐标都相对这张图。")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ProcessedImageDto? ProcessedImage { get; init; }
}
