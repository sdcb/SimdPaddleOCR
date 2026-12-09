using System.ComponentModel;
using System.Text.Json.Serialization;

namespace SimdPaddleOCR.Server.Contracts;

// Geometry convention: polygon is [[x, y], ...] in pixels (4 points for text lines, any count for
// seal / layout outlines); bbox is [x1, y1, x2, y2], the axis-aligned bounds of the polygon.

public sealed record OcrCharacter(
    [property: Description("The character (one CTC token).")] string Text,
    [property: Description("Recognition confidence, 0 to 1.")] float Score,
    [property: Description("Estimated quad of the character, [[x, y] x 4], in reading order (top-left first).")] float[][] Polygon,
    [property: Description("[x1, y1, x2, y2] bounds of polygon.")] float[] Bbox);

public sealed record OcrLine(
    [property: Description("Recognized text of the line.")] string Text,
    [property: Description("Recognition confidence, 0 to 1.")] float Score,
    [property: Description("Text-line quad, [[x, y] x 4]; point 0 is the top-left of the text in reading direction.")] float[][] Polygon,
    [property: Description("[x1, y1, x2, y2] bounds of polygon.")] float[] Bbox,
    [property: Description("Detection confidence, 0 to 1.")] float DetectionScore,
    [property: Description("Rotation applied to the line crop by text-line classification: 0 or 180.")] int Angle,
    [property: Description("Text-line classification confidence, 0 to 1.")] float AngleScore,
    [property: Description("Per-character boxes; present with characters=true.")] OcrCharacter[]? Characters);

public sealed record OcrResponse(
    [property: Description("All lines joined by newlines, in reading order.")] string Text,
    [property: Description("Text lines in reading order.")] OcrLine[] Lines,
    PageInfo Page,
    [property: Description("Detection model: tiny, small or medium.")] string Model,
    [property: Description("Recognition language: zh (PP-OCRv6) or a PP-OCRv5 code.")] string Language,
    Timings Timings);

public sealed record DetectBox(
    [property: Description("Detection confidence, 0 to 1.")] float Score,
    [property: Description("Text-line quad, [[x, y] x 4].")] float[][] Polygon,
    [property: Description("[x1, y1, x2, y2] bounds of polygon.")] float[] Bbox);

public sealed record DetectResponse(
    [property: Description("Detected text lines, top to bottom.")] DetectBox[] Boxes,
    PageInfo Page,
    [property: Description("Detection model: tiny, small or medium.")] string Model,
    Timings Timings);

public sealed record ClassifyResponse(
    [property: Description("Text-line orientation: 0 (upright) or 180 (upside down).")] int Angle,
    [property: Description("Confidence, 0 to 1.")] float Score,
    PageInfo Page,
    Timings Timings);

public sealed record RecognizeResponse(
    [property: Description("Recognized text. Right-to-left scripts are returned in logical order.")] string Text,
    [property: Description("Recognition confidence, 0 to 1.")] float Score,
    [property: Description("Per-character boxes on the input crop; present with characters=true.")] OcrCharacter[]? Characters,
    PageInfo Page,
    [property: Description("Recognition model: tiny, small or medium for zh, otherwise the language code.")] string Model,
    [property: Description("Recognition language: zh (PP-OCRv6) or a PP-OCRv5 code.")] string Language,
    Timings Timings);

public sealed record OrientationResponse(
    [property: Description("Clockwise rotation of the page: 0, 90, 180 or 270. Rotate counter-clockwise by this to make it upright.")] int Degrees,
    [property: Description("Confidence, 0 to 1.")] float Score,
    PageInfo Page,
    Timings Timings);

public sealed record PageDeformation(
    [property: Description("Page rotation in degrees, including multiples of 90.")] float RollDegrees,
    [property: Description("Confidence of the 90-degree quadrant, 0 to 1. Below 0.9 no quarter turn is applied.")] float QuadrantConfidence,
    [property: Description("Shear in degrees.")] float ShearDegrees,
    [property: Description("Horizontal keystone (perspective) coefficient.")] float KeystoneX,
    [property: Description("Vertical keystone (perspective) coefficient.")] float KeystoneY);

public sealed record PageCorrection(
    [property: Description("none: regions are cut out as they are. quarter_turn: each crop is rotated by quarterTurns x 90 degrees counter-clockwise. homography: each region is resampled through the page homography.")] CorrectionKind Kind,
    [property: Description("Counter-clockwise quarter turns for quarter_turn (1 to 3), otherwise 0.")] int QuarterTurns,
    [property: Description("3x3 row-major page homography for homography, otherwise null. It maps pixels of the analyzed page (after orientation correction and unwarping) to the corrected page.")] double[]? Homography);

public enum CorrectionKind { None, QuarterTurn, Homography }

public sealed record LayoutInfo(
    [property: Description("Page deformation estimated by PP-DocLayoutV4.")] PageDeformation? Deformation,
    [property: Description("How regions are corrected when cut out, planned from the deformation with the PaddleOCR-VL thresholds.")] PageCorrection Correction);

public sealed record LayoutRegion(
    [property: Description("One of the 25 PP-DocLayoutV4 classes, e.g. doc_title, paragraph_title, text, table, image, seal, header, footer.")] string Label,
    [property: Description("Class index of label.")] int ClassId,
    [property: Description("Confidence, 0 to 1.")] float Score,
    [property: Description("Reading order starting at 1; null for regions outside the reading flow (headers, footers, images, …).")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.Never)] int? Order,
    [property: Description("Region outline, [[x, y], ...] (may extend slightly past the image).")] float[][] Polygon,
    [property: Description("[x1, y1, x2, y2] bounds of the region.")] float[] Bbox);

public sealed record LayoutResponse(
    [property: Description("Regions in reading order, then the unordered ones.")] LayoutRegion[] Regions,
    LayoutInfo Layout,
    PageInfo Page,
    Timings Timings);

public enum TableType { Wired, Wireless }

public sealed record TableCell(
    [property: Description("Cell outline, [[x, y] x 4].")] float[][] Polygon,
    [property: Description("[x1, y1, x2, y2] bounds of the cell.")] float[] Bbox);

public sealed record TableResponse(
    [property: Description("wired (ruled lines) or wireless.")] TableType Type,
    [property: Description("Table classification confidence, 0 to 1.")] float TypeScore,
    [property: Description("Structure recognition confidence, 0 to 1.")] float StructureScore,
    [property: Description("The table as HTML with the OCR text merged into its cells. Cell text is HTML-escaped; tags are only html, body, table, thead, tbody, tr, td with colspan / rowspan.")] string Html,
    [property: Description("The structure alone, without text.")] string StructureHtml,
    [property: Description("One entry per <td>, in document order.")] TableCell[] Cells,
    [property: Description("All OCR text of the image, line by line.")] string Text,
    PageInfo Page,
    [property: Description("OCR model used for the cell text: tiny, small or medium.")] string Model,
    Timings Timings);

public sealed record SealLine(
    [property: Description("Text of one curved line of the seal, read after straightening it.")] string Text,
    [property: Description("Recognition confidence, 0 to 1.")] float Score,
    [property: Description("Detection confidence, 0 to 1.")] float DetectionScore,
    [property: Description("Outline of the text band, [[x, y], ...].")] float[][] Polygon,
    [property: Description("[x1, y1, x2, y2] bounds of polygon.")] float[] Bbox);

public sealed record SealResponse(
    [property: Description("All seal lines joined by newlines.")] string Text,
    [property: Description("Seal text bands.")] SealLine[] Lines,
    PageInfo Page,
    [property: Description("Recognition model: tiny, small or medium.")] string Model,
    Timings Timings);

public sealed record UnwarpResponse(
    [property: Description("The unwarped page as JPEG, same size as the input.")] EncodedImage Image,
    PageInfo Page,
    Timings Timings);

public enum RegionKind
{
    /// <summary>Read with OCR.</summary>
    Text,
    /// <summary>Read as a table (HTML).</summary>
    Table,
    /// <summary>Read as a seal.</summary>
    Seal,
    /// <summary>Not read: images, charts, formulas, or an empty crop.</summary>
    Skipped,
}

public sealed record CropSize(
    [property: Description("Width of the corrected region crop.")] int Width,
    [property: Description("Height of the corrected region crop.")] int Height);

public sealed record RegionLine(
    [property: Description("Line text.")] string Text,
    [property: Description("Recognition confidence, 0 to 1.")] float Score,
    [property: Description("Line quad in crop coordinates, [[x, y] x 4].")] float[][] Polygon,
    [property: Description("[x1, y1, x2, y2] in crop coordinates.")] float[] Bbox);

public sealed record RegionTable(
    TableType Type,
    float TypeScore,
    float StructureScore,
    [property: Description("Table HTML with the OCR text merged in; cell text is HTML-escaped.")] string Html,
    [property: Description("One entry per <td>, in crop coordinates.")] TableCell[] Cells);

public sealed record DocumentRegion(
    [property: Description("PP-DocLayoutV4 class, e.g. doc_title, paragraph_title, text, table, seal, image.")] string Label,
    [property: Description("How the region was read: text, table, seal or skipped.")] RegionKind Kind,
    [property: Description("Reading order starting at 1; null for regions outside the reading flow.")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.Never)] int? Order,
    [property: Description("Layout confidence, 0 to 1.")] float Score,
    [property: Description("Region outline in page coordinates (see page.coordinateSpace).")] float[][] Polygon,
    [property: Description("[x1, y1, x2, y2] in page coordinates.")] float[] Bbox,
    [property: Description("Text of the region (text, table and seal regions); a text region keeps one OCR line per line.")] string? Text,
    [property: Description("Size of the corrected crop that lines, table cells and seal outlines refer to.")] CropSize? Crop,
    [property: Description("Text lines of a text region, in crop coordinates.")] RegionLine[]? Lines,
    [property: Description("Table of a table region, in crop coordinates.")] RegionTable? Table,
    [property: Description("Seal lines of a seal region, in crop coordinates.")] SealLine[]? Seal);

public sealed record DocumentResponse(
    [property: Description("Text of the page in reading order (tables and captions placed by position; headers, footers and page numbers left out): one paragraph per region, the lines of a text region joined, regions separated by blank lines.")] string Text,
    [property: Description("The page as Markdown: titles as headings, tables as HTML, seals as quotes; headers, footers and page numbers are left out.")] string Markdown,
    [property: Description("Regions in reading order, then the unordered ones.")] DocumentRegion[] Regions,
    LayoutInfo Layout,
    PageInfo Page,
    [property: Description("OCR model: tiny, small or medium.")] string Model,
    [property: Description("Recognition language of text and table regions; seals are always read as Chinese.")] string Language,
    Timings Timings);

// ---- system / models -------------------------------------------------------------------------

public enum ModelKind { Ocr, Language, Orientation, Layout, Table, Seal, Unwarp }

public enum ModelStatus { Unloaded, Loading, Loaded, Failed }

public sealed record ModelInfo(
    [property: Description("Id for OCR:Preload and POST /api/v1/models/{id}/load.")] string Id,
    ModelKind Kind,
    [property: Description("Model name.")] string Name,
    ModelStatus Status,
    [property: Description("Load time of the last successful load.")] double? LoadMs,
    [property: Description("Size of the model files.")] long? SizeBytes,
    [property: Description("Message of the last failed load.")] string? Error);

public sealed record LanguageInfo(
    [property: Description("Value for the language field.")] string Code,
    [property: Description("English name.")] string Name,
    [property: Description("Name in the language itself.")] string NativeName);

public sealed record ModelDefaults(
    [property: Description("OCR:DefaultModel.")] string Model,
    [property: Description("OCR:DefaultLanguage.")] string Language,
    [property: Description("OCR:DefaultOrientation.")] bool Orientation);

public sealed record ModelsResponse(
    ModelInfo[] Models,
    [property: Description("Recognition languages; zh is PP-OCRv6, the rest PP-OCRv5.")] LanguageInfo[] Languages,
    [property: Description("Values for characterPreset.")] string[] CharacterPresets,
    ModelDefaults Defaults);

public sealed record ServerInfo(
    [property: Description("Server version.")] string Version,
    [property: Description("Sdcb.SimdPaddleOCR version.")] string LibraryVersion,
    [property: Description("Release or Debug.")] string Build,
    DateTimeOffset StartedAt,
    double UptimeSeconds,
    [property: Description("Whether startup preloading has finished.")] bool Ready);

public sealed record RuntimeInfo(
    [property: Description(".NET runtime, e.g. .NET 10.0.1.")] string Framework,
    [property: Description("Operating system.")] string Os,
    [property: Description("Process architecture as in runtime identifiers: x64, arm64, …")] string Architecture,
    [property: Description("Whether the process runs in a container.")] bool Container);

public sealed record HardwareInfo(
    [property: Description("CPU model name, when the OS reports it.")] string? CpuName,
    int LogicalCores,
    [property: Description("SIMD instruction sets the inference kernels can use, e.g. AVX2, AVX-512, NEON.")] string[] InstructionSets,
    [property: Description("Configured backend (OCR:Backend): Auto, Cpu, Vulkan or Metal. Auto stays on the CPU when no GPU is available.")] string Backend);

public sealed record MemoryInfo(
    long WorkingSetBytes,
    long PeakWorkingSetBytes,
    [property: Description("Managed heap size.")] long ManagedHeapBytes,
    [property: Description("Memory available to the process (container limit or physical memory).")] long AvailableBytes);

public sealed record LimitsInfo(long MaxUploadBytes, long MaxImagePixels, int MaxConcurrency, int MaxQueue);

public sealed record GateStats(
    [property: Description("Requests running inference now.")] int Active,
    [property: Description("Requests waiting for a slot.")] int Queued,
    long Completed,
    [property: Description("Requests turned away with 503 because the queue was full.")] long Rejected,
    [property: Description("Requests canceled by the client while queued or running.")] long Canceled,
    [property: Description("Requests that failed with an error.")] long Faulted,
    [property: Description("Average inference time of the last 100 requests.")] double AverageMs);

public sealed record SystemResponse(
    ServerInfo Server,
    RuntimeInfo Runtime,
    HardwareInfo Hardware,
    MemoryInfo Memory,
    LimitsInfo Limits,
    GateStats Gate,
    [property: Description("Whether /api requires an API key (OCR:ApiKey).")] bool ApiKeyRequired);

public sealed record HealthResponse(
    [property: Description("ok (live), ready, or starting (still preloading).")] string Status);
