using System.ComponentModel;

namespace SimdCodecs.AspNetCore;

internal sealed class ImageUpload
{
    [Description("待处理的图片文件（支持 JPEG / PNG / WebP / BMP / GIF / TIFF 等）。")]
    public IFormFile? File { get; init; }
}

internal sealed class DetectUpload
{
    [Description("待检测的图片文件（支持 JPEG / PNG / WebP / BMP / GIF / TIFF 等）。")]
    public IFormFile? File { get; init; }

    [Description("模型名称：tiny（默认）、small 或 medium。不传则使用服务端配置的默认模型。")]
    public string? Model { get; init; }
}

internal sealed class RecognizeUpload
{
    [Description("待识别的单行裁剪图片文件（支持 JPEG / PNG / WebP / BMP / GIF / TIFF 等）。")]
    public IFormFile? File { get; init; }

    [Description("模型名称：tiny（默认）、small 或 medium。不传则使用服务端配置的默认模型。")]
    public string? Model { get; init; }

    [Description("为 true 时返回单字框。不传则响应中不含 characters。")]
    public bool Characters { get; init; }

    [Description("PP-OCRv5 语种：korean、eslav、cyrillic、arabic、th、el、devanagari、ta、te、latin、en。传入时忽略 model；不传则使用 OCR__DefaultLanguage（空则用中文模型）；zh 强制用中文模型。")]
    public string? Language { get; init; }

    [Description("白名单预设：digits（0-9）或 ascii（可打印 ASCII）。不能和 allowedCharacters 同时传。")]
    public string? CharacterPreset { get; init; }

    [Description("白名单：只允许输出这些字符（最长 20000 字符）。")]
    public string? AllowedCharacters { get; init; }

    [Description("黑名单：永远不输出这些字符（最长 20000 字符），可与白名单同时使用。")]
    public string? BlockedCharacters { get; init; }
}

internal sealed class UnwarpUpload
{
    [Description("待展平的文档照片（支持 JPEG / PNG / WebP / BMP / GIF / TIFF 等）。")]
    public IFormFile? File { get; init; }

    [Description("输出格式：png（默认）、jpeg，或 json（JPEG base64 + 耗时）。")]
    public string? Format { get; init; }
}

internal sealed class OcrUpload
{
    [Description("待识别的图片文件（支持 JPEG / PNG / WebP / BMP / GIF / TIFF 等）。")]
    public IFormFile? File { get; init; }

    [Description("模型名称：tiny（默认）、small 或 medium。不传则使用服务端配置的默认模型。")]
    public string? Model { get; init; }

    [Description("为 true 时每一行返回单字框。不传则响应中不含 characters。")]
    public bool Characters { get; init; }

    [Description("为 true 时先执行 0°/90°/180°/270° 整页方向检测并自动旋转扶正后再识别；不传则使用服务端默认配置（默认 false）。")]
    public bool? DocumentOrientation { get; init; }

    [Description("为 true 时（方向校正之后）先用 UVDoc 展平再识别；坐标相对响应里的 processedImage。")]
    public bool Unwarp { get; init; }

    [Description("PP-OCRv5 语种：korean、eslav、cyrillic、arabic、th、el、devanagari、ta、te、latin、en，用 model 的 v6 检测 + 该语种识别；zh 为中文 v6；不传则使用 OCR__DefaultLanguage（空则为 zh）。")]
    public string? Language { get; init; }

    [Description("白名单预设：digits（0-9）或 ascii（可打印 ASCII）。不能和 allowedCharacters 同时传。")]
    public string? CharacterPreset { get; init; }

    [Description("白名单：只允许输出这些字符（最长 20000 字符）。")]
    public string? AllowedCharacters { get; init; }

    [Description("黑名单：永远不输出这些字符（最长 20000 字符），可与白名单同时使用。")]
    public string? BlockedCharacters { get; init; }
}
