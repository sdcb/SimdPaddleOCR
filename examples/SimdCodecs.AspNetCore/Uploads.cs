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

    [Description("PP-OCRv5 语种：korean、eslav、cyrillic、arabic、th、el、devanagari、ta、te、latin、en。传入时忽略 model；不传则使用 OCR__DefaultLanguage（空则用中文模型）。")]
    public string? Language { get; init; }
}

internal sealed class UnwarpUpload
{
    [Description("待展平的文档照片（支持 JPEG / PNG / WebP / BMP / GIF / TIFF 等）。")]
    public IFormFile? File { get; init; }

    [Description("输出格式：png（默认）或 jpeg。")]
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
}
