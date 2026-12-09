using SimdPaddleOCR.Server.Contracts;

namespace SimdPaddleOCR.Server.Inference;

/// <summary>Static facts about the models this server ships: ids, names and the recognition languages.</summary>
public static class ModelCatalog
{
    public static readonly string[] OcrModels = ["tiny", "small", "medium"];

    /// <summary>Recognition languages; <c>zh</c> is the PP-OCRv6 model of the chosen OCR model, the rest are PP-OCRv5.</summary>
    public static readonly LanguageInfo[] Languages =
    [
        new("zh", "Chinese, English, Japanese (PP-OCRv6)", "中文"),
        new("en", "English", "English"),
        new("latin", "Latin script (French, German, Spanish, …)", "Latina"),
        new("korean", "Korean", "한국어"),
        new("eslav", "East Slavic (Russian, Belarusian, Ukrainian)", "Русский · Беларуская · Українська"),
        new("cyrillic", "Cyrillic script", "Кириллица"),
        new("arabic", "Arabic script (Arabic, Persian, Urdu, …)", "العربية"),
        new("th", "Thai", "ไทย"),
        new("el", "Greek", "Ελληνικά"),
        new("devanagari", "Devanagari (Hindi, Marathi, Nepali, …)", "देवनागरी"),
        new("ta", "Tamil", "தமிழ்"),
        new("te", "Telugu", "తెలుగు"),
    ];

    public static readonly string[] LanguageCodes = [.. Languages.Select(l => l.Code)];

    /// <summary>PP-OCRv5 language codes, each a loadable model id.</summary>
    public static readonly string[] V5Languages = [.. LanguageCodes.Where(c => c != "zh")];

    public static readonly string[] StageModels = ["orientation", "layout", "table", "seal", "unwarp"];

    /// <summary>Every id accepted by <c>OCR:Preload</c> and <c>POST /api/v1/models/{id}/load</c>.</summary>
    public static readonly string[] ModelIds = [.. OcrModels, .. StageModels, .. V5Languages];

    public static bool TryNormalizeLanguage(string? value, out string code)
    {
        code = value?.Trim().ToLowerInvariant() ?? "";
        if (code is "ch") code = "zh";
        return LanguageCodes.Contains(code);
    }

    public static bool IsModelId(string id) => ModelIds.Contains(id);

    public static bool TryParsePreload(string? value, out string[] ids, out string? error)
    {
        ids = [];
        error = null;
        if (string.IsNullOrWhiteSpace(value)) return true;
        string[] tokens = value.Split([',', ';', ' '], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (tokens.Any(t => t.Equals("all", StringComparison.OrdinalIgnoreCase)))
        {
            ids = ModelIds;
            return true;
        }
        List<string> list = [];
        foreach (string token in tokens)
        {
            string id = token.ToLowerInvariant();
            if (!IsModelId(id))
            {
                error = $"OCR:Preload entry '{token}' must be one of {string.Join(", ", ModelIds)} or all.";
                return false;
            }
            if (!list.Contains(id)) list.Add(id);
        }
        ids = [.. list];
        return true;
    }
}
