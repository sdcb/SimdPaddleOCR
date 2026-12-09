using Microsoft.Extensions.Primitives;
using SimdPaddleOCR.Server.Inference;

namespace SimdPaddleOCR.Server.Hosting;

public enum OptionKind { Boolean, String, Choice }

/// <summary>One request option, as a form field and a query parameter. Drives parsing and the OpenAPI document.</summary>
public sealed record OptionField(string Name, OptionKind Kind, string Description, string[]? Values = null, string? Default = null, int? MaxLength = null);

/// <summary>Options of an inference endpoint, parsed from form fields or the query string.</summary>
public interface IRequestOptions<TSelf> where TSelf : IRequestOptions<TSelf>
{
    static abstract OptionField[] Fields { get; }
    static abstract TSelf Parse(OptionReader reader);
}

/// <summary>
/// Reads option values (case-insensitive names) and collects one message list per invalid field.
/// Unknown and repeated fields are errors, so a misspelled option never goes unnoticed.
/// </summary>
public sealed class OptionReader
{
    private readonly Dictionary<string, string> _values = new(StringComparer.Ordinal);
    private readonly Dictionary<string, List<string>> _errors = new(StringComparer.Ordinal);

    public OptionReader(IEnumerable<KeyValuePair<string, StringValues>> values, OptionField[] fields, ServerOptions defaults)
    {
        Defaults = defaults;
        foreach (var (key, value) in values)
        {
            OptionField? field = fields.FirstOrDefault(f => f.Name.Equals(key, StringComparison.OrdinalIgnoreCase));
            if (field is null)
            {
                AddError(key, $"Unknown field. Allowed fields: {(fields.Length == 0 ? "none" : string.Join(", ", fields.Select(f => f.Name)))}.");
                continue;
            }
            if (value.Count != 1 || _values.ContainsKey(field.Name))
            {
                AddError(field.Name, "Specified more than once.");
                continue;
            }
            _values[field.Name] = value[0] ?? "";
        }
    }

    public ServerOptions Defaults { get; }

    public bool HasErrors => _errors.Count > 0;

    public Dictionary<string, string[]> Errors => _errors.ToDictionary(e => e.Key, e => e.Value.ToArray(), StringComparer.Ordinal);

    public void AddError(string field, string message)
    {
        if (!_errors.TryGetValue(field, out List<string>? list)) _errors[field] = list = [];
        list.Add(message);
    }

    /// <summary>The raw value; null when absent. An empty value counts as absent.</summary>
    public string? Raw(string name) => _values.TryGetValue(name, out string? v) && v.Length > 0 ? v : null;

    public bool Bool(string name, bool defaultValue) => NullableBool(name) ?? defaultValue;

    public bool? NullableBool(string name)
    {
        string? raw = Raw(name)?.Trim();
        if (raw is null) return null;
        if (raw is "1" || raw.Equals("true", StringComparison.OrdinalIgnoreCase)) return true;
        if (raw is "0" || raw.Equals("false", StringComparison.OrdinalIgnoreCase)) return false;
        AddError(name, "Must be true or false.");
        return null;
    }

    public string Choice(string name, string[] allowed, string defaultValue)
    {
        string? raw = Raw(name)?.Trim().ToLowerInvariant();
        if (raw is null) return defaultValue;
        if (allowed.Contains(raw)) return raw;
        AddError(name, $"Must be one of {string.Join(", ", allowed)}.");
        return defaultValue;
    }

    public string? Text(string name, int maxLength)
    {
        string? raw = Raw(name);
        if (raw is not null && raw.Length > maxLength)
        {
            AddError(name, $"At most {maxLength} characters.");
            return null;
        }
        return raw;
    }

    /// <summary><c>model</c>: tiny, small or medium; defaults to <c>OCR:DefaultModel</c>.</summary>
    public string Model() => Choice("model", ModelCatalog.OcrModels, Defaults.DefaultModel.Trim().ToLowerInvariant());

    /// <summary><c>language</c>: zh or a PP-OCRv5 code; defaults to <c>OCR:DefaultLanguage</c>.</summary>
    public string Language()
    {
        ModelCatalog.TryNormalizeLanguage(Defaults.DefaultLanguage, out string fallback);
        string? raw = Raw("language");
        if (raw is null) return fallback;
        if (ModelCatalog.TryNormalizeLanguage(raw, out string code)) return code;
        AddError("language", $"Must be one of {string.Join(", ", ModelCatalog.LanguageCodes)}.");
        return fallback;
    }
}
