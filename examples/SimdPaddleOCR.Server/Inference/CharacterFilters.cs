using System.Collections.Concurrent;
using Sdcb.SimdPaddleOCR;
using SimdPaddleOCR.Server.Hosting;

namespace SimdPaddleOCR.Server.Inference;

/// <summary>
/// Turns <c>characterPreset</c> / <c>allowedCharacters</c> / <c>blockedCharacters</c> into a
/// <see cref="PaddleOcrCharacterFilter"/>. Recognizers cache the prepared filter per instance, so equal
/// requests share one instance from a small cache instead of building a new one each time.
/// </summary>
internal static class CharacterFilters
{
    public const int MaxLength = 20_000;
    public static readonly string[] Presets = ["none", "digits", "ascii"];
    private const int MaxCached = 64;
    private static readonly ConcurrentDictionary<(string? Allowed, string? Blocked), PaddleOcrCharacterFilter> Cache = new();

    public static readonly OptionField[] Fields =
    [
        new("characterPreset", OptionKind.Choice, "Allow-list preset: digits (0-9) or ascii (printable ASCII). Cannot be combined with allowedCharacters.", Presets, "none"),
        new("allowedCharacters", OptionKind.String, "Allow-list: only these characters may be output.", MaxLength: MaxLength),
        new("blockedCharacters", OptionKind.String, "Block-list: these characters are never output. Can be combined with an allow-list.", MaxLength: MaxLength),
    ];

    /// <summary>Null means no restriction. Errors go to <paramref name="reader"/>.</summary>
    public static PaddleOcrCharacterFilter? Read(OptionReader reader)
    {
        string preset = reader.Choice("characterPreset", Presets, "none");
        string? allowed = reader.Text("allowedCharacters", MaxLength);
        string? blocked = reader.Text("blockedCharacters", MaxLength);

        PaddleOcrCharacterFilter? basis = preset switch
        {
            "digits" => PaddleOcrCharacterFilter.Digits,
            "ascii" => PaddleOcrCharacterFilter.PrintableAscii,
            _ => null,
        };
        if (basis is not null && allowed is not null)
        {
            reader.AddError("allowedCharacters", "Cannot be combined with characterPreset.");
            return null;
        }
        if (basis is not null && blocked is null) return basis;
        allowed ??= basis?.Allowed;
        if (allowed is null && blocked is null) return null;

        if (Cache.TryGetValue((allowed, blocked), out PaddleOcrCharacterFilter? cached)) return cached;
        PaddleOcrCharacterFilter filter = new(allowed, blocked);
        return Cache.Count < MaxCached ? Cache.GetOrAdd((allowed, blocked), filter) : filter;
    }

    public static PaddleOcrRunOptions? ToRunOptions(PaddleOcrCharacterFilter? filter, bool characters) =>
        filter is null && !characters ? null : new PaddleOcrRunOptions { CharacterFilter = filter, ReturnCtcAlignment = characters };
}
