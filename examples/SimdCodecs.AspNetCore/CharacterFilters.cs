using System.Collections.Concurrent;
using Sdcb.SimdPaddleOCR;

namespace SimdCodecs.AspNetCore;

/// <summary>
/// Turns the <c>characterPreset</c> / <c>allowedCharacters</c> / <c>blockedCharacters</c> form fields into a
/// <see cref="PaddleOcrCharacterFilter"/>. Recognizers cache the prepared filter per instance, so equal
/// requests reuse one instance from a small cache instead of creating a new one each time.
/// </summary>
internal static class CharacterFilters
{
    public const int MaxLength = 20_000;
    public static readonly string[] Presets = ["digits", "ascii"];
    private const int MaxCached = 64;
    private static readonly ConcurrentDictionary<(string? Allowed, string? Blocked), PaddleOcrCharacterFilter> Cache = new();

    /// <summary>Null filter means "no restriction"; a non-null error is a 400 message.</summary>
    public static bool TryResolve(string? preset, string? allowed, string? blocked,
        out PaddleOcrCharacterFilter? filter, out string? error)
    {
        filter = null;
        error = null;
        if (string.IsNullOrEmpty(allowed)) allowed = null;
        if (string.IsNullOrEmpty(blocked)) blocked = null;
        if ((allowed?.Length ?? 0) > MaxLength || (blocked?.Length ?? 0) > MaxLength)
        {
            error = $"allowedCharacters / blockedCharacters 最长 {MaxLength} 个字符。";
            return false;
        }

        PaddleOcrCharacterFilter? basis = null;
        switch (preset?.Trim().ToLowerInvariant())
        {
            case null or "" or "none": break;
            case "digits": basis = PaddleOcrCharacterFilter.Digits; break;
            case "ascii": basis = PaddleOcrCharacterFilter.PrintableAscii; break;
            default:
                error = $"characterPreset 必须是 none、{string.Join("、", Presets)} 之一。";
                return false;
        }
        if (basis is not null && allowed is not null)
        {
            error = "characterPreset 和 allowedCharacters 只能传一个。";
            return false;
        }

        if (basis is not null && blocked is null)
        {
            filter = basis;
            return true;
        }
        allowed ??= basis?.Allowed;
        if (allowed is null && blocked is null) return true;

        if (Cache.TryGetValue((allowed, blocked), out PaddleOcrCharacterFilter? cached))
        {
            filter = cached;
            return true;
        }
        filter = new PaddleOcrCharacterFilter(allowed, blocked);
        if (Cache.Count < MaxCached) filter = Cache.GetOrAdd((allowed, blocked), filter);
        return true;
    }

    public static PaddleOcrRunOptions? ToRunOptions(PaddleOcrCharacterFilter? filter, bool characters) =>
        filter is null && !characters ? null : new PaddleOcrRunOptions { CharacterFilter = filter, ReturnCtcAlignment = characters };
}
