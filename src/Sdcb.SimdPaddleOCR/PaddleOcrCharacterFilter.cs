namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Restricts which characters CTC decoding may emit, e.g. digits only for amounts or phone numbers.
/// Classes that are not allowed are removed before the per-frame argmax (the CTC blank is always kept),
/// so the decoder picks the best allowed character instead of a look-alike from the full dictionary
/// (0 / O / 口, 1 / l / I / 丨, full-width / half-width punctuation).
/// <para>
/// A dictionary label is allowed when every character of it is in <see cref="Allowed"/> (null allows
/// everything) and none of its characters is in <see cref="Blocked"/>. Labels with several UTF-16 units
/// (surrogate pairs, Devanagari clusters) need all of their units allowed; the CTC space token counts as
/// <c>' '</c>.
/// </para>
/// <para>
/// Scores are renormalized over the allowed classes: each emitted character's probability is the softmax
/// over the allowed classes and the blank only, as if the other logits were −∞. A filtered
/// <see cref="PaddleOcrRecognitionResult.Score"/> can therefore be high even when the unfiltered model
/// preferred a character outside the filter.
/// </para>
/// Immutable and thread-safe. The recognizer prepares a filter once per instance and caches the result,
/// so reuse one instance instead of creating a new one per call.
/// </summary>
public sealed class PaddleOcrCharacterFilter
{
    /// <summary>No filtering. Pass it in <see cref="PaddleOcrRunOptions.CharacterFilter"/> to turn off a recognizer's default filter for one call.</summary>
    public static PaddleOcrCharacterFilter None { get; } = new(null, null);

    /// <param name="allowed">Characters that may be emitted; null allows every character.</param>
    /// <param name="blocked">Characters that may never be emitted; null or empty blocks nothing.</param>
    public PaddleOcrCharacterFilter(string? allowed = null, string? blocked = null)
    {
        Allowed = allowed;
        Blocked = string.IsNullOrEmpty(blocked) ? null : blocked;
    }

    /// <summary>Characters that may be emitted, or null for no white list.</summary>
    public string? Allowed { get; }

    /// <summary>Characters that may never be emitted, or null for no black list.</summary>
    public string? Blocked { get; }

    /// <summary>True when the filter restricts nothing.</summary>
    public bool IsNone => Allowed is null && Blocked is null;

    /// <summary>Digits <c>0-9</c>.</summary>
    public static PaddleOcrCharacterFilter Digits { get; } = new("0123456789");

    /// <summary>Printable ASCII, U+0020 to U+007E (English letters, digits, ASCII punctuation, space).</summary>
    public static PaddleOcrCharacterFilter PrintableAscii { get; } =
        new(new string(Enumerable.Range(0x20, 0x7F - 0x20).Select(static c => (char)c).ToArray()));
}

/// <summary>Per-call options of <see cref="PaddleOcrAll.Run(ReadOnlySpan{byte}, int, int, int, ImagePixelFormat, PaddleOcrRunOptions)"/> and <see cref="PaddleOcrRecognizer.Recognize(ReadOnlySpan{byte}, int, int, int, ImagePixelFormat, PaddleOcrRunOptions)"/>.</summary>
public sealed class PaddleOcrRunOptions
{
    /// <summary>
    /// Keep one <see cref="PaddleOcrCtcSpan"/> per emitted token (<see cref="PaddleOcrLine.CtcSpans"/>,
    /// <see cref="PaddleOcrRecognitionResult.CtcSpans"/>), needed by <c>EstimateCharacterBoxes</c>. It does not
    /// change the graph, the session or the tensor shape. False leaves the spans null and allocates nothing.
    /// </summary>
    public bool ReturnCtcAlignment { get; init; }

    /// <summary>Shared instance for the obsolete <c>bool returnCtcAlignment</c> overloads.</summary>
    internal static readonly PaddleOcrRunOptions CtcAlignment = new() { ReturnCtcAlignment = true };

    /// <summary>
    /// Character filter for this call. Null uses <see cref="PaddleOcrRecognizerOptions.CharacterFilter"/>;
    /// <see cref="PaddleOcrCharacterFilter.None"/> turns that default off for this call.
    /// </summary>
    public PaddleOcrCharacterFilter? CharacterFilter { get; init; }
}
