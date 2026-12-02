namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Right-to-left text support for recognition models that read a line left to right (CTC): their output
/// is in visual order. PaddleX passes the Arabic model's output through <c>bidi.get_display</c>, which
/// turns that visual string into logical (reading / storage) order; <see cref="VisualToLogical"/> does
/// the same with a compact implementation of the Unicode Bidirectional Algorithm (paragraph level from
/// the first strong character, weak / neutral resolution, implicit levels, reordering; no explicit
/// embeddings and no mirroring).
/// </summary>
public static class PaddleOcrBidi
{
    private enum C : byte { L, R, AL, EN, AN, ES, ET, CS, NSM, WS, ON }

    /// <summary>True when <paramref name="text"/> contains a right-to-left character (Hebrew, Arabic, Syriac, Thaana, NKo, ...).</summary>
    public static bool HasRightToLeft(string text)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        foreach (char ch in text)
        {
            C c = Classify(ch);
            if (c is C.R or C.AL) return true;
        }
        return false;
    }

    /// <summary>
    /// Reorders a visual-order string (as a CTC recognizer emits it) into logical order; strings without
    /// right-to-left characters come back unchanged.
    /// </summary>
    public static string VisualToLogical(string text)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        if (text.Length == 0 || !HasRightToLeft(text)) return text;
        int n = text.Length;
        C[] types = new C[n];
        for (int i = 0; i < n; i++) types[i] = Classify(text[i]);

        // P2/P3: paragraph level from the first strong character
        int paragraph = 0;
        foreach (C t in types)
        {
            if (t == C.L) { paragraph = 0; break; }
            if (t is C.R or C.AL) { paragraph = 1; break; }
        }
        C sos = paragraph == 1 ? C.R : C.L;

        // W1: NSM takes the previous type
        for (int i = 0; i < n; i++) if (types[i] == C.NSM) types[i] = i == 0 ? sos : types[i - 1];
        // W2: EN after AL becomes AN; W3: AL -> R
        C lastStrong = sos;
        for (int i = 0; i < n; i++)
        {
            if (types[i] is C.L or C.R or C.AL) lastStrong = types[i];
            else if (types[i] == C.EN && lastStrong == C.AL) types[i] = C.AN;
        }
        for (int i = 0; i < n; i++) if (types[i] == C.AL) types[i] = C.R;
        // W4: single separators between numbers
        for (int i = 1; i < n - 1; i++)
        {
            if (types[i] == C.ES && types[i - 1] == C.EN && types[i + 1] == C.EN) types[i] = C.EN;
            else if (types[i] == C.CS && types[i - 1] == types[i + 1] && types[i - 1] is C.EN or C.AN) types[i] = types[i - 1];
        }
        // W5: terminators next to EN
        for (int i = 0; i < n; i++)
        {
            if (types[i] != C.ET) continue;
            int j = i;
            while (j < n && types[j] == C.ET) j++;
            bool en = (i > 0 && types[i - 1] == C.EN) || (j < n && types[j] == C.EN);
            if (en) for (int k = i; k < j; k++) types[k] = C.EN;
            i = j - 1;
        }
        // W6: remaining separators / terminators are neutral; W7: EN after L-context becomes L
        for (int i = 0; i < n; i++) if (types[i] is C.ES or C.ET or C.CS) types[i] = C.ON;
        lastStrong = sos;
        for (int i = 0; i < n; i++)
        {
            if (types[i] is C.L or C.R) lastStrong = types[i];
            else if (types[i] == C.EN && lastStrong == C.L) types[i] = C.L;
        }
        // N1/N2: neutrals between same-direction strong types take it, otherwise the embedding direction
        for (int i = 0; i < n; i++)
        {
            if (types[i] is not (C.WS or C.ON)) continue;
            int j = i;
            while (j < n && types[j] is C.WS or C.ON) j++;
            C before = i == 0 ? sos : Strong(types[i - 1]);
            C after = j == n ? sos : Strong(types[j]);
            C resolved = before == after ? before : sos;
            for (int k = i; k < j; k++) types[k] = resolved;
            i = j - 1;
        }
        // I1/I2: implicit levels
        int[] levels = new int[n];
        for (int i = 0; i < n; i++)
        {
            C t = types[i];
            if (paragraph == 0) levels[i] = t == C.R ? 1 : t is C.AN or C.EN ? 2 : 0;
            else levels[i] = t is C.L or C.EN or C.AN ? 2 : 1;
        }
        // L1: trailing whitespace goes back to the paragraph level
        for (int i = n - 1; i >= 0 && IsWhitespace(text[i]); i--) levels[i] = paragraph;
        // L2: reverse runs from the highest level down to the lowest odd level
        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        int max = levels.Max(), minOdd = levels.Where(l => l % 2 == 1).DefaultIfEmpty(max + 1).Min();
        for (int level = max; level >= minOdd; level--)
        {
            for (int i = 0; i < n; i++)
            {
                if (levels[order[i]] < level) continue;
                int j = i;
                while (j < n && levels[order[j]] >= level) j++;
                Array.Reverse(order, i, j - i);
                i = j - 1;
            }
        }
        char[] result = new char[n];
        for (int i = 0; i < n; i++) result[i] = text[order[i]];
        return KeepSurrogatePairs(new string(result));
    }

    private static C Strong(C t) => t is C.EN or C.AN ? C.R : t;

    private static bool IsWhitespace(char ch) => ch is ' ' or '\t' or ' ' or '　';

    private static string KeepSurrogatePairs(string s)
    {
        // reversal flips surrogate pairs; swap them back
        char[] a = s.ToCharArray();
        for (int i = 0; i + 1 < a.Length; i++)
            if (char.IsLowSurrogate(a[i]) && char.IsHighSurrogate(a[i + 1]))
            {
                (a[i], a[i + 1]) = (a[i + 1], a[i]);
                i++;
            }
        return new string(a);
    }

    private static C Classify(char ch)
    {
        if (ch >= '0' && ch <= '9') return C.EN;
        if (ch is '+' or '-') return C.ES;
        if (ch is '#' or '$' or '%' or '°' or '¢' or '£' or '¥' or '€') return C.ET;
        if (ch is ',' or '.' or ':' or '/' or '،') return C.CS;
        if (ch is ' ' or '\t' or '　' or ' ') return C.WS;
        if (ch >= '٠' && ch <= '٩') return C.AN; // Arabic-Indic digits
        if (ch >= '۰' && ch <= '۹') return C.EN; // Extended Arabic-Indic digits
        if (ch == '٫' || ch == '٬') return C.AN;
        if ((ch >= 'ً' && ch <= 'ٟ') || ch == 'ٰ' || (ch >= 'ۖ' && ch <= 'ۭ' && ch != '۝' && ch != '۞' && ch != 'ۥ' && ch != 'ۦ' && ch != '۩')
            || (ch >= '֑' && ch <= 'ֽ') || (ch >= '̀' && ch <= 'ͯ')) return C.NSM;
        if ((ch >= '֐' && ch <= '׿') || (ch >= '߀' && ch <= '࡟') || (ch >= 'יִ' && ch <= 'ﭏ')) return C.R;
        if ((ch >= '؀' && ch <= '޿') || (ch >= 'ࡠ' && ch <= 'ࣿ') || (ch >= 'ﭐ' && ch <= '﷿') || (ch >= 'ﹰ' && ch <= '﻿')) return C.AL;
        if (char.IsLetter(ch) || char.IsDigit(ch)) return C.L;
        if (char.GetUnicodeCategory(ch) == System.Globalization.UnicodeCategory.NonSpacingMark) return C.NSM;
        return C.ON;
    }
}

/// <summary>
/// How <see cref="PaddleOcrRecognizer"/> orders right-to-left text. CTC models read a line left to
/// right, so their raw output is in visual order.
/// </summary>
public enum PaddleOcrBidiMode
{
    /// <summary>
    /// <see cref="VisualToLogical"/> when the dictionary contains right-to-left letters (Arabic,
    /// Persian, Urdu, Hebrew, ...), otherwise <see cref="None"/>.
    /// </summary>
    Auto = 0,
    /// <summary>Text is returned in the order the model emits it (visual, left to right).</summary>
    None = 1,
    /// <summary>
    /// Text is reordered from visual to logical (reading / storage) order with
    /// <see cref="PaddleOcrBidi.VisualToLogical"/>, as PaddleX does for the Arabic model.
    /// <see cref="PaddleOcrRecognitionResult.CtcSpans"/> stay in visual order.
    /// </summary>
    VisualToLogical = 2,
}
