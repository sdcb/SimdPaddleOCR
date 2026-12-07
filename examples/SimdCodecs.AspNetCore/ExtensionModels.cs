using System.Collections.Concurrent;
using Sdcb.SimdPaddleOCR;
using Sdcb.SimdPaddleOCR.Models.ArabicV5;
using Sdcb.SimdPaddleOCR.Models.CyrillicV5;
using Sdcb.SimdPaddleOCR.Models.DevanagariV5;
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;
using Sdcb.SimdPaddleOCR.Models.DocumentUnwarping;
using Sdcb.SimdPaddleOCR.Models.EastSlavicV5;
using Sdcb.SimdPaddleOCR.Models.EnglishV5;
using Sdcb.SimdPaddleOCR.Models.GreekV5;
using Sdcb.SimdPaddleOCR.Models.KoreanV5;
using Sdcb.SimdPaddleOCR.Models.LatinV5;
using Sdcb.SimdPaddleOCR.Models.SealDetection;
using Sdcb.SimdPaddleOCR.Models.TableClassification;
using Sdcb.SimdPaddleOCR.Models.TableStructure;
using Sdcb.SimdPaddleOCR.Models.TamilV5;
using Sdcb.SimdPaddleOCR.Models.TeluguV5;
using Sdcb.SimdPaddleOCR.Models.ThaiV5;

namespace SimdCodecs.AspNetCore;

/// <summary>
/// The 3.0 extension models (layout, table, unwarping, seal, PP-OCRv5 languages), each loaded on first use.
/// </summary>
public sealed class ExtensionModels : IDisposable
{
    /// <summary>Names accepted by <c>OCR:PreloadExtensions</c> besides the language codes.</summary>
    public static readonly string[] Stages = ["layout", "table", "unwarp", "seal"];

    private static readonly Dictionary<string, (Func<Stream> Model, Func<Stream> Dictionary)> LanguageModels =
        new(StringComparer.Ordinal)
        {
            ["korean"] = (KoreanV5Model.OpenRead, KoreanV5Model.OpenDictionary),
            ["eslav"] = (EastSlavicV5Model.OpenRead, EastSlavicV5Model.OpenDictionary),
            ["cyrillic"] = (CyrillicV5Model.OpenRead, CyrillicV5Model.OpenDictionary),
            ["arabic"] = (ArabicV5Model.OpenRead, ArabicV5Model.OpenDictionary),
            ["th"] = (ThaiV5Model.OpenRead, ThaiV5Model.OpenDictionary),
            ["el"] = (GreekV5Model.OpenRead, GreekV5Model.OpenDictionary),
            ["devanagari"] = (DevanagariV5Model.OpenRead, DevanagariV5Model.OpenDictionary),
            ["ta"] = (TamilV5Model.OpenRead, TamilV5Model.OpenDictionary),
            ["te"] = (TeluguV5Model.OpenRead, TeluguV5Model.OpenDictionary),
            ["latin"] = (LatinV5Model.OpenRead, LatinV5Model.OpenDictionary),
            ["en"] = (EnglishV5Model.OpenRead, EnglishV5Model.OpenDictionary),
        };

    /// <summary>PP-OCRv5 language codes for <c>/api/ocr/recognize</c> (<c>language</c>).</summary>
    public static readonly string[] Languages = [.. LanguageModels.Keys];

    private readonly OcrServerOptions _options;
    private readonly Lazy<PaddleOcrLayoutDetector> _layout;
    private readonly Lazy<PaddleOcrTableClassifier> _tableClassifier;
    private readonly Lazy<PaddleOcrTableStructureRecognizer> _tableStructure;
    private readonly Lazy<PaddleOcrDocumentUnwarper> _unwarper;
    private readonly Lazy<PaddleOcrSealDetector> _sealDetector;
    private readonly ConcurrentDictionary<string, Lazy<PaddleOcrRecognizer>> _recognizers = new(StringComparer.Ordinal);

    public ExtensionModels(OcrServerOptions options)
    {
        _options = options;
        _layout = Create(() =>
        {
            using Stream s = DocLayoutV4Model.OpenRead();
            return new PaddleOcrLayoutDetector(s, new PaddleOcrLayoutDetectorOptions
            {
                Backend = options.Backend,
                MaxImagePixels = options.MaxImagePixels,
                Labels = DocLayoutV4Model.Labels,
            });
        });
        _tableClassifier = Create(() =>
        {
            using Stream s = TableClassificationModel.OpenRead();
            return new PaddleOcrTableClassifier(s, new PaddleOcrTableClassifierOptions
            {
                Backend = options.Backend,
                MaxImagePixels = options.MaxImagePixels,
            });
        });
        _tableStructure = Create(() =>
        {
            using Stream s = TableStructureModel.OpenRead();
            return new PaddleOcrTableStructureRecognizer(s, TableStructureModel.ReadDictionary(),
                new PaddleOcrTableStructureRecognizerOptions
                {
                    Backend = options.Backend,
                    MaxImagePixels = options.MaxImagePixels,
                });
        });
        _unwarper = Create(() =>
        {
            using Stream s = DocumentUnwarpingModel.OpenRead();
            return new PaddleOcrDocumentUnwarper(s, new PaddleOcrDocumentUnwarperOptions
            {
                Backend = options.Backend,
                MaxImagePixels = Math.Min(options.MaxImagePixels, 16_000_000),
            });
        });
        _sealDetector = Create(() =>
        {
            using Stream s = SealDetectionModel.OpenRead();
            return new PaddleOcrSealDetector(s, new PaddleOcrSealDetectorOptions
            {
                Backend = options.Backend,
                MaxImagePixels = options.MaxImagePixels,
            });
        });
    }

    public PaddleOcrLayoutDetector Layout => _layout.Value;
    public PaddleOcrTableClassifier TableClassifier => _tableClassifier.Value;
    public PaddleOcrTableStructureRecognizer TableStructure => _tableStructure.Value;
    public PaddleOcrDocumentUnwarper Unwarper => _unwarper.Value;
    public PaddleOcrSealDetector SealDetector => _sealDetector.Value;

    public string[] GetLoaded()
    {
        List<string> loaded = [];
        if (_layout.IsValueCreated) loaded.Add("layout");
        if (_tableClassifier.IsValueCreated || _tableStructure.IsValueCreated) loaded.Add("table");
        if (_unwarper.IsValueCreated) loaded.Add("unwarp");
        if (_sealDetector.IsValueCreated) loaded.Add("seal");
        loaded.AddRange(Languages.Where(l => _recognizers.TryGetValue(l, out var r) && r.IsValueCreated));
        return [.. loaded];
    }

    /// <summary>Recognition model and dictionary streams of a PP-OCRv5 language code.</summary>
    internal static (Func<Stream> Model, Func<Stream> Dictionary) GetLanguageSource(string language) =>
        LanguageModels.TryGetValue(language, out var source)
            ? source
            : throw new ArgumentOutOfRangeException(nameof(language), $"语种必须是 {string.Join("、", Languages)} 之一。");

    public static bool TryNormalizeLanguage(string? language, out string name)
    {
        name = language?.Trim().ToLowerInvariant() ?? string.Empty;
        return LanguageModels.ContainsKey(name);
    }

    /// <summary>PP-OCRv5 recognizer for a language code (see <see cref="Languages"/>).</summary>
    public PaddleOcrRecognizer GetRecognizer(string language)
    {
        if (!LanguageModels.TryGetValue(language, out var source))
            throw new ArgumentOutOfRangeException(nameof(language), $"语种必须是 {string.Join("、", Languages)} 之一。");
        return _recognizers.GetOrAdd(language, _ => Create(() =>
        {
            using Stream model = source.Model();
            using Stream dictionary = source.Dictionary();
            return new PaddleOcrRecognizer(model, dictionary, new PaddleOcrRecognizerOptions
            {
                Backend = _options.Backend,
                MaxImagePixels = _options.MaxImagePixels,
            });
        })).Value;
    }

    /// <summary>Loads one entry of <c>OCR:PreloadExtensions</c>.</summary>
    public void Preload(string name)
    {
        switch (name)
        {
            case "layout": _ = Layout; break;
            case "table": _ = TableClassifier; _ = TableStructure; break;
            case "unwarp": _ = Unwarper; break;
            case "seal": _ = SealDetector; break;
            default: _ = GetRecognizer(name); break;
        }
    }

    public void Dispose()
    {
        DisposeIfCreated(_layout);
        DisposeIfCreated(_tableClassifier);
        DisposeIfCreated(_tableStructure);
        DisposeIfCreated(_unwarper);
        DisposeIfCreated(_sealDetector);
        foreach (Lazy<PaddleOcrRecognizer> r in _recognizers.Values) DisposeIfCreated(r);
        _recognizers.Clear();
    }

    private static Lazy<T> Create<T>(Func<T> factory) => new(factory, LazyThreadSafetyMode.ExecutionAndPublication);

    private static void DisposeIfCreated<T>(Lazy<T> lazy) where T : IDisposable
    {
        if (!lazy.IsValueCreated) return;
        try { lazy.Value.Dispose(); }
        catch { }
    }
}
