using System.Collections.Concurrent;
using Microsoft.Extensions.Options;
using Sdcb.SimdPaddleOCR;
using Sdcb.SimdPaddleOCR.OnnxSharp;
using Sdcb.SimdPaddleOCR.Models.ArabicV5;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Medium;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Small;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny;
using Sdcb.SimdPaddleOCR.Models.CyrillicV5;
using Sdcb.SimdPaddleOCR.Models.DevanagariV5;
using Sdcb.SimdPaddleOCR.Models.DocLayoutV4;
using Sdcb.SimdPaddleOCR.Models.DocumentOrientation;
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
using Sdcb.SimdPaddleOCR.ModelProvider;
using SimdPaddleOCR.Server.Contracts;
using SimdPaddleOCR.Server.Hosting;

namespace SimdPaddleOCR.Server.Inference;

internal sealed record LanguageModel(Model Model, byte[] Dictionary) : IDisposable
{
    public void Dispose() => Model.Dispose();
}

internal sealed record TableModels(PaddleOcrTableClassifier Classifier, PaddleOcrTableStructureRecognizer Structure) : IDisposable
{
    public void Dispose()
    {
        Classifier.Dispose();
        Structure.Dispose();
    }
}

/// <summary>
/// Every model of the server, loaded on first use. OCR weights are loaded once per model and shared: the
/// Chinese pipeline and each PP-OCRv5 language pipeline of a model reuse its detection and text-line
/// orientation weights, and the standalone language recognizers reuse the language weights.
/// </summary>
public sealed class ModelRegistry : IDisposable
{
    private readonly ServerOptions _options;
    private readonly PaddleOcrOptions _ocrOptions;
    private readonly Dictionary<string, ModelSlot<PaddleOcrModelSet>> _ocr = [];
    private readonly Dictionary<string, ModelSlot<LanguageModel>> _languages = [];
    private readonly ModelSlot<PaddleOcrDocumentOrientationClassifier> _orientation;
    private readonly ModelSlot<PaddleOcrLayoutDetector> _layout;
    private readonly ModelSlot<TableModels> _table;
    private readonly ModelSlot<PaddleOcrSealDetector> _seal;
    private readonly ModelSlot<PaddleOcrDocumentUnwarper> _unwarp;
    private readonly IModelSlot[] _all;
    private readonly ConcurrentDictionary<string, Lazy<Task<PaddleOcrAll>>> _pipelines = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, Lazy<Task<PaddleOcrRecognizer>>> _recognizers = new(StringComparer.Ordinal);
    private readonly Lazy<Task<PaddleOcrClassifier>> _classifier;

    public ModelRegistry(IOptions<ServerOptions> options, ILogger<ModelRegistry> logger)
    {
        _options = options.Value;
        _ocrOptions = _options.ToPaddleOcrOptions();
        DefaultModel = _options.DefaultModel.Trim().ToLowerInvariant();
        ModelCatalog.TryNormalizeLanguage(_options.DefaultLanguage, out string language);
        DefaultLanguage = language;
        OcrBackend backend = _options.BackendOptions;
        long maxPixels = _options.MaxImagePixels;

        AddOcr("tiny", ChineseV6TinyModels.Default, ChineseV6TinyModel.Detection, ChineseV6TinyModel.Recognition);
        AddOcr("small", ChineseV6SmallModels.Default, ChineseV6SmallModel.Detection, ChineseV6SmallModel.Recognition);
        AddOcr("medium", ChineseV6MediumModels.Default, ChineseV6MediumModel.Detection, ChineseV6MediumModel.Recognition);

        AddLanguage("en", "English", EnglishV5Model.OpenRead, EnglishV5Model.OpenDictionary);
        AddLanguage("latin", "Latin", LatinV5Model.OpenRead, LatinV5Model.OpenDictionary);
        AddLanguage("korean", "Korean", KoreanV5Model.OpenRead, KoreanV5Model.OpenDictionary);
        AddLanguage("eslav", "East Slavic", EastSlavicV5Model.OpenRead, EastSlavicV5Model.OpenDictionary);
        AddLanguage("cyrillic", "Cyrillic", CyrillicV5Model.OpenRead, CyrillicV5Model.OpenDictionary);
        AddLanguage("arabic", "Arabic", ArabicV5Model.OpenRead, ArabicV5Model.OpenDictionary);
        AddLanguage("th", "Thai", ThaiV5Model.OpenRead, ThaiV5Model.OpenDictionary);
        AddLanguage("el", "Greek", GreekV5Model.OpenRead, GreekV5Model.OpenDictionary);
        AddLanguage("devanagari", "Devanagari", DevanagariV5Model.OpenRead, DevanagariV5Model.OpenDictionary);
        AddLanguage("ta", "Tamil", TamilV5Model.OpenRead, TamilV5Model.OpenDictionary);
        AddLanguage("te", "Telugu", TeluguV5Model.OpenRead, TeluguV5Model.OpenDictionary);

        _orientation = new("orientation", ModelKind.Orientation, "PP-LCNet_x1_0_doc_ori", () =>
        {
            using Stream s = DocumentOrientationModel.OpenRead();
            return new PaddleOcrDocumentOrientationClassifier(s, new PaddleOcrDocumentOrientationOptions { Backend = backend, MaxImagePixels = maxPixels });
        }, () => Length(DocumentOrientationModel.OpenRead), logger);
        _layout = new("layout", ModelKind.Layout, "PP-DocLayoutV4", () =>
        {
            using Stream s = DocLayoutV4Model.OpenRead();
            return new PaddleOcrLayoutDetector(s, new PaddleOcrLayoutDetectorOptions
            {
                Backend = backend,
                MaxImagePixels = maxPixels,
                Labels = DocLayoutV4Model.Labels,
            });
        }, () => Length(DocLayoutV4Model.OpenRead), logger);
        _table = new("table", ModelKind.Table, "PP-LCNet_x1_0_table_cls + SLANet_plus", () =>
        {
            using Stream cls = TableClassificationModel.OpenRead();
            using Stream structure = TableStructureModel.OpenRead();
            return new TableModels(
                new PaddleOcrTableClassifier(cls, new PaddleOcrTableClassifierOptions { Backend = backend, MaxImagePixels = maxPixels }),
                new PaddleOcrTableStructureRecognizer(structure, TableStructureModel.ReadDictionary(),
                    new PaddleOcrTableStructureRecognizerOptions { Backend = backend, MaxImagePixels = maxPixels }));
        }, () => Length(TableClassificationModel.OpenRead, TableStructureModel.OpenRead), logger);
        _seal = new("seal", ModelKind.Seal, "PP-OCRv4_mobile_seal_det", () =>
        {
            using Stream s = SealDetectionModel.OpenRead();
            return new PaddleOcrSealDetector(s, new PaddleOcrSealDetectorOptions { Backend = backend, MaxImagePixels = maxPixels });
        }, () => Length(SealDetectionModel.OpenRead), logger);
        _unwarp = new("unwarp", ModelKind.Unwarp, "UVDoc", () =>
        {
            using Stream s = DocumentUnwarpingModel.OpenRead();
            return new PaddleOcrDocumentUnwarper(s, new PaddleOcrDocumentUnwarperOptions
            {
                Backend = backend,
                MaxImagePixels = Math.Min(maxPixels, 16_000_000),
            });
        }, () => Length(DocumentUnwarpingModel.OpenRead), logger);

        _all = [.. _ocr.Values, _orientation, _layout, _table, _seal, _unwarp, .. _languages.Values];
        _classifier = new(async () =>
        {
            PaddleOcrModelSet set = await _ocr[DefaultModel].GetAsync();
            return set.ClassificationModel is { } model
                ? new PaddleOcrClassifier(model, _ocrOptions.Classifier)
                : throw new InvalidOperationException("The default OCR model has no text-line orientation model.");
        });

        void AddOcr(string id, PaddleOcrModelBundle bundle, IPaddleOcrModelProvider det, IPaddleOcrModelProvider rec) =>
            _ocr[id] = new(id, ModelKind.Ocr, $"PP-OCRv6 {id}",
                () => PaddleOcrModelSet.LoadAsync(bundle).GetAwaiter().GetResult(),
                () => Length(det.OpenRead, rec.OpenRead), logger);

        void AddLanguage(string code, string name, Func<Stream> model, Func<Stream> dictionary) =>
            _languages[code] = new(code, ModelKind.Language, $"PP-OCRv5 {name}", () =>
            {
                using Stream m = model();
                using Stream d = dictionary();
                using MemoryStream dict = new();
                d.CopyTo(dict);
                return new LanguageModel(Model.Load(m), dict.ToArray());
            }, () => Length(model), logger);
    }

    public string DefaultModel { get; }
    public string DefaultLanguage { get; }

    public ModelInfo[] Describe() => [.. _all.Select(Describe)];

    public ModelInfo? Describe(string id) => _all.FirstOrDefault(s => s.Id == id) is { } slot ? Describe(slot) : null;

    private static ModelInfo Describe(IModelSlot s) => new(s.Id, s.Kind, s.Name, s.Status, s.LoadMs, s.SizeBytes, s.Error);

    public IReadOnlyList<string> LoadedIds => [.. _all.Where(s => s.Status == ModelStatus.Loaded).Select(s => s.Id)];

    /// <summary>Loads a model id (see <see cref="ModelCatalog.ModelIds"/>) and, for an OCR model, its Chinese pipeline.</summary>
    public async Task LoadAsync(string id)
    {
        if (_ocr.ContainsKey(id))
            await GetPipelineAsync(id, "zh");
        else
            await _all.Single(s => s.Id == id).LoadAsync();
    }

    /// <summary>Full-page OCR: detection + orientation of <paramref name="model"/>, recognition of <paramref name="language"/>.</summary>
    public Task<PaddleOcrAll> GetPipelineAsync(string model, string language) =>
        Cached(_pipelines, $"{model}:{language}", async () =>
        {
            PaddleOcrModelSet set = await _ocr[model].GetAsync();
            Model? cls = _ocrOptions.UseDirectionClassification ? set.ClassificationModel : null;
            if (language == "zh")
                return await Task.Run(() => new PaddleOcrAll(set.DetectionModel, cls, set.RecognitionModel, set.DictionaryUtf8.Span, _ocrOptions));
            LanguageModel lang = await _languages[language].GetAsync();
            return await Task.Run(() => new PaddleOcrAll(set.DetectionModel, cls, lang.Model, lang.Dictionary, _ocrOptions));
        });

    /// <summary>Single-line recognizer: the Chinese recognizer of <paramref name="model"/>, or a PP-OCRv5 language.</summary>
    public async Task<PaddleOcrRecognizer> GetRecognizerAsync(string model, string language)
    {
        if (language == "zh") return (await GetPipelineAsync(model, "zh")).Recognizer;
        return await Cached(_recognizers, language, async () =>
        {
            LanguageModel lang = await _languages[language].GetAsync();
            return new PaddleOcrRecognizer(lang.Model, lang.Dictionary, _ocrOptions.Recognizer);
        });
    }

    public Task<PaddleOcrClassifier> GetClassifierAsync() => _classifier.Value;
    public Task<PaddleOcrDocumentOrientationClassifier> GetOrientationAsync() => _orientation.GetAsync();
    public Task<PaddleOcrLayoutDetector> GetLayoutAsync() => _layout.GetAsync();
    internal Task<TableModels> GetTableAsync() => _table.GetAsync();
    public Task<PaddleOcrSealDetector> GetSealAsync() => _seal.GetAsync();
    public Task<PaddleOcrDocumentUnwarper> GetUnwarpAsync() => _unwarp.GetAsync();

    /// <summary>One shared build per key; a failed build is dropped so the next request tries again.</summary>
    private static async Task<T> Cached<T>(ConcurrentDictionary<string, Lazy<Task<T>>> cache, string key, Func<Task<T>> factory)
    {
        Lazy<Task<T>> lazy = cache.GetOrAdd(key, _ => new(factory));
        try
        {
            return await lazy.Value;
        }
        catch
        {
            cache.TryRemove(new KeyValuePair<string, Lazy<Task<T>>>(key, lazy));
            throw;
        }
    }

    private static long? Length(params Func<Stream>[] open)
    {
        long total = 0;
        foreach (Func<Stream> o in open)
        {
            using Stream s = o();
            if (!s.CanSeek) return null;
            total += s.Length;
        }
        return total;
    }

    public void Dispose()
    {
        foreach (Lazy<Task<PaddleOcrAll>> p in _pipelines.Values)
            if (p.IsValueCreated && p.Value.IsCompletedSuccessfully) p.Value.Result.Dispose();
        foreach (Lazy<Task<PaddleOcrRecognizer>> r in _recognizers.Values)
            if (r.IsValueCreated && r.Value.IsCompletedSuccessfully) r.Value.Result.Dispose();
        if (_classifier.IsValueCreated && _classifier.Value.IsCompletedSuccessfully) _classifier.Value.Result.Dispose();
        foreach (IModelSlot slot in _all) slot.Dispose();
    }
}
