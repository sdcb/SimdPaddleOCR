using System.Numerics;
using Microsoft.AspNetCore.OpenApi;
using Microsoft.OpenApi;
using Sdcb.SimdPaddleOCR;
using SimdPaddleOCR.Server.Contracts;
using SimdPaddleOCR.Server.Inference;

namespace SimdPaddleOCR.Server.Api;

internal static class InferenceEndpoints
{
    private const ImagePixelFormat Bgr = ImagePixelFormat.Bgr24;

    public static void MapInferenceEndpoints(this RouteGroupBuilder api)
    {
        api.MapInference<OcrOptions, OcrResponse>("/ocr", "Ocr", "Read all text on an image",
            "Detects text lines, straightens upside-down lines and recognizes them. Optional steps first: whole-page orientation " +
            "correction (coordinates still refer to the upload) and unwarping (coordinates then refer to the unwarped page). " +
            "Restrict the output with characterPreset / allowedCharacters / blockedCharacters; read another script with language.",
            Ocr).WithTags("Text");

        api.MapInference<DocumentOptions, DocumentResponse>("/document", "Document", "Parse a document page",
            "Orientation and unwarping (optional), then PP-DocLayoutV4 splits the page into regions. OCR runs once on the " +
            "whole page and each text line goes to the region it lies in; tables are read as HTML and seals with the seal " +
            "model on their crops; images, charts and formulas are skipped. Returns the regions in reading order, the whole " +
            "text and Markdown. All coordinates, inside regions too, are page coordinates.",
            Document).WithTags("Document");

        api.MapInference<NoOptions, LayoutResponse>("/layout", "Layout", "Analyze the layout of a page",
            "PP-DocLayoutV4: 25 region classes (titles, text, tables, images, formulas, seals, headers, …) with outlines and reading " +
            "order, plus the page deformation (rotation, shear, perspective) and the correction planned from it.",
            Layout).WithTags("Document");

        api.MapInference<ModelOptions, TableResponse>("/table", "Table", "Recognize a table",
            "For an image of one table: classifies it as wired or wireless, recognizes its structure (SLANet_plus), reads the text " +
            "with OCR and merges it into the cells. For tables inside a page, use /document.",
            Table).WithTags("Document");

        api.MapInference<ModelOptions, SealResponse>("/seal", "Seal", "Read seal text",
            "Detects the curved text bands of round and oval seals, straightens each and recognizes it. medium reads seals best.",
            Seal).WithTags("Document");

        api.MapInference<UnwarpOptions, UnwarpResponse>("/unwarp", "Unwarp", "Flatten a photographed page",
            "UVDoc flattens curved, folded or skewed pages. The result has the size of the input. With format png or jpeg the " +
            "response body is the image; with json it is an UnwarpResponse.",
            Unwarp).WithTags("Document")
            .AddOpenApiOperationTransformer((operation, _, _) =>
            {
                // Produces() for the image types would replace the JSON 200; add them to it instead
                if (operation.Responses?.TryGetValue("200", out IOpenApiResponse? ok) == true && ok is OpenApiResponse response)
                {
                    response.Content ??= new Dictionary<string, OpenApiMediaType>();
                    foreach (string type in new[] { "image/png", "image/jpeg" })
                        response.Content[type] = new OpenApiMediaType { Schema = new OpenApiSchema { Type = JsonSchemaType.String, Format = "binary" } };
                }
                return Task.CompletedTask;
            });

        api.MapInference<NoOptions, OrientationResponse>("/orientation", "Orientation", "Detect page orientation",
            "Whether a page is rotated by 0, 90, 180 or 270 degrees (PP-LCNet_x1_0_doc_ori).",
            Orientation).WithTags("Stages");

        api.MapInference<ModelOptions, DetectResponse>("/detect", "Detect", "Detect text lines",
            "Only the detection stage of /ocr: a quad per text line, no recognition.",
            Detect).WithTags("Stages");

        api.MapInference<NoOptions, ClassifyResponse>("/classify", "Classify", "Classify text-line orientation",
            "Only the text-line classification stage of /ocr: whether a cropped line is upright (0) or upside down (180).",
            Classify).WithTags("Stages");

        api.MapInference<RecognizeOptions, RecognizeResponse>("/recognize", "Recognize", "Recognize one text line",
            "Only the recognition stage of /ocr, on an image of one cropped text line.",
            Recognize).WithTags("Stages");
    }

    private static async Task<IResult> Ocr(InferenceCall<OcrOptions> call)
    {
        OcrOptions o = call.Options;
        PreparedPage page = await PreparedPage.PrepareAsync(call.Image, o.Orientation, o.Unwarp, call.Models, call.Timer);
        call.Timer.Restart();
        PaddleOcrAll ocr = await call.Models.GetPipelineAsync(o.Model, o.Language);
        PaddleOcrResult result = ocr.Run(page.Pixels, page.Width, page.Height, page.Stride, Bgr,
            CharacterFilters.ToRunOptions(o.Filter, o.Characters));
        call.Timer.Inference();
        // a line with nothing left (every character filtered out, or nothing recognized) is not a result
        OcrLine[] lines = [.. result.Lines.Where(l => l.Text.Length > 0).Select(l => ToLine(page.ToSource(l), o.Characters))];
        return TypedResults.Ok(new OcrResponse(string.Join("\n", lines.Select(l => l.Text)), lines, page.Describe(o.ReturnImage, call.Aborted),
            o.Model, o.Language, call.Timer.ToTimings()));
    }

    private static async Task<IResult> Document(InferenceCall<DocumentOptions> call)
    {
        DocumentOptions o = call.Options;
        PreparedPage page = await PreparedPage.PrepareAsync(call.Image, o.Orientation, o.Unwarp, call.Models, call.Timer);
        call.Timer.Restart();
        PaddleOcrLayoutDetector detector = await call.Models.GetLayoutAsync();
        PaddleOcrLayoutResult layout = detector.Analyze(page.Pixels, page.Width, page.Height, page.Stride, Bgr);
        PaddleOcrLayoutRectifier rectifier = new(layout.Deformation, page.Width, page.Height);
        call.Timer.Layout();

        // Text is read once on the whole page and dealt out to the regions (PP-StructureV3), not per region crop:
        // a one-line region crop is a thin strip the detector misreads. A sideways page is turned upright first;
        // tables and seals are cut out of it as they are and their results map back by the crop's offset.
        UprightPage upright = UprightPage.Create(page.Pixels, page.Width, page.Height, page.Stride, Bgr,
            UprightPage.Turns(layout, rectifier));
        PaddleOcrAll ocr = await call.Models.GetPipelineAsync(o.Model, o.Language);
        List<PaddleOcrLayoutRegion> ordered = [.. DocumentRegions.Ordered(layout.Regions)];
        Dictionary<PaddleOcrLayoutRegion, (float X, float Y)[]> outlines = ordered.ToDictionary(r => r, upright.Outline);
        bool readsText = ordered.Any(r => DocumentRegions.KindOf(r.Label, o.Tables, o.Seals) is RegionKind.Text or RegionKind.Table);
        Dictionary<PaddleOcrLayoutRegion, List<PaddleOcrLine>> lines = readsText
            ? DocumentLines.Assign(outlines.Select(x => (x.Key, x.Value)),
                ocr.Run(upright.Pixels(page.Pixels), upright.Width, upright.Height, upright.Stride, upright.Format).Lines)
            : [];

        List<DocumentRegion> regions = [];
        Dictionary<PaddleOcrLayoutRegion, DocumentRegion> read = [];
        void Add(PaddleOcrLayoutRegion region, DocumentRegion dto)
        {
            regions.Add(dto);
            read[region] = dto;
        }
        foreach (PaddleOcrLayoutRegion region in ordered)
        {
            call.Aborted.ThrowIfCancellationRequested();
            float[][] polygon = region.Polygon.Length > 0
                ? page.ToSource(region.Polygon)
                : page.ToSource([new(region.X1, region.Y1), new(region.X2, region.Y1), new(region.X2, region.Y2), new(region.X1, region.Y2)]);
            DocumentRegion dto = new(region.Label, RegionKind.Skipped, region.Order, Geo.Score(region.Score), polygon,
                Geo.Bbox(polygon), null, null, null, null);
            List<PaddleOcrLine> own = lines.GetValueOrDefault(region) ?? [];

            RegionKind kind = DocumentRegions.KindOf(region.Label, o.Tables, o.Seals);
            if (kind == RegionKind.Text)
            {
                Add(region, ReadText(dto, own, upright, page));
                continue;
            }
            if (kind == RegionKind.Skipped || upright.Crop(page.Pixels, outlines[region]) is not { } crop)
            {
                Add(region, dto);
                continue;
            }
            Add(region, kind == RegionKind.Table
                ? await ReadTable(dto, crop, own, upright, page, call.Models)
                // Seals are Chinese: read them with the v6 recognizer even when the page language is PP-OCRv5.
                : await ReadSeal(dto, crop, upright, page, o.Model, call.Models));
        }
        call.Timer.Inference();
        // text and Markdown follow the page: unordered regions (tables, figure captions, …) slot in by position
        DocumentRegion[] flow = [.. DocumentRegions.Flow(layout.Regions).Select(r => read[r])];

        return TypedResults.Ok(new DocumentResponse(
            string.Join("\n\n", flow.Where(r => !string.IsNullOrEmpty(r.Text) && !DocumentMarkdown.IsFurniture(r.Label))
                .Select(r => r.Kind == RegionKind.Text ? DocumentMarkdown.JoinLines(r.Text!) : r.Text)),
            DocumentMarkdown.Build(flow),
            [.. regions],
            DocumentRegions.Describe(layout, rectifier),
            page.Describe(o.ReturnImage, call.Aborted),
            o.Model, o.Language, call.Timer.ToTimings()));
    }

    private static DocumentRegion ReadText(DocumentRegion dto, List<PaddleOcrLine> lines, UprightPage upright, PreparedPage page) => dto with
    {
        Kind = RegionKind.Text,
        Text = string.Join("\n", lines.Select(l => l.Text)),
        Lines = [.. lines.Select(l => ToRegionLine(page.ToSource(upright.ToPage(l))))],
    };

    private static async Task<DocumentRegion> ReadTable(DocumentRegion dto, (byte[] Pixels, int Width, int Height, int Stride, int X, int Y) crop,
        List<PaddleOcrLine> lines, UprightPage upright, PreparedPage page, ModelRegistry models)
    {
        TableModels table = await models.GetTableAsync();
        PaddleOcrTableClassification type = table.Classifier.Classify(crop.Pixels, crop.Width, crop.Height, crop.Stride, upright.Format);
        PaddleOcrTableStructure structure = table.Structure.Recognize(crop.Pixels, crop.Width, crop.Height, crop.Stride, upright.Format);
        return dto with
        {
            Kind = RegionKind.Table,
            Text = string.Join("\n", lines.Select(l => l.Text)),
            Table = new RegionTable(ToTableType(type.Type), Geo.Score(type.Score), Geo.Score(structure.Score),
                TableHtml.Merge(structure, lines, crop.X, crop.Y),
                [.. structure.Cells.Select(c => ToCell(c, crop.X, crop.Y, upright, page))]),
        };
    }

    private static async Task<DocumentRegion> ReadSeal(DocumentRegion dto, (byte[] Pixels, int Width, int Height, int Stride, int X, int Y) crop,
        UprightPage upright, PreparedPage page, string model, ModelRegistry models)
    {
        PaddleOcrSealDetector detector = await models.GetSealAsync();
        PaddleOcrRecognizer recognizer = await models.GetRecognizerAsync(model, "zh");
        PaddleOcrSealLine[] lines = new PaddleOcrSealRecognizer(detector, recognizer)
            .Run(crop.Pixels, crop.Width, crop.Height, crop.Stride, upright.Format);
        SealLine[] seal = [.. lines.Select(l =>
        {
            float[][] polygon = ToPage(l.Region.Polygon, crop.X, crop.Y, upright, page);
            return new SealLine(l.Text, Geo.Score(l.Score), Geo.Score(l.Region.Score), polygon, Geo.Bbox(polygon));
        })];
        return dto with
        {
            Kind = RegionKind.Seal,
            Text = string.Join("\n", seal.Select(l => l.Text).Where(t => t.Length > 0)),
            Seal = seal,
        };
    }

    private static RegionLine ToRegionLine(PaddleOcrLine l)
    {
        float[][] quad = Geo.Quad(l.Box);
        return new RegionLine(l.Text, Geo.Score(l.RecognitionScore), quad, Geo.Bbox(quad));
    }

    // a cell of a crop whose top-left corner is (x, y) on the upright page, in page coordinates
    private static TableCell ToCell(PaddleOcrTableCell c, int x, int y, UprightPage upright, PreparedPage page)
    {
        Vector2[] corners = c.Corners.Length > 0 ? c.Corners : [new(c.X1, c.Y1), new(c.X2, c.Y1), new(c.X2, c.Y2), new(c.X1, c.Y2)];
        float[][] polygon = ToPage(corners, x, y, upright, page);
        return new TableCell(polygon, Geo.Bbox(polygon));
    }

    // points of a crop whose top-left corner is (x, y) on the upright page, in page coordinates
    private static float[][] ToPage(IEnumerable<Vector2> points, int x, int y, UprightPage upright, PreparedPage page) =>
        page.ToSource(points.Select(p =>
        {
            (float px, float py) = upright.ToPage(p.X + x, p.Y + y);
            return new Vector2(px, py);
        }));

    private static async Task<IResult> Layout(InferenceCall<NoOptions> call)
    {
        PixelBufferView image = new(call.Image);
        PaddleOcrLayoutDetector detector = await call.Models.GetLayoutAsync();
        PaddleOcrLayoutResult layout = detector.Analyze(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        PaddleOcrLayoutRectifier rectifier = new(layout.Deformation, image.Width, image.Height);
        call.Timer.Inference();
        LayoutRegion[] regions = [.. DocumentRegions.Ordered(layout.Regions).Select(r =>
        {
            float[][] polygon = r.Polygon.Length > 0 ? Geo.Points(r.Polygon) : Geo.Rect(r.X1, r.Y1, r.X2, r.Y2);
            return new LayoutRegion(r.Label, r.ClassId, Geo.Score(r.Score), r.Order, polygon, Geo.Bbox(polygon));
        })];
        return TypedResults.Ok(new LayoutResponse(regions, DocumentRegions.Describe(layout, rectifier), image.Page, call.Timer.ToTimings()));
    }

    private static async Task<IResult> Table(InferenceCall<ModelOptions> call)
    {
        PixelBufferView image = new(call.Image);
        TableModels table = await call.Models.GetTableAsync();
        PaddleOcrTableClassification type = table.Classifier.Classify(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        PaddleOcrTableStructure structure = table.Structure.Recognize(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        PaddleOcrAll ocr = await call.Models.GetPipelineAsync(call.Options.Model, "zh");
        PaddleOcrResult text = ocr.Run(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        call.Timer.Inference();
        return TypedResults.Ok(new TableResponse(ToTableType(type.Type), Geo.Score(type.Score), Geo.Score(structure.Score),
            TableHtml.Merge(structure, text.Lines), structure.Html, [.. structure.Cells.Select(ToCell)], text.Text,
            image.Page, call.Options.Model, call.Timer.ToTimings()));
    }

    private static async Task<IResult> Seal(InferenceCall<ModelOptions> call)
    {
        PixelBufferView image = new(call.Image);
        PaddleOcrSealDetector detector = await call.Models.GetSealAsync();
        PaddleOcrRecognizer recognizer = await call.Models.GetRecognizerAsync(call.Options.Model, "zh");
        PaddleOcrSealLine[] lines = new PaddleOcrSealRecognizer(detector, recognizer)
            .Run(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        call.Timer.Inference();
        SealLine[] seal = [.. lines.Select(ToSealLine)];
        return TypedResults.Ok(new SealResponse(string.Join("\n", seal.Select(l => l.Text).Where(t => t.Length > 0)), seal,
            image.Page, call.Options.Model, call.Timer.ToTimings()));
    }

    private static async Task<IResult> Unwarp(InferenceCall<UnwarpOptions> call)
    {
        PixelBufferView image = new(call.Image);
        PaddleOcrDocumentUnwarper unwarper = await call.Models.GetUnwarpAsync();
        byte[] flat = unwarper.Unwarp(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        call.Timer.Inference();
        if (call.Options.Format == "json")
        {
            EncodedImage jpeg = Jpeg.Encode(flat, image.Width, image.Height, call.Aborted);
            return TypedResults.Ok(new UnwarpResponse(jpeg,
                new PageInfo(image.Width, image.Height, CoordinateSpace.Unwarped, null, true, null), call.Timer.ToTimings()));
        }
        bool png = call.Options.Format == "png";
        MemoryStream output = new();
        Sdcb.SimdCodecs.ImageCodecs.Encode(flat, image.Width, image.Height, Sdcb.SimdCodecs.Abstractions.PixelFormat.Bgr24,
            png ? Sdcb.SimdCodecs.Abstractions.ImageFormat.Png : Sdcb.SimdCodecs.Abstractions.ImageFormat.Jpeg, output,
            cancellationToken: call.Aborted);
        output.Position = 0;
        return TypedResults.File(output, png ? "image/png" : "image/jpeg", png ? "unwarped.png" : "unwarped.jpg");
    }

    private static async Task<IResult> Orientation(InferenceCall<NoOptions> call)
    {
        PixelBufferView image = new(call.Image);
        PaddleOcrDocumentOrientationClassifier classifier = await call.Models.GetOrientationAsync();
        PaddleOcrDocumentOrientationResult r = classifier.Classify(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        call.Timer.Inference();
        return TypedResults.Ok(new OrientationResponse(r.OrientationDegrees, Geo.Score(r.Score), image.Page, call.Timer.ToTimings()));
    }

    private static async Task<IResult> Detect(InferenceCall<ModelOptions> call)
    {
        PixelBufferView image = new(call.Image);
        PaddleOcrAll ocr = await call.Models.GetPipelineAsync(call.Options.Model, "zh");
        PaddleOcrDetectionResult r = ocr.Detector.Detect(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        call.Timer.Inference();
        DetectBox[] boxes = [.. r.Boxes.Select(b =>
        {
            float[][] quad = Geo.Quad(b);
            return new DetectBox(Geo.Score(b.Score), quad, Geo.Bbox(quad));
        })];
        return TypedResults.Ok(new DetectResponse(boxes, image.Page, call.Options.Model, call.Timer.ToTimings()));
    }

    private static async Task<IResult> Classify(InferenceCall<NoOptions> call)
    {
        PixelBufferView image = new(call.Image);
        PaddleOcrClassifier classifier = await call.Models.GetClassifierAsync();
        PaddleOcrClassificationResult r = classifier.Classify(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr);
        call.Timer.Inference();
        return TypedResults.Ok(new ClassifyResponse(r.OrientationDegrees, Geo.Score(r.Score), image.Page, call.Timer.ToTimings()));
    }

    private static async Task<IResult> Recognize(InferenceCall<RecognizeOptions> call)
    {
        RecognizeOptions o = call.Options;
        PixelBufferView image = new(call.Image);
        PaddleOcrRecognizer recognizer = await call.Models.GetRecognizerAsync(o.Model, o.Language);
        PaddleOcrRecognitionResult r = recognizer.Recognize(call.Image.Pixels, image.Width, image.Height, image.Stride, Bgr,
            CharacterFilters.ToRunOptions(o.Filter, o.Characters));
        call.Timer.Inference();
        OcrCharacter[]? characters = null;
        if (o.Characters)
        {
            PaddleOcrDetectionBox whole = new(0, 0, image.Width, 0, image.Width, image.Height, 0, image.Height, 1f);
            characters = [.. PaddleOcrCharacterBoxes.Estimate(whole, r).Select(ToCharacter)];
        }
        return TypedResults.Ok(new RecognizeResponse(r.Text, Geo.Score(r.Score), characters, image.Page,
            o.Language == "zh" ? o.Model : o.Language, o.Language, call.Timer.ToTimings()));
    }

    // ---- mapping helpers ---------------------------------------------------------------------

    private static OcrLine ToLine(PaddleOcrLine l, bool characters)
    {
        float[][] quad = Geo.Quad(l.Box);
        return new OcrLine(l.Text, Geo.Score(l.RecognitionScore), quad, Geo.Bbox(quad), Geo.Score(l.Box.Score),
            l.AppliedRotationDegrees, Geo.Score(l.ClassificationScore),
            characters ? [.. l.EstimateCharacterBoxes().Select(ToCharacter)] : null);
    }

    private static OcrCharacter ToCharacter(PaddleOcrCharacterBox c)
    {
        float[][] quad = Geo.Quad(c);
        return new OcrCharacter(c.Text, Geo.Score(c.Score), quad, Geo.Bbox(quad));
    }

    private static TableCell ToCell(PaddleOcrTableCell c)
    {
        float[][] polygon = c.Corners.Length > 0 ? Geo.Points(c.Corners) : Geo.Rect(c.X1, c.Y1, c.X2, c.Y2);
        return new TableCell(polygon, [c.X1, c.Y1, c.X2, c.Y2]);
    }

    private static SealLine ToSealLine(PaddleOcrSealLine l)
    {
        float[][] polygon = Geo.Points(l.Region.Polygon);
        return new SealLine(l.Text, Geo.Score(l.Score), Geo.Score(l.Region.Score), polygon, Geo.Bbox(polygon));
    }

    private static TableType ToTableType(PaddleOcrTableType type) =>
        type == PaddleOcrTableType.Wired ? TableType.Wired : TableType.Wireless;

    /// <summary>Size and page description of an image that no whole-page step changed.</summary>
    private readonly record struct PixelBufferView(int Width, int Height, int Stride)
    {
        public PixelBufferView(Sdcb.SimdCodecs.Abstractions.PixelBuffer image) : this(image.Width, image.Height, image.Stride) { }
        public PageInfo Page => new(Width, Height, CoordinateSpace.Source, null, false, null);
    }
}

internal static class DocumentRegions
{
    /// <summary>Layout classes that hold no text the OCR models can read.</summary>
    private static readonly HashSet<string> Unreadable = new(StringComparer.Ordinal)
    {
        "image", "chart", "header_image", "footer_image", "display_formula", "inline_formula",
    };

    public static RegionKind KindOf(string label, bool tables, bool seals) => label switch
    {
        "table" => tables ? RegionKind.Table : RegionKind.Text,
        "seal" => seals ? RegionKind.Seal : RegionKind.Skipped,
        _ when Unreadable.Contains(label) => RegionKind.Skipped,
        _ => RegionKind.Text,
    };

    /// <summary>
    /// Page flow for text and Markdown: the reading order, with each unordered region (tables, figure captions,
    /// images, …) placed after the last ordered region that starts above it on the analyzed page. Unordered regions
    /// that land at the same place are read column by column, top to bottom.
    /// </summary>
    public static List<PaddleOcrLayoutRegion> Flow(IReadOnlyList<PaddleOcrLayoutRegion> regions)
    {
        List<PaddleOcrLayoutRegion> ordered = [.. regions.Where(r => r.Order is not null).OrderBy(r => r.Order)];
        ILookup<int, PaddleOcrLayoutRegion> slots = regions.Where(r => r.Order is null)
            .ToLookup(r => ordered.FindLastIndex(o => o.Y1 <= r.Y1) + 1);
        List<PaddleOcrLayoutRegion> flow = [];
        for (int i = 0; i <= ordered.Count; i++)
        {
            flow.AddRange(ByColumn(slots[i]));
            if (i < ordered.Count) flow.Add(ordered[i]);
        }
        return flow;
    }

    /// <summary>Columns left to right (regions overlapping horizontally by half the narrower width share one), each top to bottom.</summary>
    private static IEnumerable<PaddleOcrLayoutRegion> ByColumn(IEnumerable<PaddleOcrLayoutRegion> regions)
    {
        List<List<PaddleOcrLayoutRegion>> columns = [];
        foreach (PaddleOcrLayoutRegion r in regions.OrderBy(r => r.X1))
        {
            List<PaddleOcrLayoutRegion>? column = columns.FirstOrDefault(c => c.Any(o =>
                Math.Min(o.X2, r.X2) - Math.Max(o.X1, r.X1) >= 0.5 * Math.Min(o.Width, r.Width)));
            if (column is null) columns.Add(column = []);
            column.Add(r);
        }
        return columns.SelectMany(c => c.OrderBy(r => r.Y1));
    }

    /// <summary>Reading order first (Order ascending), then the unordered regions in model output order.</summary>
    public static IEnumerable<PaddleOcrLayoutRegion> Ordered(IReadOnlyList<PaddleOcrLayoutRegion> regions) =>
        regions.Select((r, i) => (r, i))
            .OrderBy(x => x.r.Order is null ? 1 : 0)
            .ThenBy(x => x.r.Order ?? 0)
            .ThenBy(x => x.i)
            .Select(x => x.r);

    public static LayoutInfo Describe(PaddleOcrLayoutResult layout, PaddleOcrLayoutRectifier rectifier)
    {
        PageDeformation? deformation = layout.Deformation is { } d
            ? new PageDeformation(MathF.Round(d.RollDegrees, 2), Geo.Score(d.QuadrantConfidence), MathF.Round(d.ShearDegrees, 2),
                MathF.Round(d.KeystoneX, 4), MathF.Round(d.KeystoneY, 4))
            : null;
        CorrectionKind kind = rectifier.Kind switch
        {
            PaddleOcrPageCorrectionKind.QuarterTurn => CorrectionKind.QuarterTurn,
            PaddleOcrPageCorrectionKind.Homography => CorrectionKind.Homography,
            _ => CorrectionKind.None,
        };
        return new LayoutInfo(deformation, new PageCorrection(kind, rectifier.QuarterTurns, rectifier.Homography));
    }
}
