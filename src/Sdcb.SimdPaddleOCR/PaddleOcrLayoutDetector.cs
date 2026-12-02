using Sdcb.SimdOnnx.Onnx;
using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR;

/// <summary>
/// Layout analysis for PP-DocLayoutV3 (<c>Sdcb.SimdPaddleOCR.Models.DocLayoutV3</c>): splits a page into
/// text, titles, tables, images, formulas, seals, ... regions with polygonal outlines and the reading
/// order. It is the front end of table recognition and seal recognition, and a standalone stage, not
/// part of <see cref="PaddleOcrAll"/>:
/// <code>
/// using var layout = new PaddleOcrLayoutDetector(DocLayoutV3Model.OpenRead());
/// PaddleOcrLayoutRegion[] regions = layout.Detect(bgr, width, height);
/// foreach (PaddleOcrLayoutRegion table in regions.Where(r =&gt; r.Label == "table"))
/// {
///     // run the next stage on the region in place (no copy): see PaddleOcrLayoutRegion.SourceOffset
///     int offset = table.SourceOffset(stride);
///     PaddleOcrTableStructure s = structure.Recognize(bgr.AsSpan(offset), table.Width, table.Height, stride);
/// }
/// </code>
/// Preprocessing and post-processing follow PaddleX 3.7 (<c>layout_shape_mode="auto"</c>,
/// <c>filter_overlap_boxes=True</c>). Thread-safe: one shared compiled model, pooled per-call sessions;
/// the network input is always 800 x 800, so each session compiles the graph once.
/// </summary>
public sealed class PaddleOcrLayoutDetector : IDisposable
{
    internal const int Size = PPOCRPreprocessDocument.LayoutSize;

    private readonly ModelHost _host;
    private readonly float _scoreThreshold;
    private readonly int _imageInput, _shapeInput, _scaleInput;
    private readonly int _boxesOutput, _countOutput, _masksOutput;
    private readonly int _maskSize;
    private readonly IReadOnlyList<string> _labels;
    private readonly int _imShapeLength;

    /// <summary>Uses a loaded PP-DocLayoutV3 model; the caller owns <paramref name="model"/>.</summary>
    public PaddleOcrLayoutDetector(Model model, PaddleOcrLayoutDetectorOptions? options = null)
        : this(model, options, ownsModel: false)
    {
    }

    /// <summary>
    /// Loads the model from the current position of <paramref name="model"/> (read forward once, e.g.
    /// <c>DocLayoutV3Model.OpenRead()</c>). The caller still disposes the stream.
    /// </summary>
    public PaddleOcrLayoutDetector(Stream model, PaddleOcrLayoutDetectorOptions? options = null)
        : this(Model.Load(model ?? throw new ArgumentNullException(nameof(model))), options, ownsModel: true)
    {
    }

    private PaddleOcrLayoutDetector(Model model, PaddleOcrLayoutDetectorOptions? options, bool ownsModel)
    {
        PaddleOcrLayoutDetectorOptions o = options ?? new PaddleOcrLayoutDetectorOptions();
        _scoreThreshold = o.ScoreThreshold;
        IReadOnlyList<string> labels = _labels = o.Labels ?? LayoutPostprocess.DocLayoutV3Labels;
        int image = 0, shape = 0, scale = 0, imShapeLength = 0, boxes = 0, count = 0, masks = 0, maskSize = 0;
        _host = new ModelHost(nameof(PaddleOcrLayoutDetector), model, ownsModel, o, threads =>
        {
            if (!(o.ScoreThreshold is >= 0 and <= 1))
                throw new ArgumentOutOfRangeException(nameof(options), "ScoreThreshold must be between 0 and 1.");
            if (labels.Count == 0 || labels.Any(l => l is null))
                throw new ArgumentException("Labels must be non-empty and contain no null names.", nameof(options));

            // PaddleX layout graphs take im_shape [1, 2], image [1, 3, 800, 800] and scale_factor [1, 2]; the
            // engine takes the im_shape shape per reshape (so it must be input 0) and the rest from the
            // compile options (their static dims carry a dynamic batch)
            List<OnnxValueInfoData> inputs = [];
            foreach (OnnxValueInfoData input in model.Onnx.Graph.Inputs)
                if (!model.Onnx.Initializers.ContainsKey(input.Name)) inputs.Add(input);
            if (inputs.Count != 3)
                throw new ArgumentException($"Layout needs exactly three graph inputs (im_shape, image, scale_factor), the model has {inputs.Count}.", nameof(model));
            shape = inputs.FindIndex(i => i.Name == "im_shape");
            image = inputs.FindIndex(i => i.Name == "image");
            scale = inputs.FindIndex(i => i.Name == "scale_factor");
            if (shape < 0 || image < 0 || scale < 0) (shape, image, scale) = (0, 1, 2);   // unnamed: PaddleX order
            if (shape != 0)
                throw new ArgumentException("The layout model must list im_shape as its first graph input.", nameof(model));
            int[] first = inputs[shape].Shape ?? [1, 2];
            imShapeLength = first.Length != 0 && first[^1] > 0 ? first[^1] : 2;
            List<int[]?> extra = [];
            for (int k = 1; k < inputs.Count; k++)
            {
                int[]? s = inputs[k].Shape;
                extra.Add(k == image ? [1, 3, Size, Size] : [1, s is { Length: > 0 } && s[^1] > 0 ? s[^1] : imShapeLength]);
            }
            return new CompiledModel(model, threads, releaseInput: true, inputShapes: extra);
        }, compiled =>
        {
            using IOcrSession probe = ModelHost.Probe(compiled);
            probe.Reshape([1, imShapeLength]);
            if (probe.InputCount != 3)
                throw new ArgumentException($"Layout needs 3 graph inputs, the session has {probe.InputCount}.", nameof(model));
            if (probe.OutputCount != 3)
                throw new ArgumentException("Layout needs a model with three outputs (boxes, count, masks).", nameof(model));
            boxes = FindOutput(probe, 2, 7);
            count = FindSingletonOutput(probe, boxes);
            masks = FindOutput(probe, 3, boxes);
            int[] m = probe.GetOutputShape(masks).Dimensions;
            maskSize = m[^1];
            if (maskSize <= 0 || m[^2] != maskSize)
                throw new ArgumentException("Layout masks must be [N, S, S].", nameof(model));
        });
        (_imageInput, _shapeInput, _scaleInput, _imShapeLength) = (image, shape, scale, imShapeLength);
        (_boxesOutput, _countOutput, _masksOutput, _maskSize) = (boxes, count, masks, maskSize);
    }

    /// <summary>Output with <paramref name="rank"/> (and, for the boxes, <paramref name="last"/> columns).</summary>
    private static int FindOutput(IOcrSession probe, int rank, int last)
    {
        for (int i = 0; i < probe.OutputCount; i++)
        {
            int[] s = probe.GetOutputShape(i).Dimensions;
            if (s.Length != rank) continue;
            if (rank == 2 && last > 0 && s[^1] != last) continue;
            if (rank == 3 && i == last) continue;
            return i;
        }
        List<string> shapes = [];
        for (int i = 0; i < probe.OutputCount; i++) shapes.Add(probe.GetOutputShape(i).ToString());
        throw new ArgumentException($"Layout model has no output of rank {rank} (outputs: {string.Join(", ", shapes)}).");
    }

    /// <summary>The per-image detection count: a one-element output other than the boxes.</summary>
    private static int FindSingletonOutput(IOcrSession probe, int boxes)
    {
        for (int i = 0; i < probe.OutputCount; i++)
            if (i != boxes && probe.GetOutputShape(i).ElementCount == 1) return i;
        throw new ArgumentException("Layout model has no detection-count output.");
    }

    /// <summary>
    /// Detects the regions of a page. <paramref name="stride"/> 0 means tightly packed rows. The result
    /// is in reading order with 1-based <see cref="PaddleOcrLayoutRegion.Order"/> for body regions.
    /// </summary>
    public PaddleOcrLayoutRegion[] Detect(ReadOnlySpan<byte> source, int width, int height,
        int stride = 0, ImagePixelFormat format = ImagePixelFormat.Bgr24)
    {
        stride = _host.ValidateSource(source, width, height, stride, format);
        IOcrSession session = _host.Rent();
        try
        {
            session.Reshape([1, _imShapeLength]);
            Span<float> imShape = session.GetInput(_shapeInput);
            for (int i = 0; i + 1 < imShape.Length; i += 2)
            {
                imShape[i] = Size;
                imShape[i + 1] = Size;
            }
            (float scaleY, float scaleX) = PPOCRPreprocessDocument.LayoutScale(width, height);
            Span<float> scale = session.GetInput(_scaleInput);
            for (int i = 0; i + 1 < scale.Length; i += 2)
            {
                scale[i] = scaleY;
                scale[i + 1] = scaleX;
            }
            Span<float> image = session.GetInput(_imageInput);
            PPOCRPreprocessDocument.Layout(source, width, height, stride, format, image, session.InputIsNhwc, _host.Threads);
            session.RunInternal(image, _imageInput);

            ReadOnlySpan<float> boxes = session.GetOutput(_boxesOutput);
            ReadOnlySpan<float> count = session.GetOutput(_countOutput);
            ReadOnlySpan<float> masks = session.GetOutput(_masksOutput);
            int rows = boxes.Length / 7;
            if (count.Length > 0 && MathCompat.IsFinite(count[0]) && count[0] >= 0 && count[0] < rows)
                rows = (int)count[0];
            int maskArea = _maskSize * _maskSize;
            if (masks.Length < (long)rows * maskArea)
                throw new InvalidDataException("Layout masks are smaller than the detections.");
            float threshold = _scoreThreshold;
            return LayoutPostprocess.Run(boxes, rows, masks, maskArea, _maskSize, _maskSize, width, height,
                _labels, _ => threshold);
        }
        finally
        {
            _host.Pool.Return(session);
        }
    }

    /// <summary>Class names in model class-id order (25 for PP-DocLayoutV3).</summary>
    public IReadOnlyList<string> Labels => _labels;

    /// <summary>Releases the compiled model and pooled sessions (and the model when this instance loaded it).</summary>
    public void Dispose() => _host.Dispose();
}
