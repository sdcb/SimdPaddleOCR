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
///     ...
/// </code>
/// Preprocessing and post-processing follow PaddleX 3.7 (<c>layout_shape_mode="auto"</c>,
/// <c>filter_overlap_boxes=True</c>). Thread-safe: one shared compiled model, pooled per-call sessions;
/// the network input is always 800 x 800, so each session compiles the graph once.
/// </summary>
public sealed class PaddleOcrLayoutDetector : IDisposable
{
    internal const int Size = PPOCRPreprocessV3.LayoutSize;

    private readonly CompiledModel _compiled;
    private readonly OcrSessionPool _pool;
    private readonly PaddleOcrLayoutDetectorOptions _options;
    private readonly bool _ownsModel;
    private readonly int _threads;
    private readonly int _imageInput, _shapeInput, _scaleInput;
    private readonly int _boxesOutput, _countOutput, _masksOutput;
    private readonly int _maskSize;
    private readonly IReadOnlyList<string> _labels;
    private int _imShapeLength;
    private bool _disposed;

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
        if (model is null) throw new ArgumentNullException(nameof(model));
        _options = options ?? new PaddleOcrLayoutDetectorOptions();
        _ownsModel = ownsModel;
        try
        {
            if (_options.IntraOpThreads is < 0 or > 16 || _options.MaxPooledSessions < 0 || _options.MaxImagePixels < 1)
                throw new ArgumentOutOfRangeException(nameof(options));
            _threads = _options.IntraOpThreads == 0 ? Math.Min(Environment.ProcessorCount, 4) : _options.IntraOpThreads;
            _labels = _options.Labels ?? LayoutPostprocess.DocLayoutV3Labels;

            // PaddleX layout graphs take im_shape [1, 2] first and scale_factor [1, 2] beside the image
            // [1, 3, 800, 800]; the engine takes the im_shape shape per reshape and the rest from the
            // compile options (their static dims carry a dynamic batch).
            OnnxValueInfoData[] inputs = InputInfos(model);
            if (inputs.Length < 2) throw new ArgumentException("Layout needs the im_shape / scale_factor inputs beside the image.", nameof(model));
            int image = IndexOf(inputs, "image");
            if (image <= 0) image = 1;
            int scale = IndexOf(inputs, "scale_factor");
            if (scale <= 0) scale = image == 1 ? 2 : 1;
            int shape = 3 - image - scale;
            if (shape < 0 || shape == image || shape == scale)
                throw new ArgumentException("Layout needs exactly the im_shape, image and scale_factor inputs.", nameof(model));
            _imageInput = image;
            _shapeInput = shape;
            _scaleInput = scale;
            if (shape != 0)
                throw new ArgumentException("The layout model must list im_shape as its first graph input.", nameof(model));
            int[] first = inputs[shape].Shape ?? [1, 2];
            _imShapeLength = first.Length != 0 ? first[^1] : 2;
            if (_imShapeLength <= 0) _imShapeLength = 2;
            List<int[]?> extra = [];
            for (int k = 1; k < inputs.Length; k++)
            {
                if (k == image) extra.Add([1, 3, Size, Size]);
                else
                {
                    int[]? s = inputs[k].Shape;
                    extra.Add([1, s is { Length: > 0 } ? s[^1] : _imShapeLength]);
                }
            }
            _compiled = new CompiledModel(model, _threads, releaseInput: true, inputShapes: extra);
            using (IOcrSession probe = OcrSessionFactory.Create(_compiled, OcrBackend.Cpu))
            {
                probe.Reshape([1, _imShapeLength]);
                if (probe.InputCount != inputs.Length)
                    throw new ArgumentException($"Layout needs {inputs.Length} graph inputs, the session has {probe.InputCount}.", nameof(model));
                if (probe.OutputCount != 3)
                    throw new ArgumentException("Layout needs a model with three outputs (boxes, count, masks).", nameof(model));
                _boxesOutput = FindOutput(probe, 2, 7);
                _countOutput = FindSingletonOutput(probe, _boxesOutput);
                _masksOutput = FindOutput(probe, 3, _boxesOutput);
                int[] masks = probe.GetOutputShape(_masksOutput).Dimensions;
                _maskSize = masks[^1];
                if (_maskSize <= 0 || masks[^2] != _maskSize)
                    throw new ArgumentException("Layout masks must be [N, S, S].", nameof(model));
            }
            _pool = new OcrSessionPool(_compiled, _options.Backend, _options.MaxPooledSessions);
        }
        catch
        {
            _compiled?.Dispose();
            if (ownsModel) model.Dispose();
            throw;
        }
    }

    private static OnnxValueInfoData[] InputInfos(Model model)
    {
        List<OnnxValueInfoData> inputs = [];
        foreach (OnnxValueInfoData input in model.Onnx.Graph.Inputs)
            if (!model.Onnx.Initializers.ContainsKey(input.Name)) inputs.Add(input);
        return [.. inputs];
    }

    private static int IndexOf(OnnxValueInfoData[] inputs, string name)
    {
        for (int i = 0; i < inputs.Length; i++)
            if (string.Equals(inputs[i].Name, name, StringComparison.Ordinal)) return i;
        return -1;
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
        if (_disposed) throw new ObjectDisposedException(nameof(PaddleOcrLayoutDetector));
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        stride = ImagePixels.ResolveStride(width, stride, format);
        if ((long)width * height > _options.MaxImagePixels)
            throw new InvalidOperationException("Source image exceeds MaxImagePixels.");
        IOcrSession session = _pool.Rent();
        try
        {
            session.Reshape([1, _imShapeLength]);
            Span<float> imShape = session.GetInput(_shapeInput);
            for (int i = 0; i + 1 < imShape.Length; i += 2)
            {
                imShape[i] = Size;
                imShape[i + 1] = Size;
            }
            Span<float> scale = session.GetInput(_scaleInput);
            for (int i = 0; i + 1 < scale.Length; i += 2)
            {
                scale[i] = (float)((double)Size / height);
                scale[i + 1] = (float)((double)Size / width);
            }
            Span<float> image = session.GetInput(_imageInput);
            PPOCRPreprocessV3.Layout(source, width, height, stride, format, image, session.InputIsNhwc, _threads);
            session.RunInternal(image, _imageInput);

            ReadOnlySpan<float> boxes = session.GetOutput(_boxesOutput);
            ReadOnlySpan<float> count = session.GetOutput(_countOutput);
            ReadOnlySpan<float> masks = session.GetOutput(_masksOutput);
            int rows = boxes.Length / 7;
            if (count.Length > 0 && MathCompat.IsFinite(count[0]) && count[0] >= 0 && count[0] < rows)
                rows = (int)count[0];
            int maskArea = _maskSize * _maskSize;
            if (masks.Length < rows * maskArea)
                throw new InvalidDataException("Layout masks are smaller than the detections.");
            return LayoutPostprocess.Run(boxes, rows, masks, maskArea, _maskSize, _maskSize, width, height,
                _labels, _ => _options.ScoreThreshold);
        }
        finally
        {
            _pool.Return(session);
        }
    }

    /// <summary>Class names in model class-id order (25 for PP-DocLayoutV3).</summary>
    public IReadOnlyList<string> Labels => _labels;

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _pool.Dispose();
        _compiled.Dispose();
        if (_ownsModel) _compiled.Model.Dispose();
    }
}
