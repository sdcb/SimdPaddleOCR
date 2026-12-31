# 模型加载、配置与 GPU

**中文** | [English](../en/options.md)

## 模型包与本地模型

模型包从程序集嵌入资源直接加载，不会解压或写入临时文件。

PP-OCRv6 模型包实现 `IPaddleOcrModelProvider`，提供 `Name`、`Kind`、`Format`、语言和版本元数据以及 `OpenRead()` / `OpenReadAsync()`。完整 OCR 组合由 `PaddleOcrModelBundle` 表达（DET、REC、字典和可选 CLS），例如 `ChineseV6TinyModels.Default`。单个模型也可被其他推理实现消费，例如 `ChineseV6TinyModel.Detection.OpenReadAsync()`。

文档理解和多语种模型包（在 [SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models) 仓库）不实现 `IPaddleOcrModelProvider`，只暴露 `OpenRead()` 等 `Stream` 入口。

`PaddleOcrDetector`、`PaddleOcrClassifier`、`PaddleOcrRecognizer`、`PaddleOcrDocumentOrientationClassifier` 和 `PaddleOcrAll` 都提供 Stream 加载入口；解析完成后不会继续保留完整的 ONNX 原始字节。

核心不下载模型。使用本地 DET、CLS、REC 和字典文件时：

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(
    detectionPath: "models/det.onnx",
    classificationPath: "models/cls.onnx",
    recognitionPath: "models/rec.onnx",
    dictionaryPath: "models/ppocr_keys.txt");
```

## PaddleOcrOptions

两套并行不要混用：

- `DetIntraOpThreads` 是检测图内的卷积线程（一份 session，默认最多 8）。
- `LineWorkerCount` 是一行一组的 CLS/REC worker 路数（每路一个 session）。这是上限，实际取 `min(请求, ProcessorCount)`；`0` 为 `min(ProcessorCount, 4)`。

检测阈值、边界长度、方向分类、动态识别宽度和 Session 缓存上限等也在同一组 options 里。

## GPU 后端

默认 `OcrBackend.Auto`：有满足条件的 GPU 就用，没有就留在 CPU，不用改代码。想固定后端，检测、方向、识别三个模型可以分别指定：

```csharp
using PaddleOcrAll ocr = await PaddleOcrAll.LoadAsync(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Detector   = new PaddleOcrDetectorOptions   { Backend = OcrBackend.Vulkan },
    Recognizer = new PaddleOcrRecognizerOptions { Backend = OcrBackend.Vulkan },
    Classifier = new PaddleOcrClassifierOptions { Backend = OcrBackend.Vulkan },
});
```

Vulkan 直连系统加载器，macOS arm64 走 Metal。完全不用 GPU 就显式 `OcrBackend.Cpu`。GPU 后端只在 `net10.0` 下可用。文档理解和多语种的入口类也在各自的 Options 里提供 `Backend`。

`Backend` 是配置值。`ocr.Detector.EffectiveBackend`、`ocr.Classifier?.EffectiveBackend` 和 `ocr.Recognizer.EffectiveBackend` 在首次使用前表示探测选中的后端，之后表示该阶段最近归还的会话所用的后端。设备丢失时可能暂时显示 `Cpu`，恢复后再次显示 `Vulkan`。并发时这不是单个请求的执行记录。

默认允许 GPU 不可用或执行失败时回退 CPU。需要强制使用 Vulkan 时，在每个启用阶段的选项中设置 `Backend = OcrBackend.Vulkan with { AllowCpuFallback = false }`。也可以将同一个不可变配置传给多个阶段。探测失败时构造或加载会抛出 `PlatformNotSupportedException`；模型按需编译，运行时的 GPU 错误在预热或推理时原样抛出。`Metal` 和 `Auto` 也支持此设置；严格模式下 `Auto` 必须选中 GPU。Vulkan 使用系统内存暂存数据仍属于 GPU 执行。

**3.1 迁移（计划中的破坏性变更）：** `OcrBackend` 从枚举改为 record，`Backend = OcrBackend.Vulkan` 等写法不变，但现有应用需要重新编译。`EffectiveBackend` 直接返回 `OcrBackend`。判断后端类型用 `ocr.Recognizer.EffectiveBackend is VulkanBackend`，因为 record 相等性还会比较配置。`switch` 可匹配 `AutoBackend`、`CpuBackend`、`VulkanBackend` 和 `MetalBackend`。原先使用枚举常量的特性参数或配置绑定需要改用字符串等形式，再映射到对应预设；示例服务器仍支持 `OCR:Backend` 的原有名称。

### GPU 模式的 CPU 线程预算

GPU OCR 仍在 CPU 上执行裁剪、缩放归一化，以及识别结果的词表投影和 ArgMax。可分别通过 `PreprocessWorkerCount` 与 `GpuCtcIntraOpThreads` 控制这些阶段的线程数：

```csharp
var options = new PaddleOcrOptions
{
    Detector = new() { Backend = OcrBackend.Vulkan },
    Classifier = new() { Backend = OcrBackend.Vulkan },
    Recognizer = new() { Backend = OcrBackend.Vulkan },
    GpuCtcIntraOpThreads = 4,
    PreprocessWorkerCount = 6
};
using var ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default, options);
```

- 两项默认 `0`，即自动预算；显式值允许 `1..16`，并限制到逻辑处理器数。
- `GpuCtcIntraOpThreads` 不限制纯 CPU 推理，也不限制 GPU 失败后 CPU 图算子的预算。
- `PreprocessWorkerCount` 在 CPU 模式也限制透视裁剪，但不改变检测预处理或图算子预算。

多张图片可共享同一实例，由调用端限制图片并发，例如 `ParallelOptions.MaxDegreeOfParallelism = 2`。图片并发与文本行 `LineWorkerCount` 是不同维度。降低每次调用的线程数可能降低进程 CPU，也可能降低吞吐或增加单张延迟；应在相同模型、图片尺寸和方向分类选项下预热后比较，分别观察批量吞吐与单张延迟。上例的 `4/6` 只是测试起点，不是所有设备的最优参数。

### 单独使用识别器时的线程数

单独使用 `PaddleOcrRecognizer` 时，`PaddleOcrRecognizerOptions.IntraOpThreads` 设置每次调用的 CPU 算子线程数。默认 `0`，使用全部逻辑处理器，最多 8；显式值允许 `1..16`。设为 `1` 时模型图在调用线程上执行，同时识别多少行、用什么线程优先级都由调用端决定：

```csharp
using var recognizer = new PaddleOcrRecognizer(model, dictionary, new PaddleOcrRecognizerOptions
{
    Backend = OcrBackend.Cpu,
    IntraOpThreads = 1
});
```

`PaddleOcrAll` 忽略此选项，按行 worker 数（`LineWorkerCount`）分配核心。

## 字符白名单 / 黑名单

事先知道只会出现某一类字符（单号、金额、电话、车牌、序列号）时，可以只允许输出指定的字符。v6 字典很大，形状相近的字符会互相混淆（口 / O / 0、丨 / l / 1 / I、全角和半角标点），白名单能直接排除这类错误：

```csharp
// 每次调用指定
PaddleOcrResult result = ocr.Run(bgr, width, height,
    options: new() { CharacterFilter = PaddleOcrCharacterFilter.Digits });

// 或者作为识别器的默认值，每次调用都生效
using PaddleOcrAll ocr = PaddleOcrAll.Load(ChineseV6TinyModels.Default, new PaddleOcrOptions
{
    Recognizer = new() { CharacterFilter = new PaddleOcrCharacterFilter(allowed: "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ") },
});
```

- `new PaddleOcrCharacterFilter(allowed, blocked)`：`allowed` 为 null 表示不限制，`blocked` 是永远不输出的字符，两者可以同时用。内置 `Digits`（0-9）、`PrintableAscii`（U+0020–U+007E）和 `None`。
- 每次调用的 `PaddleOcrRunOptions.CharacterFilter` 优先于 `PaddleOcrRecognizerOptions.CharacterFilter`；传 `PaddleOcrCharacterFilter.None` 可以在这一次调用里取消默认值。`PaddleOcrRecognizer.Recognize` 用法相同。
- 规则：CTC 的 blank 永远保留。一个字典标签只有每个字符都被允许、且没有字符被屏蔽时才允许（代理对、天城文字符簇这种多字符标签也一样）。空格按 `' '` 判断；空格不被允许时，`SpaceGapRatio` 也不会插入空格。
- 分数：每个字的概率只在允许的类别（含 blank）里做 softmax，即把其余类别当成 −∞ 重新归一化。所以模型本来更倾向白名单外的字时，过滤后的分数仍可能很高。
- 性能：过滤器在识别器里按实例缓存，复用同一个实例就只准备一次。白名单小于 1024 个类别时只计算允许的类别，比不过滤还快；更大的白名单抽出对应的列后仍走融合内核。CPU、Vulkan、Metal 结果一致。

`dataset/` 100 张图里标注为纯 ASCII 的 448 行（CPU，按 `evaluate.py` 口径只统计这些行），白名单用 `PrintableAscii`：

| 检测模型 | v6 识别 | v6 识别 + 白名单 | en_PP-OCRv5 识别 |
|---|---:|---:|---:|
| tiny | 406 行 / 301 字错 / 45.9 ms | 410 行 / 246 字错 / 34.0 ms | 398 行 / 255 字错 / 125.2 ms |
| small | 440 行 / 72 字错 / 106.7 ms | 440 行 / 63 字错 / 98.9 ms | 415 行 / 88 字错 / 140.0 ms |
| medium | 444 行 / 47 字错 / 489.7 ms | 444 行 / 38 字错 / 478.4 ms | 418 行 / 65 字错 / 297.2 ms |

每格依次是：精确匹配行数（共 448）、字符编辑距离之和（共 16445 字）、每张图端到端耗时（5800X CPU，含检测）。白名单让 tiny 多对 4 行、三档的字符错误少 12%～19%，同时更快；en_PP-OCRv5 在这组数据上不如 v6。注意这些图里还有中文行，白名单把它们也限制成了 ASCII（不计分），所以只有确定整张图都不含白名单外的字符时才适合按页设置；否则按字段裁剪后用 `PaddleOcrRecognizer.Recognize` 单独设置。复现：`Sdcb.SimdPaddleOCR.Tests --filter-eval --input dataset`。

## 逐字坐标框

`Run` 传 `PaddleOcrRunOptions { ReturnCtcAlignment = true }` 后，每行会带上 `CtcSpans`，调 `EstimateCharacterBoxes()` 得到逐字符四边形坐标：

```csharp
PaddleOcrResult result = ocr.Run(bgr, width, height, options: new() { ReturnCtcAlignment = true });
foreach (PaddleOcrLine line in result.Lines)
    foreach (PaddleOcrCharacterBox ch in line.EstimateCharacterBoxes())
        Console.WriteLine($"{ch.Text} @ ({ch.X1:F0},{ch.Y1:F0})");
```

字符框由 CTC 对齐估算（字符间空白按中点切），适合做按字覆盖、打码。默认 `false`，不需要就不付这部分开销。

## 原始逐帧分数

`PaddleOcrRecognizer.RecognizeFrameScores` 返回一行文本每个时间步的类别分数，而不是解码后的文本，用于自行实现 CTC 解码（beam search、词典或语言模型重打分）：

```csharp
using PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(crop, width, height);
for (int t = 0; t < scores.TimeSteps; t++)
{
    ReadOnlySpan<float> row = scores.GetRow(t);   // ClassCount 个值：0 是 blank，1..N 是字典标签，N + 1 是空格
}
```

裁剪图的预处理与 `Recognize` 相同，每行贪心 argmax 得到的类别就是 `Recognize` 解码的类别；不应用字符过滤，也不做从右到左重排。

- 计算图以 softmax 结尾时（通常如此），`Kind` 为 `Logits`：这些值是该 softmax 的输入，需要概率时请自行做 softmax。否则为 `ModelOutput`：即计算图自身的输出，库不判断其含义。它可能是未归一化的 logits，取对数或跳过归一化之前请先确认模型的输出约定。
- 返回结果持有一份分数副本，大小为 `TimeSteps × ClassCount × sizeof(float)` 字节。以 18,710 类的模型、80 个时间步为例，每行 5,987,200 字节（约 5.71 MiB）。副本可能来自内存池，但这么大的副本每次调用都会重新分配，通常位于大对象堆（LOH），因此 GC 开销会高于 `Recognize`。
- 用完后请释放（Dispose）结果，之后不要再使用 `Values` 或 `GetRow` 返回的 span。
- 识别大量文本行时，可以传入一个缓冲区重复使用。缓冲区不够大时会自动换成更大的数组；每次调用都会覆盖上一次的分数，因此每个线程要用各自的缓冲区：

```csharp
float[]? buffer = null;
foreach (var (crop, width, height) in crops)
{
    using PaddleOcrFrameScores scores = recognizer.RecognizeFrameScores(crop, width, height, ref buffer);
    // 在下一次调用之前完成解码
}
```
