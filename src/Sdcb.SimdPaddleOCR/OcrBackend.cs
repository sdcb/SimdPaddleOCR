namespace Sdcb.SimdPaddleOCR;

/// <summary>Immutable backend configuration. Use a <c>with</c> expression to customize a preset.</summary>
public abstract record OcrBackend
{
    private protected OcrBackend() { }

    public static AutoBackend Auto { get; } = new();
    public static CpuBackend Cpu { get; } = new();
    public static VulkanBackend Vulkan { get; } = new();
    public static MetalBackend Metal { get; } = new();

    public sealed override string ToString() => this switch
    {
        AutoBackend => nameof(Auto),
        CpuBackend => nameof(Cpu),
        VulkanBackend => nameof(Vulkan),
        MetalBackend => nameof(Metal),
        _ => GetType().Name,
    };
}

/// <summary>Always use CPU inference.</summary>
public sealed record CpuBackend : OcrBackend;

/// <summary>Settings shared by automatic and explicit GPU selection.</summary>
public abstract record GpuBackend : OcrBackend
{
    private protected GpuBackend() { }

    /// <summary>Allow CPU inference if GPU selection or execution fails. Defaults to true.</summary>
    public bool AllowCpuFallback { get; init; } = true;
}

/// <summary>Select a GPU automatically when available and suitable.</summary>
public sealed record AutoBackend : GpuBackend;

/// <summary>Request Vulkan inference.</summary>
public sealed record VulkanBackend : GpuBackend;

/// <summary>Request Metal inference on macOS.</summary>
public sealed record MetalBackend : GpuBackend;
