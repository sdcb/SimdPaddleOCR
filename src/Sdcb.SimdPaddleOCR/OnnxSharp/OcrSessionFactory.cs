#if NET10_0_OR_GREATER
using System.Runtime.InteropServices;
using MetalEngine = Sdcb.SimdOnnx.Backends.Metal.MetalBackend;
using Sdcb.SimdOnnx.Backends.Vulkan;
#endif

namespace Sdcb.SimdPaddleOCR.OnnxSharp;

/// <summary>
/// Backend-neutral session factory. On net10.0+ it can hand out a GPU-backed session over
/// Sdcb.SimdOnnx — Metal on Apple Silicon (unless overridden), Vulkan elsewhere — resolved as
/// option → SIMD_OCR_BACKEND env → device probe; on netstandard2.0, or when no usable GPU exists,
/// it yields the CPU session.
/// </summary>
internal static class OcrSessionFactory
{
    internal static IOcrSession Create(CompiledModel compiled, OcrBackend backend)
        => CreateResolved(compiled, Resolve(backend));

    private static IOcrSession CreateResolved(CompiledModel compiled, OcrBackend selected)
    {
#if NET10_0_OR_GREATER
        if (selected is GpuBackend gpu)
            return new GpuOcrSession(compiled, gpu is MetalBackend, gpu.AllowCpuFallback);
#endif
        return new CpuOcrSession(compiled);
    }

    internal static bool IsGpuBackend(OcrBackend backend) => Resolve(backend) is GpuBackend;

    private static OcrBackend Resolve(OcrBackend backend)
    {
        if (backend is null) throw new ArgumentNullException(nameof(backend));
        if (backend is CpuBackend) return backend;
        if (backend is not GpuBackend gpu) throw new ArgumentOutOfRangeException(nameof(backend));
#if NET10_0_OR_GREATER
        if (IsMetalSelected(backend))
        {
            if (s_mtl.Value is not null)
                return backend is MetalBackend ? backend : OcrBackend.Metal with { AllowCpuFallback = gpu.AllowCpuFallback };
        }
        else if (VulkanUsable(backend))
            return backend is VulkanBackend ? backend : OcrBackend.Vulkan with { AllowCpuFallback = gpu.AllowCpuFallback };
#endif
        if (!gpu.AllowCpuFallback)
            throw new PlatformNotSupportedException($"No usable GPU for {backend}; CPU fallback is disabled.");
        return OcrBackend.Cpu;
    }

    internal sealed class StageBackend(OcrBackend backend)
    {
        private readonly OcrBackend _selected = Resolve(backend);
        private volatile bool _lastUsedCpu = false;

        internal OcrBackend Effective => _lastUsedCpu ? OcrBackend.Cpu : _selected;

        internal IOcrSession Create(CompiledModel compiled) =>
            CreateResolved(compiled, _selected);

        internal bool CanPool(IOcrSession session)
        {
#if NET10_0_OR_GREATER
            if (session is GpuOcrSession gpu)
            {
                if (gpu.Failed) return false;
                _lastUsedCpu = !gpu.GpuAlive || gpu.UsedCpu;
                gpu.UsedCpu = false;
            }
#endif
            return true;
        }
    }

#if NET10_0_OR_GREATER
    private static string? EnvBackend => Environment.GetEnvironmentVariable("SIMD_OCR_BACKEND");

    private static bool EnvIs(string name) => string.Equals(EnvBackend, name, StringComparison.OrdinalIgnoreCase);

    private static bool IsMetalSelected(OcrBackend backend) => backend switch
    {
        MetalBackend => true,
        VulkanBackend => false,
        _ when EnvIs("metal") => true,
        _ when EnvIs("cpu") || EnvIs("vulkan") => false,
        // Auto: Apple Silicon only (the Metal kernels assume 32-lane simdgroups)
        _ => OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.Arm64,
    };

    private static bool IsVulkanSelected(OcrBackend backend) => backend switch
    {
        _ when OperatingSystem.IsBrowser() || OperatingSystem.IsWasi() => false,
        VulkanBackend => true,
        MetalBackend => false,
        _ when EnvIs("cpu") || EnvIs("metal") => false,
        _ => true,   // Auto: prefer the GPU when the probe succeeds
    };

    private static readonly Lazy<VkBackend?> s_vk = new(() =>
    {
        try
        {
            return VkBackend.TryGetDefault(out VkBackend? b) ? b : null;
        }
        catch { return null; }
    });

    private static readonly Lazy<MetalEngine?> s_mtl = new(() =>
    {
        try
        {
            if (!OperatingSystem.IsMacOS()) return null;
            MetalEngine b = MetalEngine.Default;
            // one stderr breadcrumb per process so CI / users can tell the Metal path engaged
            Console.Error.WriteLine($"[metal] device: {b.DeviceName}");
            return b;
        }
        catch { return null; }
    });

    /// <summary>Auto takes Vulkan on tensor-core devices (fp16 cooperative matrix) and on wide-subgroup
    /// mobile GPUs (Adreno: subgroups never below 64 lanes); other devices only for an explicit choice —
    /// there the CPU kernels win (as before the engine switch).</summary>
    private static bool VulkanUsable(OcrBackend backend)
    {
        if (!IsVulkanSelected(backend) || s_vk.Value is not { } vk) return false;
        bool explicitChoice = backend is VulkanBackend || backend is AutoBackend && EnvIs("vulkan");
        return vk.Device.CooperativeMatrixFp16 || vk.Device.SubgroupSizeMin >= 64 || explicitChoice;
    }

#endif
}
