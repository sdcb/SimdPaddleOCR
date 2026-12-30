#if NET10_0_OR_GREATER
using System.Runtime.InteropServices;
using Sdcb.SimdOnnx.Backends.Metal;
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
        => CreateResolved(compiled, Resolve(backend), allowCpuFallback: true);

    internal static IOcrSession CreateResolved(CompiledModel compiled, OcrBackend backend, bool allowCpuFallback)
    {
#if NET10_0_OR_GREATER
        if (backend is OcrBackend.Metal or OcrBackend.Vulkan)
            return new GpuOcrSession(compiled, backend == OcrBackend.Metal, allowCpuFallback);
#endif
        return new CpuOcrSession(compiled);
    }

    /// <summary>True when the option resolves to a GPU session on the probed device.</summary>
    internal static bool IsGpuBackend(OcrBackend backend) => Resolve(backend) != OcrBackend.Cpu;

    internal static OcrBackend Resolve(OcrBackend backend, bool allowCpuFallback = true)
    {
#if NET10_0_OR_GREATER
        if (IsMetalSelected(backend))
        {
            if (s_mtl.Value is not null) return OcrBackend.Metal;
        }
        else if (VulkanUsable(backend)) return OcrBackend.Vulkan;
#endif
        if (!allowCpuFallback && backend != OcrBackend.Cpu)
            throw new PlatformNotSupportedException($"No usable GPU for {backend}; CPU fallback is disabled.");
        return OcrBackend.Cpu;
    }

    internal sealed class StageBackend(OcrBackend backend, bool allowCpuFallback)
    {
        private readonly OcrBackend _selected = OcrSessionFactory.Resolve(backend, allowCpuFallback);
        private volatile bool _lastUsedCpu = false;

        internal OcrBackend Effective => _lastUsedCpu ? OcrBackend.Cpu : _selected;

        internal IOcrSession Create(CompiledModel compiled) =>
            OcrSessionFactory.CreateResolved(compiled, _selected, allowCpuFallback);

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
        OcrBackend.Metal => true,
        OcrBackend.Cpu or OcrBackend.Vulkan => false,
        _ when EnvIs("metal") => true,
        _ when EnvIs("cpu") || EnvIs("vulkan") => false,
        // Auto: Apple Silicon only (the Metal kernels assume 32-lane simdgroups)
        _ => OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.Arm64,
    };

    private static bool IsVulkanSelected(OcrBackend backend) => backend switch
    {
        _ when OperatingSystem.IsBrowser() || OperatingSystem.IsWasi() => false,
        OcrBackend.Vulkan => true,
        OcrBackend.Cpu or OcrBackend.Metal => false,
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

    private static readonly Lazy<MetalBackend?> s_mtl = new(() =>
    {
        try
        {
            if (!OperatingSystem.IsMacOS()) return null;
            MetalBackend b = MetalBackend.Default;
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
        bool explicitChoice = backend == OcrBackend.Vulkan || backend == OcrBackend.Auto && EnvIs("vulkan");
        return vk.Device.CooperativeMatrixFp16 || vk.Device.SubgroupSizeMin >= 64 || explicitChoice;
    }

#endif
}
