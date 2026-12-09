#if !NET
namespace System.Runtime.CompilerServices
{
    // records and init-only setters on .NET Framework
    internal static class IsExternalInit { }
}
#endif
