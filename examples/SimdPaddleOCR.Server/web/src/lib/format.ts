export function formatMs(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return '–'
  if (ms < 1) return '<1 ms'
  if (ms < 1000) return `${Math.round(ms)} ms`
  return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return '–'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let v = bytes, u = 0
  while (v >= 1024 && u < units.length - 1) {
    v /= 1024
    u++
  }
  return `${v >= 100 || u === 0 ? Math.round(v) : v.toFixed(1)} ${units[u]}`
}

export function formatPercent(score: number | null | undefined, digits = 1): string {
  if (score == null || !Number.isFinite(score)) return '–'
  return `${(score * 100).toFixed(digits)}%`
}

export function formatDuration(seconds: number, locale: string): string {
  const d = Math.floor(seconds / 86400), h = Math.floor((seconds % 86400) / 3600), m = Math.floor((seconds % 3600) / 60)
  const zh = locale.startsWith('zh')
  if (d > 0) return zh ? `${d} 天 ${h} 小时` : `${d}d ${h}h`
  if (h > 0) return zh ? `${h} 小时 ${m} 分` : `${h}h ${m}m`
  if (m > 0) return zh ? `${m} 分钟` : `${m}m`
  return zh ? `${Math.floor(seconds)} 秒` : `${Math.floor(seconds)}s`
}

export function relativeTime(date: number, locale: string, now = Date.now()): string {
  const rtf = new Intl.RelativeTimeFormat(locale, { numeric: 'auto' })
  const s = Math.round((date - now) / 1000)
  const abs = Math.abs(s)
  if (abs < 45) return rtf.format(0, 'second')
  if (abs < 2700) return rtf.format(Math.round(s / 60), 'minute')
  if (abs < 64800) return rtf.format(Math.round(s / 3600), 'hour')
  if (abs < 2592000) return rtf.format(Math.round(s / 86400), 'day')
  return new Date(date).toLocaleDateString(locale)
}

/** Confidence tier for coloring: high ≥ 0.9, medium ≥ 0.7, else low. */
export function tier(score: number): 'high' | 'medium' | 'low' {
  return score >= 0.9 ? 'high' : score >= 0.7 ? 'medium' : 'low'
}

export function baseName(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot > 0 ? name.slice(0, dot) : name
}

/** Display name of the configured backend (the server reports the enum name). */
export function backendLabel(backend: string | null | undefined): string {
  return backend === 'Cpu' ? 'CPU' : (backend ?? '–')
}
