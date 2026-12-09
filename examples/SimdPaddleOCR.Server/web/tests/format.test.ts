import { describe, expect, it } from 'vitest'
import { baseName, formatBytes, formatDuration, formatMs, formatPercent, tier } from '@/lib/format'

describe('format', () => {
  it('formats durations in ms', () => {
    expect([formatMs(undefined), formatMs(0.4), formatMs(41.6), formatMs(1234), formatMs(12345)]).toEqual(['–', '<1 ms', '42 ms', '1.23 s', '12.3 s'])
  })
  it('formats bytes', () => {
    expect([formatBytes(512), formatBytes(1536), formatBytes(200 * 1024 * 1024)]).toEqual(['512 B', '1.5 KB', '200 MB'])
  })
  it('formats percentages and tiers', () => {
    expect(formatPercent(0.9876)).toBe('98.8%')
    expect([tier(0.95), tier(0.8), tier(0.2)]).toEqual(['high', 'medium', 'low'])
  })
  it('formats uptime in both languages', () => {
    expect(formatDuration(90061, 'en')).toBe('1d 1h')
    expect(formatDuration(3720, 'zh')).toBe('1 小时 2 分')
    expect(formatDuration(5, 'en')).toBe('5s')
  })
  it('strips one extension', () => {
    expect([baseName('a.b.jpg'), baseName('.env'), baseName('scan')]).toEqual(['a.b', '.env', 'scan'])
  })
})
