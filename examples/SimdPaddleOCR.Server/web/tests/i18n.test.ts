// @vitest-environment node
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import en from '@/i18n/en'
import zh from '@/i18n/zh'

function keys(o: unknown, prefix = ''): string[] {
  if (typeof o !== 'object' || o === null) return [prefix]
  return Object.entries(o).flatMap(([k, v]) => keys(v, prefix ? `${prefix}.${k}` : k))
}

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((f) => {
    const p = join(dir, f)
    return statSync(p).isDirectory() ? files(p) : /\.(vue|ts)$/.test(f) ? [p] : []
  })
}

// the set of names: an English plural form repeats {n}
const params = (s: string) => [...new Set([...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]))].sort()
const at = (o: unknown, key: string) => key.split('.').reduce<unknown>((x, k) => (x as Record<string, unknown> | undefined)?.[k], o)

describe('i18n', () => {
  const enKeys = keys(en), zhKeys = keys(zh)

  it('has the same keys in English and Chinese', () => {
    expect(zhKeys.filter((k) => !enKeys.includes(k))).toEqual([])
    expect(enKeys.filter((k) => !zhKeys.includes(k))).toEqual([])
  })

  it('uses the same placeholders in both languages', () => {
    const mismatched = enKeys.filter((k) => {
      const a = at(en, k), b = at(zh, k)
      return typeof a === 'string' && typeof b === 'string' && params(a).join() !== params(b).join()
    })
    expect(mismatched).toEqual([])
  })

  it('has no empty strings', () => {
    expect(enKeys.filter((k) => at(en, k) === '')).toEqual([])
    expect(zhKeys.filter((k) => at(zh, k) === '')).toEqual([])
  })

  it('defines every literal key the source uses', () => {
    const src = fileURLToPath(new URL('../src', import.meta.url))
    const used = new Set<string>()
    for (const f of files(src)) {
      if (f.includes(join('src', 'i18n'))) continue
      for (const m of readFileSync(f, 'utf8').matchAll(/\b(?:\$t|t|te)\(\s*'([\w.]+)'/g)) used.add(m[1]!)
    }
    expect(used.size).toBeGreaterThan(50)
    expect([...used].filter((k) => at(en, k) === undefined).sort()).toEqual([])
  })
})
