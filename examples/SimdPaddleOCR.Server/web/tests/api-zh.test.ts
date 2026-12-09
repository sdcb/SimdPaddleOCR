import { describe, expect, it } from 'vitest'
import { API_ZH } from '@/i18n/api-zh'
import { ENDPOINTS } from '@/lib/spec'

describe('Chinese API reference', () => {
  const english = new Set(ENDPOINTS.flatMap((e) => [e.summary, e.description, ...e.params.map((p) => p.description)]).filter(Boolean))

  it('translates every sentence of the OpenAPI document', () => {
    expect([...english].filter((s) => !(s in API_ZH))).toEqual([])
  })

  it('has no entries for text the document no longer has', () => {
    expect(Object.keys(API_ZH).filter((s) => !english.has(s))).toEqual([])
  })
})
