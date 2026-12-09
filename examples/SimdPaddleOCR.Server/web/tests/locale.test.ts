import { describe, expect, it } from 'vitest'
import { detectLocale, resolveLocale } from '@/i18n/locale'

describe('locale', () => {
  it.each([
    [['zh-CN'], 'zh'], [['zh-TW', 'en'], 'zh'], [['ZH-hk'], 'zh'], [['zh'], 'zh'],
    [['en-US', 'zh-CN'], 'en'], [['ja-JP'], 'en'], [['de'], 'en'], [['fr', 'zh'], 'en'], [[], 'en'], [[''], 'en'],
  ])('%j → %s', (languages, expected) => expect(detectLocale(languages)).toBe(expected))

  it('honours an explicit choice', () => {
    expect(resolveLocale('en', ['zh-CN'])).toBe('en')
    expect(resolveLocale('zh', ['ja'])).toBe('zh')
    expect(resolveLocale('auto', ['zh-CN'])).toBe('zh')
  })
})
