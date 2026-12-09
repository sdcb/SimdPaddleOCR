import { describe, expect, it } from 'vitest'
import { joinLines } from '@/lib/text'

describe('joinLines', () => {
  it('matches the server rules', () => {
    expect(joinLines('we per-\nformed a\n study')).toBe('we performed a study')
    expect(joinLines('error-\nBar')).toBe('error- Bar')
    expect(joinLines('读懂每一\n份文档')).toBe('读懂每一份文档')
    expect(joinLines('价格\n100 元')).toBe('价格 100 元')
    expect(joinLines('  a \n\n b ')).toBe('a b')
    expect(joinLines('')).toBe('')
  })
})
