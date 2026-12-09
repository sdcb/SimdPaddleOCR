// @vitest-environment jsdom
// DOMPurify leaves attributes on table markup under happy-dom; jsdom matches the browsers.
import { describe, expect, it } from 'vitest'
import { sanitizeTable, tableGrid, toCsv, toTsv } from '@/lib/table'

describe('table export', () => {
  it('keeps only table structure', () => {
    const html = sanitizeTable('<table onclick="x()"><tr><td colspan="2" style="color:red"><img src=x onerror=alert(1)>a</td></tr><script>alert(1)</script></table>')
    expect(html).not.toMatch(/onclick|style|img|script|onerror/)
    expect(html).toContain('colspan="2"')
    expect(html).toContain('a</td>')
  })

  it('expands row and column spans', () => {
    const grid = tableGrid('<table><tr><td rowspan="2">A</td><td colspan="2">B</td></tr><tr><td>C</td><td>D</td></tr><tr><td>E</td></tr></table>')
    expect(grid).toEqual([
      ['A', 'B', ''],
      ['', 'C', 'D'],
      ['E', '', ''],
    ])
  })

  it('writes TSV without breaking cells', () => {
    expect(toTsv([['a\tb', 'c\nd'], ['名称', '40']])).toBe('a b\tc d\n名称\t40')
  })

  it('writes RFC 4180 CSV with a BOM', () => {
    const csv = toCsv([['say "hi"', 'a,b', 'x'], ['line\nbreak', '', '中文']])
    expect(csv.charCodeAt(0)).toBe(0xfeff)
    expect(csv.slice(1)).toBe('"say ""hi""","a,b",x\r\n"line\nbreak",,中文\r\n')
  })
})
