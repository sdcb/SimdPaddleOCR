import DOMPurify from 'dompurify'

/** Only the structure the server emits survives: table tags with colspan / rowspan; cell text is already escaped. */
export function sanitizeTable(html: string): string {
  return DOMPurify.sanitize(html, {
    ALLOWED_TAGS: ['table', 'thead', 'tbody', 'tr', 'td', 'th'],
    ALLOWED_ATTR: ['colspan', 'rowspan'],
  })
}

/**
 * The table as a grid of strings, spans expanded: a merged cell's text is in its top-left slot, the slots it
 * covers are empty strings (what Excel does when it unmerges).
 */
export function tableGrid(html: string): string[][] {
  const doc = new DOMParser().parseFromString(sanitizeTable(html), 'text/html')
  const grid: string[][] = []
  doc.querySelectorAll('tr').forEach((tr, r) => {
    grid[r] ??= []
    let c = 0
    for (const cell of tr.querySelectorAll('td,th')) {
      while (grid[r]![c] !== undefined) c++
      const rows = Math.max(1, Number(cell.getAttribute('rowspan')) || 1)
      const cols = Math.max(1, Number(cell.getAttribute('colspan')) || 1)
      for (let dr = 0; dr < rows; dr++) {
        grid[r + dr] ??= []
        for (let dc = 0; dc < cols; dc++) grid[r + dr]![c + dc] = dr === 0 && dc === 0 ? (cell.textContent ?? '').trim() : ''
      }
      c += cols
    }
  })
  const width = Math.max(0, ...grid.map((row) => row.length))
  return grid.map((row) => Array.from({ length: width }, (_, i) => row[i] ?? ''))
}

/** Tab-separated, the format Excel and Sheets take from the clipboard. */
export function toTsv(grid: string[][]): string {
  return grid.map((row) => row.map((v) => v.replace(/[\t\r\n]+/g, ' ')).join('\t')).join('\n')
}

/** RFC 4180 CSV with a UTF-8 BOM so Excel opens Chinese text correctly. */
export function toCsv(grid: string[][]): string {
  const cell = (v: string) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v)
  return '﻿' + grid.map((row) => row.map(cell).join(',')).join('\r\n') + '\r\n'
}
