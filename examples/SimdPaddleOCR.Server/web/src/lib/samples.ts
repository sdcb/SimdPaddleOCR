import type { Mode } from '@/api/types'

export interface Sample {
  file: string
  /** i18n key under samples.* */
  key: string
  modes: Mode[]
  /** options the sample needs, e.g. the language of the text */
  options?: Record<string, string | boolean>
}

export const SAMPLES: Sample[] = [
  { file: 'sample.jpg', key: 'label', modes: ['ocr'] },
  { file: 'layout.jpg', key: 'paper', modes: ['document', 'ocr'] },
  { file: 'layout-rot90.jpg', key: 'rotated', modes: ['document', 'ocr'], options: { orientation: true } },
  { file: 'table-wired.jpg', key: 'wired', modes: ['table'] },
  { file: 'table-wireless.png', key: 'wireless', modes: ['table'] },
  { file: 'seal.png', key: 'seal', modes: ['seal'] },
  { file: 'unwarp.jpg', key: 'curved', modes: ['unwarp', 'ocr', 'document'], options: { unwarp: true } },
  { file: 'korean.png', key: 'korean', modes: ['ocr'], options: { language: 'korean', model: 'medium' } },
]

export const sampleUrl = (file: string) => `/samples/${file}`

export function samplesFor(mode: Mode): Sample[] {
  return SAMPLES.filter((s) => s.modes.includes(mode)).sort((a, b) => a.modes.indexOf(mode) - b.modes.indexOf(mode))
}
