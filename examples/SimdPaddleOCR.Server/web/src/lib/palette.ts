/** Colors of PP-DocLayoutV4 classes, grouped so related labels share a hue. */
const GROUPS: Record<string, string[]> = {
  '#6366f1': ['doc_title', 'paragraph_title'],
  '#0ea5e9': ['text', 'abstract', 'content', 'reference', 'reference_content', 'aside_text', 'vertical_text'],
  '#10b981': ['table'],
  '#f59e0b': ['image', 'chart', 'header_image', 'footer_image'],
  '#ec4899': ['seal'],
  '#a855f7': ['display_formula', 'inline_formula', 'formula_number', 'algorithm'],
  '#14b8a6': ['figure_title', 'table_title', 'chart_title', 'vision_footnote', 'footnote'],
  '#94a3b8': ['header', 'footer', 'number'],
}

const BY_LABEL = new Map(Object.entries(GROUPS).flatMap(([color, labels]) => labels.map((l) => [l, color] as const)))

export function labelColor(label: string): string {
  return BY_LABEL.get(label) ?? '#64748b'
}

export const CONFIDENCE = { high: '#10b981', medium: '#f59e0b', low: '#f43f5e' } as const
