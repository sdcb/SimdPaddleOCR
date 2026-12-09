import DOMPurify from 'dompurify'
import MarkdownIt from 'markdown-it'

const md = new MarkdownIt({ html: true, linkify: false, typographer: false, breaks: false })

export interface PlaceholderLabels {
  image: string
  chart: string
  formula: string
}

/**
 * Renders the server's Markdown. It contains HTML tables and `<!-- image -->` style placeholders; the result is
 * sanitized down to text formatting and table tags.
 */
export function renderMarkdown(source: string, labels: PlaceholderLabels): string {
  const withPlaceholders = source.replace(/^<!-- (image|chart|formula) -->$/gm, (_, kind: keyof PlaceholderLabels) =>
    `<div class="md-placeholder">${escapeHtml(labels[kind])}</div>`)
  return DOMPurify.sanitize(md.render(withPlaceholders), {
    ALLOWED_TAGS: ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'em', 'strong', 'blockquote', 'br', 'hr', 'ul', 'ol', 'li',
      'code', 'pre', 'table', 'thead', 'tbody', 'tr', 'td', 'th', 'div'],
    ALLOWED_ATTR: ['colspan', 'rowspan', 'class'],
  })
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
}
