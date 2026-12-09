export function downloadBlob(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.append(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 30_000)
}

export function downloadText(text: string, name: string, type = 'text/plain;charset=utf-8'): void {
  downloadBlob(new Blob([text], { type }), name)
}

export function json(value: unknown): string {
  return JSON.stringify(value, null, 2) + '\n'
}

export async function copyText(text: string): Promise<void> {
  if (navigator.clipboard?.writeText && window.isSecureContext) return navigator.clipboard.writeText(text)
  // plain-HTTP intranet deployments have no async clipboard API
  const ta = document.createElement('textarea')
  ta.value = text
  ta.setAttribute('readonly', '')
  ta.style.cssText = 'position:fixed;top:-1000px;opacity:0'
  document.body.append(ta)
  ta.select()
  const ok = document.execCommand('copy')
  ta.remove()
  if (!ok) throw new Error('copy failed')
}

export function canCopyImage(): boolean {
  return window.isSecureContext && typeof ClipboardItem !== 'undefined' && !!navigator.clipboard?.write
}

export async function copyImage(blob: Promise<Blob>): Promise<void> {
  // the ClipboardItem must be created synchronously in the gesture (Safari)
  await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })])
}
