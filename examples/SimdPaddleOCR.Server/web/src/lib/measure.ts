let ctx: CanvasRenderingContext2D | null | undefined
const cache = new Map<string, number>()

/** Width of text in CSS pixels, for sizing SVG label backgrounds. */
export function textWidth(text: string, font = '600 11px "Inter Variable", "PingFang SC", "Microsoft YaHei UI", sans-serif'): number {
  const key = font + '\u0000' + text
  let w = cache.get(key)
  if (w !== undefined) return w
  ctx ??= document.createElement('canvas').getContext('2d')
  if (!ctx) return text.length * 7
  ctx.font = font
  w = ctx.measureText(text).width
  if (cache.size > 2000) cache.clear()
  cache.set(key, w)
  return w
}
