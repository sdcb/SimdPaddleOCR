// Draws recognized text over the image in place of the original: per line (or per character), the background is
// estimated from the pixels inside the box, the box is filled with it, and the text is drawn in the estimated ink
// color at the largest size that fits.
import { canvasOf } from './image'
import { quadGeometry, type QuadGeometry } from './geometry'

const FONT = '"Inter Variable", "PingFang SC", "Microsoft YaHei UI", "Noto Sans CJK SC", sans-serif'

type Rgb = [number, number, number]

export interface OverlayLine {
  text: string
  polygon: number[][]
  characters?: { text: string; polygon: number[][] }[] | null
}

const luma = (c: Rgb) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
const colorDist = (a: Rgb, b: Rgb) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
const css = (c: Rgb) => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`

function median(values: number[]): number {
  if (!values.length) return 0
  const s = values.slice().sort((a, b) => a - b)
  return s[(s.length / 2) | 0]!
}

function contrastInk(bg: Rgb): Rgb {
  return luma(bg) > 140 ? [17, 17, 17] : [245, 245, 247]
}

function cross(o: number[], a: number[], b: number[]) {
  return (a[0]! - o[0]!) * (b[1]! - o[1]!) - (a[1]! - o[1]!) * (b[0]! - o[0]!)
}

function inQuad(x: number, y: number, q: number[][]): boolean {
  let sign = 0
  for (let i = 0; i < 4; i++) {
    const v = cross(q[i]!, q[(i + 1) % 4]!, [x, y])
    if (v === 0) continue
    const s = Math.sign(v)
    if (sign === 0) sign = s
    else if (s !== sign) return false
  }
  return true
}

/** Pixels inside the quad, sampled from the untouched image. */
function interior(pixels: ImageData, q: number[][]): Rgb[] {
  const xs = q.map((p) => p[0]!), ys = q.map((p) => p[1]!)
  const x1 = Math.max(0, Math.floor(Math.min(...xs) - 1)), y1 = Math.max(0, Math.floor(Math.min(...ys) - 1))
  const x2 = Math.min(pixels.width, Math.ceil(Math.max(...xs) + 1)), y2 = Math.min(pixels.height, Math.ceil(Math.max(...ys) + 1))
  // large boxes: sample a grid of at most ~40k points
  const step = Math.max(1, Math.floor(Math.sqrt(((x2 - x1) * (y2 - y1)) / 40000)))
  const out: Rgb[] = []
  const d = pixels.data
  for (let y = y1; y < y2; y += step) {
    for (let x = x1; x < x2; x += step) {
      if (!inQuad(x + 0.5, y + 0.5, q)) continue
      const i = (y * pixels.width + x) * 4
      out.push([d[i]!, d[i + 1]!, d[i + 2]!])
    }
  }
  return out
}

/** The most common color, unless dense dark text wins and a light paper color is the runner-up. */
function background(px: Rgb[]): Rgb {
  if (!px.length) return [255, 255, 255]
  const buckets = new Map<number, { n: number; r: number; g: number; b: number }>()
  for (const [r, g, b] of px) {
    const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4)
    let rec = buckets.get(key)
    if (!rec) buckets.set(key, (rec = { n: 0, r: 0, g: 0, b: 0 }))
    rec.n++
    rec.r += r
    rec.g += g
    rec.b += b
  }
  let best: { n: number; r: number; g: number; b: number } | undefined, second: typeof best
  for (const rec of buckets.values()) {
    if (!best || rec.n > best.n) {
      second = best
      best = rec
    } else if (!second || rec.n > second.n) second = rec
  }
  const color = (r: NonNullable<typeof best>): Rgb => [r.r / r.n, r.g / r.n, r.b / r.n]
  const bg = color(best!)
  if (second && best!.n < px.length * 0.55 && luma(bg) < 80 && luma(color(second)) > 140) return color(second)
  return bg
}

function ink(px: Rgb[], bg: Rgb): Rgb | null {
  const cores = px.map((p) => ({ p, d: colorDist(p, bg) })).filter((c) => c.d >= 16)
  if (!cores.length) return null
  const cutoff = median(cores.map((c) => c.d))
  const strong = cores.filter((c) => c.d >= cutoff)
  return [0, 1, 2].map((k) => median(strong.map((c) => c.p[k]!))) as Rgb
}

function fill(ctx: CanvasRenderingContext2D, q: number[][], color: Rgb) {
  ctx.beginPath()
  ctx.moveTo(q[0]![0]!, q[0]![1]!)
  for (let i = 1; i < q.length; i++) ctx.lineTo(q[i]![0]!, q[i]![1]!)
  ctx.closePath()
  ctx.fillStyle = css(color)
  ctx.fill()
}

function fitFont(ctx: CanvasRenderingContext2D, text: string, maxW: number, maxH: number): number {
  let lo = 4, hi = Math.max(6, maxH * 0.86), best = 4
  while (hi - lo > 0.5) {
    const mid = (lo + hi) / 2
    ctx.font = `600 ${mid}px ${FONT}`
    const m = ctx.measureText(text)
    const h = (m.actualBoundingBoxAscent || mid * 0.8) + (m.actualBoundingBoxDescent || mid * 0.2)
    if (m.width <= maxW && h <= maxH) {
      best = mid
      lo = mid
    } else hi = mid
  }
  return best
}

function drawText(ctx: CanvasRenderingContext2D, g: QuadGeometry, text: string, size: number, color: Rgb) {
  ctx.save()
  ctx.translate(g.cx, g.cy)
  ctx.rotate(g.angle)
  ctx.font = `600 ${size}px ${FONT}`
  ctx.fillStyle = css(color)
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, 0, 0)
  ctx.restore()
}

/** The image with every line's text drawn in place. */
export function renderTextOverlay(source: CanvasImageSource, width: number, height: number, lines: OverlayLine[]): HTMLCanvasElement {
  const canvas = canvasOf(width, height)
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!
  ctx.drawImage(source, 0, 0)
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height)
  // sample everything first: filled boxes must not influence the neighbours' colors
  const jobs = lines.flatMap((line) => {
    const g = quadGeometry(line.polygon)
    if (!g || g.len < 2 || g.ht < 2) return []
    const px = interior(pixels, line.polygon)
    const bg = background(px)
    return [{ line, g, bg, ink: ink(px, bg) ?? contrastInk(bg) }]
  })
  for (const j of jobs) fill(ctx, j.line.polygon, j.bg)
  for (const j of jobs) {
    if (!j.line.text) continue
    drawText(ctx, j.g, j.line.text, fitFont(ctx, j.line.text, j.g.len * 0.95, j.g.ht * 0.9), j.ink)
  }
  return canvas
}

/** Like renderTextOverlay, but each character at its own box, one font size per line. */
export function renderCharacterOverlay(source: CanvasImageSource, width: number, height: number, lines: OverlayLine[]): HTMLCanvasElement {
  const canvas = canvasOf(width, height)
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!
  ctx.drawImage(source, 0, 0)
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height)
  const jobs = lines.filter((l) => l.characters?.length).map((line) => {
    const lineBg = background(interior(pixels, line.polygon))
    const glyphs = line.characters!.flatMap((c) => {
      const g = quadGeometry(c.polygon, false)
      if (!g || g.len < 1 || g.ht < 1) return []
      const px = interior(pixels, c.polygon)
      const bg = background(px)
      return [{ c, g, bg, ink: ink(px, bg) ?? contrastInk(bg), blank: !c.text.trim() }]
    })
    const body = glyphs.filter((g) => !g.blank)
    const inner = body.length >= 3 ? body.slice(1, -1) : body
    const use = inner.length ? inner : glyphs
    const sample = use.find((g) => /[㐀-鿿]/.test(g.c.text))?.c.text[0] ?? use.find((g) => g.c.text.length === 1)?.c.text ?? '字'
    const size = fitFont(ctx, sample, Math.max(median(use.map((g) => g.g.len)), 1) * 0.92, Math.max(median(use.map((g) => g.g.ht)), 1) * 0.9)
    return { line, lineBg, glyphs, size }
  })
  for (const j of jobs) {
    fill(ctx, j.line.polygon, j.lineBg)
    for (const g of j.glyphs) {
      if (colorDist(g.bg, j.lineBg) >= 24) fill(ctx, g.c.polygon, g.bg)
      if (!g.blank) drawText(ctx, g.g, g.c.text, j.size, g.ink)
    }
  }
  return canvas
}
