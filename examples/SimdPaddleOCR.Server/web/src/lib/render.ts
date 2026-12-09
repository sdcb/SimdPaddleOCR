import { canvasOf } from './image'

export interface Shape {
  polygon: number[][]
  color: string
  fillAlpha?: number
  label?: string
}

/** The image with outlined shapes, for "download / copy as PNG". */
export function renderAnnotated(source: CanvasImageSource, width: number, height: number, shapes: Shape[]): HTMLCanvasElement {
  const c = canvasOf(width, height)
  const ctx = c.getContext('2d')!
  ctx.drawImage(source, 0, 0, width, height)
  const unit = Math.max(1, Math.min(width, height) / 900)
  for (const s of shapes) {
    if (s.polygon.length < 2) continue
    ctx.beginPath()
    ctx.moveTo(s.polygon[0]![0]!, s.polygon[0]![1]!)
    for (const p of s.polygon.slice(1)) ctx.lineTo(p[0]!, p[1]!)
    ctx.closePath()
    ctx.globalAlpha = s.fillAlpha ?? 0.1
    ctx.fillStyle = s.color
    ctx.fill()
    ctx.globalAlpha = 1
    ctx.strokeStyle = s.color
    ctx.lineWidth = 2 * unit
    ctx.lineJoin = 'round'
    ctx.stroke()
  }
  ctx.textBaseline = 'middle'
  for (const s of shapes) {
    if (!s.label || !s.polygon.length) continue
    const size = 12 * unit
    ctx.font = `600 ${size}px "Inter Variable", "PingFang SC", "Microsoft YaHei UI", sans-serif`
    const w = ctx.measureText(s.label).width + size
    const x = Math.min(...s.polygon.map((p) => p[0]!)), y = Math.min(...s.polygon.map((p) => p[1]!))
    const top = Math.max(0, y - size * 1.6)
    ctx.fillStyle = s.color
    ctx.beginPath()
    ctx.roundRect(x, top, w, size * 1.5, size * 0.35)
    ctx.fill()
    ctx.fillStyle = '#fff'
    ctx.fillText(s.label, x + size / 2, top + size * 0.78)
  }
  return c
}
