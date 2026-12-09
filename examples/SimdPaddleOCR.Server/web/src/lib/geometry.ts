export type Pt = readonly [number, number]
export type Polygon = readonly Pt[]
export type Bbox = readonly [number, number, number, number]

/** "x,y x,y …" for an SVG polygon. */
export function svgPoints(polygon: readonly (readonly number[])[]): string {
  return polygon.map((p) => `${p[0]},${p[1]}`).join(' ')
}

export function bboxOf(polygon: readonly (readonly number[])[]): Bbox {
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity
  for (const p of polygon) {
    const x = p[0]!, y = p[1]!
    if (x < x1) x1 = x
    if (y < y1) y1 = y
    if (x > x2) x2 = x
    if (y > y2) y2 = y
  }
  return polygon.length ? [x1, y1, x2, y2] : [0, 0, 0, 0]
}

export function centroid(polygon: readonly (readonly number[])[]): Pt {
  let x = 0, y = 0
  for (const p of polygon) {
    x += p[0]!
    y += p[1]!
  }
  const n = Math.max(polygon.length, 1)
  return [x / n, y / n]
}

export function dist(a: readonly number[], b: readonly number[]): number {
  return Math.hypot(b[0]! - a[0]!, b[1]! - a[1]!)
}

export interface QuadGeometry {
  cx: number
  cy: number
  /** length along the writing direction */
  len: number
  /** height across it */
  ht: number
  /** radians, writing direction */
  angle: number
}

/**
 * Text-line quads start at the top-left of the text in reading direction, so point 0 to 1 is the writing edge.
 * With `swapTall`, a quad taller than wide is taken as vertical text written along point 0 to 3.
 */
export function quadGeometry(pts: readonly (readonly number[])[], swapTall = true): QuadGeometry | null {
  if (pts.length !== 4) return null
  const [p0, p1, p2, p3] = pts as [number[], number[], number[], number[]]
  let along = p1, len = dist(p0, p1), ht = dist(p0, p3)
  if (swapTall && ht > len) {
    along = p3
    ;[len, ht] = [ht, len]
  }
  return {
    cx: (p0[0]! + p1[0]! + p2[0]! + p3[0]!) / 4,
    cy: (p0[1]! + p1[1]! + p2[1]! + p3[1]!) / 4,
    len,
    ht,
    angle: Math.atan2(along[1]! - p0[1]!, along[0]! - p0[0]!),
  }
}

export function pointInPolygon(x: number, y: number, polygon: readonly (readonly number[])[]): boolean {
  let inside = false
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i]![0]!, yi = polygon[i]![1]!, xj = polygon[j]![0]!, yj = polygon[j]![1]!
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

/** 2D affine transform of the viewer: screen = image * scale + offset. */
export interface View {
  scale: number
  x: number
  y: number
}

export function fitView(imageW: number, imageH: number, boxW: number, boxH: number, padding = 24): View {
  const w = Math.max(boxW - padding * 2, 1), h = Math.max(boxH - padding * 2, 1)
  const scale = Math.min(w / Math.max(imageW, 1), h / Math.max(imageH, 1))
  return { scale, x: (boxW - imageW * scale) / 2, y: (boxH - imageH * scale) / 2 }
}

/** Zooms by `factor` keeping screen point (sx, sy) on the same image point. */
export function zoomAt(view: View, factor: number, sx: number, sy: number, min = 0.02, max = 32): View {
  const scale = Math.min(max, Math.max(min, view.scale * factor))
  const f = scale / view.scale
  return { scale, x: sx - (sx - view.x) * f, y: sy - (sy - view.y) * f }
}
