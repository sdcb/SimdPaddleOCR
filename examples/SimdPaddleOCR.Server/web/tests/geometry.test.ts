import { describe, expect, it } from 'vitest'
import { bboxOf, centroid, fitView, pointInPolygon, quadGeometry, svgPoints, zoomAt } from '@/lib/geometry'

const square = [[10, 20], [50, 20], [50, 40], [10, 40]]

describe('geometry', () => {
  it('formats SVG points', () => expect(svgPoints(square)).toBe('10,20 50,20 50,40 10,40'))

  it('bounds a polygon', () => {
    expect(bboxOf(square)).toEqual([10, 20, 50, 40])
    expect(bboxOf([])).toEqual([0, 0, 0, 0])
  })

  it('finds the centroid', () => expect(centroid(square)).toEqual([30, 30]))

  it('measures a horizontal quad along its writing edge', () => {
    const g = quadGeometry(square)!
    expect(g).toMatchObject({ cx: 30, cy: 30, len: 40, ht: 20, angle: 0 })
  })

  it('takes a tall quad as vertical text unless told otherwise', () => {
    const tall = [[0, 0], [10, 0], [10, 50], [0, 50]]
    expect(quadGeometry(tall)!).toMatchObject({ len: 50, ht: 10, angle: Math.PI / 2 })
    expect(quadGeometry(tall, false)!).toMatchObject({ len: 10, ht: 50, angle: 0 })
    expect(quadGeometry(tall.slice(0, 3))).toBeNull()
  })

  it('tests points against a polygon', () => {
    expect(pointInPolygon(30, 30, square)).toBe(true)
    expect(pointInPolygon(5, 30, square)).toBe(false)
    expect(pointInPolygon(30, 45, square)).toBe(false)
  })

  it('fits and centres an image', () => {
    const v = fitView(1000, 500, 548, 548)
    expect(v.scale).toBeCloseTo(0.5)
    expect(v.x).toBeCloseTo(24)
    expect(v.y).toBeCloseTo((548 - 250) / 2)
  })

  it('zooms around the cursor and clamps', () => {
    const v = { scale: 1, x: 0, y: 0 }
    const z = zoomAt(v, 2, 100, 50)
    // image point under the cursor stays put
    expect(((100 - z.x) / z.scale)).toBeCloseTo(100)
    expect(((50 - z.y) / z.scale)).toBeCloseTo(50)
    expect(zoomAt(v, 1000, 0, 0).scale).toBe(32)
    expect(zoomAt(v, 0.0001, 0, 0).scale).toBe(0.02)
  })
})
