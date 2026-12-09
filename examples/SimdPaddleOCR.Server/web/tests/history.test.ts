import 'fake-indexeddb/auto'
import { IDBFactory } from 'fake-indexeddb'
import { beforeEach, describe, expect, it } from 'vitest'
import { addEntry, clearHistory, deleteEntry, listEntries, openEntry, prune, resetHistoryConnection, type HistoryData, type HistoryMeta } from '@/lib/history'

function entry(id: string, at: number): [HistoryMeta, HistoryData] {
  const blob = new Blob(['x'])
  return [
    { id, mode: 'ocr', name: `${id}.jpg`, createdAt: at, openedAt: at, width: 1, height: 1, snippet: id, count: 1, thumb: blob, bytes: 1 },
    { id, options: {}, response: {} as HistoryData['response'], preview: blob },
  ]
}

beforeEach(() => {
  globalThis.indexedDB = new IDBFactory()
  resetHistoryConnection()
})

describe('history', () => {
  it('lists newest first and replays an entry', async () => {
    await addEntry(...entry('a', 1))
    await addEntry(...entry('b', 2))
    expect((await listEntries()).map((e) => e.id)).toEqual(['b', 'a'])
    const opened = await openEntry('a')
    expect(opened?.data.id).toBe('a')
    expect(opened!.meta.openedAt).toBeGreaterThan(1)
    expect(await openEntry('missing')).toBeUndefined()
  })

  it('prunes the least recently opened beyond the limit', async () => {
    for (let i = 1; i <= 4; i++) await addEntry(...entry(`e${i}`, i), 10)
    await openEntry('e1') // e1 is now the most recently opened
    expect(await prune(2)).toBe(2)
    const left = (await listEntries()).map((e) => e.id).sort()
    expect(left).toEqual(['e1', 'e4'])
    expect(await openEntry('e2')).toBeUndefined()
    expect(await prune(2)).toBe(0)
  })

  it('applies the limit when adding', async () => {
    for (let i = 1; i <= 5; i++) await addEntry(...entry(`e${i}`, i), 3)
    expect((await listEntries()).map((e) => e.id)).toEqual(['e5', 'e4', 'e3'])
  })

  it('deletes one or all', async () => {
    await addEntry(...entry('a', 1))
    await addEntry(...entry('b', 2))
    await deleteEntry('a')
    expect((await listEntries()).map((e) => e.id)).toEqual(['b'])
    await clearHistory()
    expect(await listEntries()).toEqual([])
  })
})
