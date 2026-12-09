import { openDB, type DBSchema, type IDBPDatabase } from 'idb'
import type { AnyResponse, Mode } from '@/api/types'

/** What the history list shows; small, loaded for every entry. */
export interface HistoryMeta {
  id: string
  mode: Mode
  name: string
  createdAt: number
  openedAt: number
  width: number
  height: number
  /** First characters of the recognized text, for search and the card. */
  snippet: string
  /** e.g. "23 lines" counts, rendered by the page */
  count: number
  /** ~320 px JPEG */
  thumb: Blob
  /** Approximate stored size in bytes. */
  bytes: number
}

/** The full run: loaded only to replay it. */
export interface HistoryData {
  id: string
  options: Record<string, string | boolean>
  response: AnyResponse
  /** The upload, when it is 10 MB or smaller. */
  image?: Blob
  /** ≤ 1600 px JPEG, shown when the upload was not kept. */
  preview: Blob
}

interface Schema extends DBSchema {
  meta: { key: string; value: HistoryMeta; indexes: { openedAt: number } }
  data: { key: string; value: HistoryData }
}

export const MAX_STORED_IMAGE = 10 * 1024 * 1024
export const DEFAULT_LIMIT = 300

let db: Promise<IDBPDatabase<Schema>> | undefined

function open(): Promise<IDBPDatabase<Schema>> {
  db ??= openDB<Schema>('simdpaddleocr', 1, {
    upgrade(d) {
      d.createObjectStore('meta', { keyPath: 'id' }).createIndex('openedAt', 'openedAt')
      d.createObjectStore('data', { keyPath: 'id' })
    },
  })
  return db
}

/** For tests: forget the open connection. */
export function resetHistoryConnection(): void {
  db = undefined
}

export async function addEntry(meta: HistoryMeta, data: HistoryData, limit = DEFAULT_LIMIT): Promise<void> {
  const d = await open()
  const tx = d.transaction(['meta', 'data'], 'readwrite')
  await Promise.all([tx.objectStore('meta').put(meta), tx.objectStore('data').put(data), tx.done])
  await prune(limit)
}

/** Drops the least recently opened entries beyond `limit`. */
export async function prune(limit: number): Promise<number> {
  const d = await open()
  const tx = d.transaction(['meta', 'data'], 'readwrite')
  const total = await tx.objectStore('meta').count()
  let excess = total - limit
  let removed = 0
  if (excess > 0) {
    let cursor = await tx.objectStore('meta').index('openedAt').openCursor()
    while (cursor && excess > 0) {
      await tx.objectStore('data').delete(cursor.primaryKey)
      await cursor.delete()
      excess--
      removed++
      cursor = await cursor.continue()
    }
  }
  await tx.done
  return removed
}

/** Newest first. */
export async function listEntries(): Promise<HistoryMeta[]> {
  const all = await (await open()).getAll('meta')
  return all.sort((a, b) => b.createdAt - a.createdAt)
}

/** Loads a run and marks it opened, so pruning keeps it longer. */
export async function openEntry(id: string): Promise<{ meta: HistoryMeta; data: HistoryData } | undefined> {
  const d = await open()
  const tx = d.transaction(['meta', 'data'], 'readwrite')
  const [meta, data] = await Promise.all([tx.objectStore('meta').get(id), tx.objectStore('data').get(id)])
  if (!meta || !data) {
    await tx.done
    return undefined
  }
  meta.openedAt = Date.now()
  await tx.objectStore('meta').put(meta)
  await tx.done
  return { meta, data }
}

export async function deleteEntry(id: string): Promise<void> {
  const d = await open()
  const tx = d.transaction(['meta', 'data'], 'readwrite')
  await Promise.all([tx.objectStore('meta').delete(id), tx.objectStore('data').delete(id), tx.done])
}

export async function clearHistory(): Promise<void> {
  const d = await open()
  const tx = d.transaction(['meta', 'data'], 'readwrite')
  await Promise.all([tx.objectStore('meta').clear(), tx.objectStore('data').clear(), tx.done])
}

export function newId(): string {
  return crypto.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`
}
