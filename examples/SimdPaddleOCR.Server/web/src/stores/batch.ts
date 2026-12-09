import { strToU8, zipSync } from 'fflate'
import { defineStore } from 'pinia'
import { computed, markRaw, reactive, ref } from 'vue'
import { postImage } from '@/api/client'
import type { AnyResponse, Mode, ModeResponse } from '@/api/types'
import { BatchQueue, type BatchItem } from '@/lib/batch'
import { json } from '@/lib/download'
import { baseName } from '@/lib/format'
import { tableGrid, toCsv } from '@/lib/table'
import { useServer } from './server'
import { endpointOf, fieldsOf, summarize, type ModeOptions } from './workbench'

export type BatchMode = Exclude<Mode, 'unwarp'>

export interface BatchResult {
  mode: BatchMode
  response: AnyResponse
  fields: Record<string, string | boolean | number | undefined>
}

export const useBatch = defineStore('batch', () => {
  const server = useServer()
  const mode = ref<BatchMode>('ocr')
  const d = server.defaults
  const options = reactive<Pick<ModeOptions, BatchMode>>({
    ocr: { model: d.model, language: d.language, orientation: d.orientation, unwarp: false, characters: false, characterPreset: '', allowedCharacters: '', blockedCharacters: '' },
    document: { model: d.model, language: d.language, orientation: d.orientation, unwarp: false, tables: true, seals: true },
    table: { model: d.model },
    seal: { model: d.model },
  })
  const items = reactive<BatchItem<BatchResult>[]>([])
  const urls = new Map<File, string>()

  const queue = new BatchQueue<BatchResult>(async (file, signal) => {
    const m = mode.value
    const fields = fieldsOf(m, options[m])
    // the page image is never shown here
    delete fields.returnImage
    const sent = await postImage<AnyResponse>(endpointOf(m), file, file.name, fields, signal)
    return { mode: m, response: markRaw(sent.data) as AnyResponse, fields }
  }, items, 1)

  const concurrency = ref(1)
  function setConcurrency(n: number) {
    concurrency.value = n
    queue.setConcurrency(n)
  }

  function add(files: File[]) {
    queue.add(files)
  }

  function thumb(file: File): string {
    let url = urls.get(file)
    if (!url) urls.set(file, (url = URL.createObjectURL(file)))
    return url
  }

  function remove(id: number) {
    const item = items.find((i) => i.id === id)
    if (item) {
      const url = urls.get(item.file)
      if (url) URL.revokeObjectURL(url)
      urls.delete(item.file)
    }
    queue.remove(id)
  }

  function clear() {
    for (const url of urls.values()) URL.revokeObjectURL(url)
    urls.clear()
    queue.clear()
  }

  const stats = computed(() => {
    const by = { queued: 0, running: 0, done: 0, failed: 0, canceled: 0 }
    let ms = 0
    for (const i of items) {
      by[i.status]++
      if (i.status === 'done') ms += i.ms ?? 0
    }
    return { ...by, total: items.length, finished: by.done + by.failed + by.canceled, avgMs: by.done ? ms / by.done : 0 }
  })

  /** One folder per image's outputs plus summary.csv. */
  function zip(): Blob {
    const files: Record<string, Uint8Array> = {}
    const used = new Set<string>()
    const rows = [['file', 'status', 'ms', 'items', 'text', 'error']]
    for (const item of items) {
      let name = baseName(item.file.name) || 'image'
      for (let n = 2; used.has(name); n++) name = `${baseName(item.file.name)} (${n})`
      used.add(name)
      const r = item.result
      const err = item.error instanceof Error ? item.error.message : item.error ? String(item.error) : ''
      if (item.status === 'done' && r) {
        files[`${name}.json`] = strToU8(json(r.response))
        const { snippet, count } = summarize(r.mode, r.response)
        rows.push([item.file.name, 'done', String(Math.round(item.ms ?? 0)), String(count), snippet.replace(/\s+/g, ' ').slice(0, 200), ''])
        if (r.mode === 'document') files[`${name}.md`] = strToU8((r.response as ModeResponse['document']).markdown)
        if (r.mode === 'table') files[`${name}.csv`] = strToU8(toCsv(tableGrid((r.response as ModeResponse['table']).html)))
        files[`${name}.txt`] = strToU8(snippet + '\n')
      } else {
        rows.push([item.file.name, item.status, item.ms ? String(Math.round(item.ms)) : '', '', '', err])
      }
    }
    files['summary.csv'] = strToU8(toCsv(rows))
    return new Blob([zipSync(files, { level: 6 })], { type: 'application/zip' })
  }

  return { mode, options, items, queue, concurrency, setConcurrency, add, remove, clear, thumb, stats, zip }
})
