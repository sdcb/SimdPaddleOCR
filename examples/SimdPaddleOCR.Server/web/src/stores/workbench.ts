import { defineStore } from 'pinia'
import { markRaw, reactive, ref, shallowRef } from 'vue'
import { isAbort, postImage, type Fields } from '@/api/client'
import type { AnyResponse, Mode, ModeResponse } from '@/api/types'
import { baseName } from '@/lib/format'
import { addEntry, MAX_STORED_IMAGE, newId, openEntry, type HistoryMeta } from '@/lib/history'
import { base64ToBlob, loadImage, thumbnail, type LoadedImage } from '@/lib/image'
import { sampleUrl, SAMPLES } from '@/lib/samples'
import { useServer } from './server'
import { useSettings } from './settings'

export interface Input {
  id: string
  name: string
  file: Blob
  /** object URL for thumbnails */
  url: string
  /** null when the browser cannot decode the format (e.g. TIFF); the server still can */
  image: LoadedImage | null
  sample?: string
}

export interface OcrOptions {
  model: string
  language: string
  orientation: boolean
  unwarp: boolean
  characters: boolean
  characterPreset: '' | 'digits' | 'ascii'
  allowedCharacters: string
  blockedCharacters: string
}
export interface DocumentOptions {
  model: string
  language: string
  orientation: boolean
  unwarp: boolean
  tables: boolean
  seals: boolean
}
export interface ModelOptions {
  model: string
}
export interface ModeOptions {
  ocr: OcrOptions
  document: DocumentOptions
  table: ModelOptions
  seal: ModelOptions
  unwarp: Record<string, never>
}

export interface Run<M extends Mode = Mode> {
  inputId: string
  key: string
  status: 'running' | 'done' | 'error'
  result?: ModeResponse[M]
  error?: unknown
  /** the fields as sent */
  fields: Fields
  roundTripMs?: number
  serverTiming?: Record<string, number>
  requestId?: string
  /** the unwarped page (page.image or the unwarp result), decoded */
  pageImage?: LoadedImage
  startedAt: number
  fromHistory?: boolean
}

const MAX_INPUTS = 24

const ENDPOINT: Record<Mode, string> = {
  ocr: '/api/v1/ocr', document: '/api/v1/document', table: '/api/v1/table', seal: '/api/v1/seal', unwarp: '/api/v1/unwarp',
}

export function endpointOf(mode: Mode): string {
  return ENDPOINT[mode]
}

/** Request fields for a mode's options; the viewer needs the unwarped page, so returnImage follows unwarp. */
export function fieldsOf<M extends Mode>(mode: M, o: ModeOptions[M]): Fields {
  switch (mode) {
    case 'ocr': {
      const x = o as OcrOptions
      return {
        model: x.model, language: x.language, orientation: x.orientation, unwarp: x.unwarp, characters: x.characters,
        characterPreset: x.characterPreset || undefined,
        allowedCharacters: x.characterPreset ? undefined : x.allowedCharacters || undefined,
        blockedCharacters: x.characterPreset ? undefined : x.blockedCharacters || undefined,
        returnImage: x.unwarp || undefined,
      }
    }
    case 'document': {
      const x = o as DocumentOptions
      return { model: x.model, language: x.language, orientation: x.orientation, unwarp: x.unwarp, tables: x.tables, seals: x.seals, returnImage: x.unwarp || undefined }
    }
    case 'table':
    case 'seal':
      return { model: (o as ModelOptions).model }
    case 'unwarp':
      return { format: 'json' }
  }
  return {}
}

/** Fields that differ from the server defaults: what an API caller would need to send. */
export function apiFields(mode: Mode, fields: Fields, defaults: { model: string; language: string; orientation: boolean }): [string, string][] {
  const implicit: Record<string, string> = {
    model: defaults.model, language: defaults.language, orientation: String(defaults.orientation), unwarp: 'false',
    characters: 'false', tables: 'true', seals: 'true',
  }
  return Object.entries(fields)
    .filter(([k, v]) => v !== undefined && v !== '' && k !== 'returnImage' && !(mode === 'unwarp' && k === 'format') && implicit[k] !== String(v))
    .map(([k, v]) => [k, String(v)])
}

export function summarize(mode: Mode, r: AnyResponse): { snippet: string; count: number } {
  switch (mode) {
    case 'ocr': { const x = r as ModeResponse['ocr']; return { snippet: x.text, count: x.lines.length } }
    case 'document': { const x = r as ModeResponse['document']; return { snippet: x.text, count: x.regions.length } }
    case 'table': { const x = r as ModeResponse['table']; return { snippet: x.text, count: x.cells.length } }
    case 'seal': { const x = r as ModeResponse['seal']; return { snippet: x.text, count: x.lines.length } }
    case 'unwarp': return { snippet: '', count: 0 }
  }
  return { snippet: '', count: 0 }
}

function pageImageOf(mode: Mode, r: AnyResponse): { data: string; contentType: string } | null | undefined {
  if (mode === 'unwarp') return (r as ModeResponse['unwarp']).image
  return (r as ModeResponse['ocr']).page?.image
}

export const useWorkbench = defineStore('workbench', () => {
  const server = useServer()
  const settings = useSettings()

  const inputs = ref<Input[]>([])
  const selected = reactive<Record<Mode, string | null>>({ ocr: null, document: null, table: null, seal: null, unwarp: null })
  const d = server.defaults
  const options = reactive<ModeOptions>({
    ocr: { model: d.model, language: d.language, orientation: d.orientation, unwarp: false, characters: false, characterPreset: '', allowedCharacters: '', blockedCharacters: '' },
    document: { model: d.model, language: d.language, orientation: d.orientation, unwarp: false, tables: true, seals: true },
    table: { model: d.model },
    seal: { model: d.model },
    unwarp: {},
  })
  let defaultsApplied = false
  /** Server defaults arrive after the first render; adopt them until the user changes something. */
  function applyDefaults() {
    if (defaultsApplied || !server.models) return
    defaultsApplied = true
    const { model, language, orientation } = server.models.defaults
    for (const m of ['ocr', 'document'] as const) Object.assign(options[m], { model, language, orientation })
    options.table.model = model
    options.seal.model = model
  }

  /** Runs per mode and input; the latest per pair. */
  const runs = reactive<Record<Mode, Record<string, Run>>>({ ocr: {}, document: {}, table: {}, seal: {}, unwarp: {} })
  const controllers = new Map<Mode, AbortController>()
  const lastInputId = shallowRef<string | null>(null)

  function input(id: string | null): Input | undefined {
    return id ? inputs.value.find((i) => i.id === id) : undefined
  }

  async function addInput(file: Blob, name: string, sample?: string): Promise<Input> {
    let image: LoadedImage | null = null
    try {
      image = markRaw(await loadImage(file))
    } catch { /* not decodable here */ }
    const item: Input = markRaw({ id: newId(), name, file, url: URL.createObjectURL(file), image, sample })
    inputs.value = [item, ...inputs.value]
    // forget the oldest inputs nothing points at
    while (inputs.value.length > MAX_INPUTS) {
      const victim = [...inputs.value].reverse().find((i) => !Object.values(selected).includes(i.id))
      if (!victim) break
      URL.revokeObjectURL(victim.url)
      inputs.value = inputs.value.filter((i) => i !== victim)
      for (const m of Object.keys(runs) as Mode[]) delete runs[m][victim.id]
    }
    lastInputId.value = item.id
    return item
  }

  async function addFiles(files: File[]): Promise<Input[]> {
    const added: Input[] = []
    for (const f of files) added.push(await addInput(f, f.name))
    return added
  }

  async function addSample(file: string): Promise<Input> {
    const existing = inputs.value.find((i) => i.sample === file)
    if (existing) return existing
    const response = await fetch(sampleUrl(file))
    if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`)
    return addInput(await response.blob(), file, file)
  }

  /** Opens an input in a mode: shows the run for the current options, running it when there is none. */
  function open(mode: Mode, id: string) {
    selected[mode] = id
    const run = runs[mode][id]
    if (!run || run.key !== key(mode) || run.status === 'error') void execute(mode)
  }

  /** Applies a sample's options (e.g. its language) before opening it. */
  async function openSample(mode: Mode, file: string) {
    applyDefaults()
    const sample = SAMPLES.find((s) => s.file === file)
    if (sample?.options && mode !== 'unwarp') Object.assign(options[mode], sample.options)
    const item = await addSample(file)
    open(mode, item.id)
  }

  function setOption<M extends Mode, K extends keyof ModeOptions[M]>(mode: M, k: K, value: ModeOptions[M][K]) {
    defaultsApplied = true
    ;(options[mode] as ModeOptions[M])[k] = value
    if (selected[mode]) void execute(mode)
  }

  function key(mode: Mode): string {
    return JSON.stringify(fieldsOf(mode, options[mode]))
  }

  function cancel(mode: Mode) {
    controllers.get(mode)?.abort()
  }

  async function execute(mode: Mode): Promise<void> {
    applyDefaults()
    const item = input(selected[mode])
    if (!item) return
    controllers.get(mode)?.abort()
    const controller = new AbortController()
    controllers.set(mode, controller)
    const fields = fieldsOf(mode, options[mode])
    const run: Run = reactive({ inputId: item.id, key: key(mode), status: 'running', fields, startedAt: Date.now() }) as Run
    // keep showing the previous result under the progress state
    const previous = runs[mode][item.id]
    if (previous?.status === 'done') Object.assign(run, { result: previous.result, pageImage: previous.pageImage })
    runs[mode][item.id] = run
    try {
      const sent = await postImage<AnyResponse>(endpointOf(mode), item.file, item.name, fields, controller.signal)
      const page = pageImageOf(mode, sent.data)
      const pageImage = page ? markRaw(await loadImage(base64ToBlob(page.data, page.contentType))) : undefined
      Object.assign(run, {
        status: 'done', result: markRaw(sent.data), pageImage, roundTripMs: sent.roundTripMs, serverTiming: sent.serverTiming,
        requestId: sent.requestId, error: undefined,
      })
      if (settings.historyEnabled) void remember(mode, item, run).catch(() => { /* quota or private mode: history is best effort */ })
    } catch (e) {
      if (isAbort(e)) {
        if (runs[mode][item.id] === run) delete runs[mode][item.id]
        return
      }
      Object.assign(run, { status: 'error', error: markRaw(e as object) })
    } finally {
      if (controllers.get(mode) === controller) controllers.delete(mode)
      void server.refreshSystem()
    }
  }

  async function remember(mode: Mode, item: Input, run: Run) {
    const source = item.image?.bitmap
    if (!source || !run.result) return
    const [thumb, preview] = await Promise.all([thumbnail(source, 320, 0.78), thumbnail(source, 1600, 0.85)])
    const { snippet, count } = summarize(mode, run.result)
    const now = Date.now()
    const image = item.file.size <= MAX_STORED_IMAGE ? item.file : undefined
    const meta: HistoryMeta = {
      id: newId(), mode, name: item.name, createdAt: now, openedAt: now, width: item.image!.width, height: item.image!.height,
      snippet: snippet.slice(0, 400), count, thumb,
      bytes: thumb.size + preview.size + (image?.size ?? 0) + JSON.stringify(run.result).length,
    }
    await addEntry(meta, { id: meta.id, options: { ...options[mode] }, response: run.result, image, preview }, settings.historyLimit)
  }

  /** Replays a history entry without running it again. */
  async function openHistory(id: string): Promise<Mode | null> {
    const entry = await openEntry(id)
    if (!entry) return null
    const { meta, data } = entry
    const item = await addInput(data.image ?? data.preview, data.image ? meta.name : `${baseName(meta.name)}.jpg`)
    defaultsApplied = true
    if (meta.mode !== 'unwarp') Object.assign(options[meta.mode], data.options)
    const page = pageImageOf(meta.mode, data.response)
    const pageImage = page ? markRaw(await loadImage(base64ToBlob(page.data, page.contentType))) : undefined
    selected[meta.mode] = item.id
    runs[meta.mode][item.id] = reactive({
      inputId: item.id, key: key(meta.mode), status: 'done', result: markRaw(data.response), pageImage,
      fields: fieldsOf(meta.mode, options[meta.mode]), startedAt: meta.createdAt, fromHistory: true,
    }) as Run
    return meta.mode
  }

  /** Shows a result computed elsewhere (a batch item) without running it again. */
  async function adopt(mode: Mode, file: File, response: AnyResponse, fields: Fields) {
    const item = await addInput(file, file.name)
    selected[mode] = item.id
    runs[mode][item.id] = reactive({
      inputId: item.id, key: JSON.stringify(fields), status: 'done', result: markRaw(response), fields, startedAt: Date.now(),
    }) as Run
  }

  function current(mode: Mode): { input: Input | undefined; run: Run | undefined } {
    const id = selected[mode]
    return { input: input(id), run: id ? runs[mode][id] : undefined }
  }

  function removeInput(id: string) {
    const item = input(id)
    if (!item) return
    for (const m of Object.keys(selected) as Mode[]) {
      if (selected[m] === id) {
        cancel(m)
        selected[m] = null
      }
      delete runs[m][id]
    }
    URL.revokeObjectURL(item.url)
    inputs.value = inputs.value.filter((i) => i.id !== id)
  }

  return {
    inputs, selected, options, runs, lastInputId, addFiles, addInput, addSample, open, openSample, setOption, execute,
    cancel, openHistory, adopt, current, removeInput, applyDefaults, input,
  }
})
