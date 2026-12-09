export type ItemStatus = 'queued' | 'running' | 'done' | 'failed' | 'canceled'

export interface BatchItem<R> {
  id: number
  file: File
  status: ItemStatus
  result?: R
  error?: unknown
  /** wall time of the last attempt */
  ms?: number
  controller?: AbortController
}

export type Runner<R> = (file: File, signal: AbortSignal) => Promise<R>

const isAbort = (e: unknown) => e instanceof DOMException && e.name === 'AbortError'

/**
 * Runs queued files in order with at most `concurrency` in flight. Items are only ever read and written through
 * `items`, so a Vue reactive array passed in stays reactive.
 */
export class BatchQueue<R> {
  private nextId = 1
  private active = 0
  concurrency: number

  constructor(
    private readonly run: Runner<R>,
    readonly items: BatchItem<R>[] = [],
    concurrency = 1,
    private readonly onSettled?: (item: BatchItem<R>) => void,
  ) {
    this.concurrency = concurrency
  }

  add(files: File[]): void {
    for (const file of files) this.items.push({ id: this.nextId++, file, status: 'queued' })
    this.pump()
  }

  get running(): number {
    return this.active
  }

  setConcurrency(n: number): void {
    this.concurrency = Math.max(1, Math.min(8, Math.round(n)))
    this.pump()
  }

  cancel(id: number): void {
    const item = this.find(id)
    if (!item) return
    if (item.status === 'queued') item.status = 'canceled'
    else if (item.status === 'running') item.controller?.abort()
  }

  cancelAll(): void {
    for (const item of this.items) this.cancel(item.id)
  }

  retry(id: number): void {
    const item = this.find(id)
    if (!item || item.status === 'running' || item.status === 'queued') return
    item.status = 'queued'
    item.error = undefined
    item.result = undefined
    this.pump()
  }

  retryFailed(): void {
    for (const item of this.items) if (item.status === 'failed' || item.status === 'canceled') this.retry(item.id)
  }

  remove(id: number): void {
    this.cancel(id)
    const i = this.items.findIndex((x) => x.id === id)
    if (i >= 0) this.items.splice(i, 1)
  }

  clear(): void {
    this.cancelAll()
    this.items.splice(0, this.items.length)
  }

  private find(id: number): BatchItem<R> | undefined {
    return this.items.find((x) => x.id === id)
  }

  private pump(): void {
    while (this.active < this.concurrency) {
      const item = this.items.find((x) => x.status === 'queued')
      if (!item) return
      void this.start(item)
    }
  }

  private async start(item: BatchItem<R>): Promise<void> {
    this.active++
    const controller = new AbortController()
    item.status = 'running'
    item.controller = controller
    const started = performance.now()
    try {
      const result = await this.run(item.file, controller.signal)
      item.result = result
      item.status = 'done'
    } catch (e) {
      item.error = isAbort(e) ? undefined : e
      item.status = isAbort(e) ? 'canceled' : 'failed'
    } finally {
      item.ms = performance.now() - started
      item.controller = undefined
      this.active--
      // removed while running: nothing to report
      if (this.items.includes(item)) this.onSettled?.(item)
      this.pump()
    }
  }
}
