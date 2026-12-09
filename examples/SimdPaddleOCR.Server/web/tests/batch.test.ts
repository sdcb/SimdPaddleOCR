import { describe, expect, it } from 'vitest'
import { BatchQueue, type BatchItem } from '@/lib/batch'

/** A runner whose calls finish when the test says so. */
function controlled() {
  const pending = new Map<string, { resolve: (v: string) => void; reject: (e: unknown) => void }>()
  const run = (file: File, signal: AbortSignal) =>
    new Promise<string>((resolve, reject) => {
      pending.set(file.name, { resolve, reject })
      signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
    })
  return { run, pending }
}

const file = (name: string) => new File(['x'], name)
const tick = () => new Promise((r) => setTimeout(r, 0))
const states = (items: BatchItem<string>[]) => items.map((i) => i.status)

describe('BatchQueue', () => {
  it('runs in order with bounded concurrency', async () => {
    const { run, pending } = controlled()
    const settled: string[] = []
    const q = new BatchQueue(run, [], 1, (i) => settled.push(i.file.name))
    q.add([file('a'), file('b'), file('c')])
    expect(states(q.items)).toEqual(['running', 'queued', 'queued'])

    pending.get('a')!.resolve('A')
    await tick()
    expect(states(q.items)).toEqual(['done', 'running', 'queued'])
    expect(q.items[0]!.result).toBe('A')

    q.setConcurrency(4)
    expect(states(q.items)).toEqual(['done', 'running', 'running'])
    pending.get('b')!.reject(new Error('boom'))
    pending.get('c')!.resolve('C')
    await tick()
    expect(states(q.items)).toEqual(['done', 'failed', 'done'])
    expect((q.items[1]!.error as Error).message).toBe('boom')
    expect(settled).toEqual(['a', 'b', 'c'])
    expect(q.running).toBe(0)
  })

  it('cancels queued and running items, then retries them', async () => {
    const { run, pending } = controlled()
    const q = new BatchQueue(run)
    q.add([file('a'), file('b')])
    q.cancelAll()
    await tick()
    expect(states(q.items)).toEqual(['canceled', 'canceled'])
    expect(q.items[0]!.error).toBeUndefined()

    q.retryFailed()
    expect(states(q.items)).toEqual(['running', 'queued'])
    pending.get('a')!.resolve('A')
    await tick()
    pending.get('b')!.resolve('B')
    await tick()
    expect(states(q.items)).toEqual(['done', 'done'])

    q.retry(q.items[0]!.id) // done items can be re-run
    expect(q.items[0]!.status).toBe('running')
    expect(q.items[0]!.result).toBeUndefined()
  })

  it('removes a running item without reporting it', async () => {
    const { run } = controlled()
    const settled: string[] = []
    const q = new BatchQueue(run, [], 1, (i) => settled.push(i.file.name))
    q.add([file('a'), file('b')])
    q.remove(q.items[0]!.id)
    await tick()
    expect(q.items.map((i) => i.file.name)).toEqual(['b'])
    expect(q.items[0]!.status).toBe('running')
    expect(settled).toEqual([])
    q.clear()
    expect(q.items).toEqual([])
  })

  it('clamps concurrency', () => {
    const q = new BatchQueue(controlled().run)
    q.setConcurrency(0)
    expect(q.concurrency).toBe(1)
    q.setConcurrency(99)
    expect(q.concurrency).toBe(8)
  })
})
