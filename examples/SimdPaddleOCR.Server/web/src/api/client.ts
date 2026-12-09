import type { ApiProblem } from './types'

/** Stable error codes of the API, plus the ones the client produces itself. */
export type ErrorCode =
  | 'invalid_argument'
  | 'unauthorized'
  | 'not_found'
  | 'method_not_allowed'
  | 'payload_too_large'
  | 'unsupported_media_type'
  | 'image_decode_failed'
  | 'image_too_large'
  | 'server_busy'
  | 'internal_error'
  | 'network'
  | 'unknown'

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: ErrorCode,
    readonly detail: string,
    readonly errors: Record<string, string[]> = {},
    readonly traceId?: string,
    readonly retryAfter?: number,
  ) {
    super(detail)
    this.name = 'ApiError'
  }
}

export function isAbort(e: unknown): boolean {
  return e instanceof DOMException && e.name === 'AbortError'
}

/** Values of an inference request; undefined and empty strings are left out. */
export type Fields = Record<string, string | boolean | number | undefined>

export interface Sent<T> {
  data: T
  /** Server-Timing durations in ms, by name. */
  serverTiming: Record<string, number>
  requestId?: string
  /** Wall time measured in the browser, upload and download included. */
  roundTripMs: number
}

interface AuthHooks {
  key: () => string | undefined
  /** Asks the user for a key after a 401; resolves true to retry. */
  onUnauthorized: (error: ApiError) => Promise<boolean>
}

let auth: AuthHooks = { key: () => undefined, onUnauthorized: async () => false }

export function configureAuth(hooks: AuthHooks): void {
  auth = hooks
}

const KNOWN: ReadonlySet<string> = new Set<ErrorCode>([
  'invalid_argument', 'unauthorized', 'not_found', 'method_not_allowed', 'payload_too_large',
  'unsupported_media_type', 'image_decode_failed', 'image_too_large', 'server_busy', 'internal_error',
])

export async function toApiError(response: Response): Promise<ApiError> {
  let problem: Partial<ApiProblem> = {}
  try {
    if ((response.headers.get('content-type') ?? '').includes('json')) problem = await response.json()
  } catch { /* not a problem document */ }
  const code = typeof problem.code === 'string' && KNOWN.has(problem.code) ? (problem.code as ErrorCode) : 'unknown'
  const retry = Number(response.headers.get('retry-after'))
  return new ApiError(
    response.status,
    code,
    (typeof problem.detail === 'string' && problem.detail) || response.statusText || `HTTP ${response.status}`,
    (problem.errors as Record<string, string[]> | undefined) ?? {},
    (typeof problem.traceId === 'string' && problem.traceId) || response.headers.get('x-request-id') || undefined,
    Number.isFinite(retry) && retry > 0 ? retry : undefined,
  )
}

export function parseServerTiming(header: string | null): Record<string, number> {
  const out: Record<string, number> = {}
  for (const part of (header ?? '').split(',')) {
    const [name, ...params] = part.trim().split(';')
    const dur = params.map((p) => p.trim()).find((p) => p.startsWith('dur='))
    if (name && dur) out[name] = Number(dur.slice(4))
  }
  return out
}

function headers(): Headers {
  const h = new Headers()
  const key = auth.key()
  if (key) h.set('X-API-Key', key)
  return h
}

/** On a 401 the user is asked for a key and the request is sent again, until it is accepted or they cancel. */
async function send(path: string, init: () => RequestInit, prompt = true): Promise<Response> {
  let response: Response
  try {
    response = await fetch(path, init())
  } catch (e) {
    if (isAbort(e)) throw e
    throw new ApiError(0, 'network', e instanceof Error ? e.message : String(e))
  }
  if (response.ok) return response
  const error = await toApiError(response)
  if (error.status === 401 && prompt && (await auth.onUnauthorized(error))) return send(path, init, prompt)
  throw error
}

/** `prompt: false` for background polling: a 401 is thrown instead of asking for a key. */
export async function getJson<T>(path: string, { signal, prompt = true }: { signal?: AbortSignal; prompt?: boolean } = {}): Promise<T> {
  const response = await send(path, () => ({ headers: headers(), signal }), prompt)
  return (await response.json()) as T
}

export async function postJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await send(path, () => ({ method: 'POST', headers: headers(), signal }))
  return (await response.json()) as T
}

export function formOf(file: Blob, name: string, fields: Fields): FormData {
  const form = new FormData()
  form.append('file', file, name)
  for (const [key, value] of Object.entries(fields)) {
    if (value === undefined || value === '') continue
    form.append(key, String(value))
  }
  return form
}

/** POSTs an image as multipart/form-data with the option fields. */
export async function postImage<T>(path: string, file: Blob, name: string, fields: Fields, signal?: AbortSignal): Promise<Sent<T>> {
  const started = performance.now()
  const response = await send(path, () => ({ method: 'POST', headers: headers(), body: formOf(file, name, fields), signal }))
  const data = (await response.json()) as T
  return {
    data,
    serverTiming: parseServerTiming(response.headers.get('server-timing')),
    requestId: response.headers.get('x-request-id') ?? undefined,
    roundTripMs: performance.now() - started,
  }
}
