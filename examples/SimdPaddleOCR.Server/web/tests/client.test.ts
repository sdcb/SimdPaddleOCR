import { describe, expect, it } from 'vitest'
import { parseServerTiming, toApiError } from '@/api/client'

const problem = (status: number, body: object, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/problem+json', ...headers } })

describe('api client', () => {
  it('maps a problem document', async () => {
    const e = await toApiError(problem(400, {
      status: 400, code: 'invalid_argument', detail: 'One or more fields are invalid.',
      errors: { model: ['Unknown model.'] }, traceId: 'abc',
    }))
    expect(e).toMatchObject({ status: 400, code: 'invalid_argument', detail: 'One or more fields are invalid.', traceId: 'abc' })
    expect(e.errors).toEqual({ model: ['Unknown model.'] })
  })

  it('reads Retry-After and falls back to the request id', async () => {
    const e = await toApiError(problem(503, { code: 'server_busy', detail: 'busy' }, { 'retry-after': '3', 'x-request-id': 'r1' }))
    expect(e).toMatchObject({ code: 'server_busy', retryAfter: 3, traceId: 'r1' })
  })

  it('treats unknown codes and non-JSON bodies as unknown', async () => {
    expect((await toApiError(problem(418, { code: 'teapot' }))).code).toBe('unknown')
    const e = await toApiError(new Response('<html>bad gateway</html>', { status: 502, statusText: 'Bad Gateway', headers: { 'content-type': 'text/html' } }))
    expect(e).toMatchObject({ status: 502, code: 'unknown', detail: 'Bad Gateway', errors: {} })
    expect(e.retryAfter).toBeUndefined()
  })

  it('parses Server-Timing', () => {
    expect(parseServerTiming('decode;dur=1.5, inference;desc="OCR";dur=42, total;dur=44.25, cache')).toEqual({
      decode: 1.5, inference: 42, total: 44.25,
    })
    expect(parseServerTiming(null)).toEqual({})
  })
})
