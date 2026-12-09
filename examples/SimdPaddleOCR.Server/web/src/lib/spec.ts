import spec from '../../openapi.json'

export interface SpecParam {
  name: string
  description: string
  values?: string[]
  type: string
  default?: string
}

export interface SpecEndpoint {
  id: string
  method: 'GET' | 'POST'
  path: string
  summary: string
  description: string
  tag: string
  /** inference endpoints take an image */
  upload: boolean
  params: SpecParam[]
  responses: string[]
}

interface RawSchema { type?: string | string[]; enum?: string[]; default?: unknown }
interface RawParam { name: string; in: string; description?: string; schema?: RawSchema }
interface RawOperation {
  operationId?: string
  summary?: string
  description?: string
  tags?: string[]
  parameters?: RawParam[]
  requestBody?: unknown
  responses?: Record<string, unknown>
}

/** Every operation of the committed OpenAPI document, in document order. */
export const ENDPOINTS: SpecEndpoint[] = Object.entries(spec.paths as Record<string, Record<string, RawOperation>>).flatMap(([path, ops]) =>
  Object.entries(ops).map(([method, op]) => ({
    id: op.operationId ?? `${method} ${path}`,
    method: method.toUpperCase() as 'GET' | 'POST',
    path,
    summary: op.summary ?? '',
    description: op.description ?? '',
    tag: op.tags?.[0] ?? '',
    upload: !!op.requestBody,
    params: (op.parameters ?? []).filter((p) => p.in === 'query').map((p) => ({
      name: p.name,
      description: (p.description ?? '').replace(/ May also be sent as a form field\.$/, ''),
      values: p.schema?.enum,
      type: Array.isArray(p.schema?.type) ? p.schema!.type.filter((x) => x !== 'null').join('') : p.schema?.type ?? 'string',
      default: p.schema?.default === undefined ? undefined : String(p.schema.default),
    })),
    responses: Object.keys(op.responses ?? {}),
  })),
)

export const SPEC_TITLE: string = spec.info.title
