import type { components } from './schema'

type S = components['schemas']

export type OcrResponse = S['OcrResponse']
export type OcrLine = S['OcrLine']
export type OcrCharacter = S['OcrCharacter']
export type DocumentResponse = S['DocumentResponse']
export type DocumentRegion = S['DocumentRegion']
export type LayoutResponse = S['LayoutResponse']
export type TableResponse = S['TableResponse']
export type TableCell = S['TableCell']
export type SealResponse = S['SealResponse']
export type SealLine = S['SealLine']
export type UnwarpResponse = S['UnwarpResponse']
export type PageInfo = S['PageInfo']
export type Timings = S['Timings']
export type SystemResponse = S['SystemResponse']
export type ModelsResponse = S['ModelsResponse']
export type ModelInfo = S['ModelInfo']
export type LanguageInfo = S['LanguageInfo']
export type GateStats = S['GateStats']
export type ApiProblem = S['ApiProblem']

/** The workbench modes; each maps to one inference endpoint. */
export type Mode = 'ocr' | 'document' | 'table' | 'seal' | 'unwarp'

export interface ModeResponse {
  ocr: OcrResponse
  document: DocumentResponse
  table: TableResponse
  seal: SealResponse
  unwarp: UnwarpResponse
}

export type AnyResponse = ModeResponse[Mode]

export type Point = [number, number]
