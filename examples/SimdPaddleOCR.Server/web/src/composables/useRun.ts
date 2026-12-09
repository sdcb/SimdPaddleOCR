import { computed } from 'vue'
import type { Mode, ModeResponse } from '@/api/types'
import { useWorkbench, type Input, type Run } from '@/stores/workbench'

/** The selected input of a mode, its run and result, and the image the coordinates refer to. */
export function useRun<M extends Mode>(mode: M) {
  const wb = useWorkbench()
  const input = computed<Input | undefined>(() => wb.input(wb.selected[mode]))
  const run = computed<Run<M> | undefined>(() => (input.value ? (wb.runs[mode][input.value.id] as Run<M> | undefined) : undefined))
  const result = computed<ModeResponse[M] | undefined>(() => run.value?.result as ModeResponse[M] | undefined)
  /** the page the coordinates are in: the unwarped page when unwarping, else the upload */
  const base = computed(() => run.value?.pageImage ?? input.value?.image ?? null)
  const fileBase = computed(() => (input.value?.name ?? 'image').replace(/\.[^.]+$/, ''))
  return { input, run, result, base, fileBase }
}
