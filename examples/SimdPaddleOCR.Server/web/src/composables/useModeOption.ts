import { computed, type WritableComputedRef } from 'vue'
import type { Mode } from '@/api/types'
import { useWorkbench, type ModeOptions } from '@/stores/workbench'

/** v-model for one option of a mode; changing it re-runs the current image. */
export function useModeOption<M extends Mode, K extends keyof ModeOptions[M]>(mode: M, key: K): WritableComputedRef<ModeOptions[M][K]> {
  const wb = useWorkbench()
  return computed({
    get: () => (wb.options[mode] as ModeOptions[M])[key],
    set: (v) => wb.setOption(mode, key, v),
  })
}
