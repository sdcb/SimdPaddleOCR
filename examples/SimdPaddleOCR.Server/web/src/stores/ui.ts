import { defineStore } from 'pinia'
import { ref, shallowRef } from 'vue'
import type { ApiError } from '@/api/client'

export interface Toast {
  id: number
  kind: 'success' | 'error' | 'info'
  title: string
  description?: string
}

export const useUi = defineStore('ui', () => {
  const toasts = ref<Toast[]>([])
  let nextToast = 1

  function toast(kind: Toast['kind'], title: string, description?: string, ms = kind === 'error' ? 6000 : 2600) {
    const id = nextToast++
    toasts.value.push({ id, kind, title, description })
    if (toasts.value.length > 4) toasts.value.shift()
    setTimeout(() => dismiss(id), ms)
  }

  function dismiss(id: number) {
    toasts.value = toasts.value.filter((t) => t.id !== id)
  }

  // API key prompt: concurrent 401s share one dialog
  const keyDialog = ref(false)
  const keyError = ref<'missing' | 'invalid' | null>(null)
  let pending: { promise: Promise<boolean>; resolve: (retry: boolean) => void } | null = null

  function askKey(error?: ApiError): Promise<boolean> {
    keyError.value = error ? (/not valid/i.test(error.detail) ? 'invalid' : 'missing') : null
    keyDialog.value = true
    if (!pending) {
      let resolve!: (v: boolean) => void
      const promise = new Promise<boolean>((r) => (resolve = r))
      pending = { promise, resolve }
    }
    return pending.promise
  }

  function closeKey(retry: boolean) {
    keyDialog.value = false
    pending?.resolve(retry)
    pending = null
  }

  const shortcuts = ref(false)

  /** Where dropped and pasted images go; the page in view registers one (see useFileTarget). */
  const fileHandler = shallowRef<((files: File[]) => void) | null>(null)

  return { toasts, toast, dismiss, keyDialog, keyError, askKey, closeKey, shortcuts, fileHandler }
})
