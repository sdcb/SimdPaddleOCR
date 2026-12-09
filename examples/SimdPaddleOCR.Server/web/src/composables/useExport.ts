import { useI18n } from 'vue-i18n'
import { canCopyImage, copyImage, copyText, downloadBlob, downloadText } from '@/lib/download'
import { canvasToBlob } from '@/lib/image'
import { useUi } from '@/stores/ui'

/** Download / copy helpers that report the outcome with a toast. */
export function useExport() {
  const ui = useUi()
  const { t } = useI18n()
  return {
    text(text: string, name: string, type?: string) {
      downloadText(text, name, type)
    },
    async copy(text: string, what?: string) {
      try {
        await copyText(text)
        ui.toast('success', what ? t('export.copiedWhat', { what }) : t('common.copied'))
      } catch {
        ui.toast('error', t('common.copyFailed'))
      }
    },
    async png(canvas: () => HTMLCanvasElement, name: string) {
      downloadBlob(await canvasToBlob(canvas()), name)
    },
    canCopyImage: canCopyImage(),
    async copyPng(canvas: () => HTMLCanvasElement) {
      try {
        await copyImage(canvasToBlob(canvas()))
        ui.toast('success', t('export.imageCopied'))
      } catch {
        ui.toast('error', t('common.copyFailed'))
      }
    },
  }
}
