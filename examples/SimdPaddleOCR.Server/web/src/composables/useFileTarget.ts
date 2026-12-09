import { onActivated, onBeforeUnmount, onDeactivated, onMounted } from 'vue'
import { useUi } from '@/stores/ui'

/** Makes this page the receiver of images dropped anywhere on the window or pasted with Ctrl+V. */
export function useFileTarget(handler: (files: File[]) => void): void {
  const ui = useUi()
  const on = () => (ui.fileHandler = handler)
  const off = () => {
    if (ui.fileHandler === handler) ui.fileHandler = null
  }
  onMounted(on)
  onActivated(on)
  onDeactivated(off)
  onBeforeUnmount(off)
}
