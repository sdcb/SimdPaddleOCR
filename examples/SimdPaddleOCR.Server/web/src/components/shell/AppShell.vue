<script setup lang="ts">
import { ImageDown } from '@lucide/vue'
import { DialogContent, DialogOverlay, DialogPortal, DialogRoot, DialogTitle, TooltipProvider, VisuallyHidden } from 'reka-ui'
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { filesFromDrop, imagesFromClipboard } from '@/lib/image'
import { useUi } from '@/stores/ui'
import { useWorkbench } from '@/stores/workbench'
import ApiKeyDialog from './ApiKeyDialog.vue'
import ShortcutsDialog from './ShortcutsDialog.vue'
import SideNav from './SideNav.vue'
import Toaster from './Toaster.vue'
import TopBar from './TopBar.vue'

const { t } = useI18n()
const ui = useUi()
const wb = useWorkbench()
const router = useRouter()
const drawer = ref(false)
const dragging = ref(false)
let depth = 0

/** No page took the files: open them in OCR. */
async function fallback(files: File[]) {
  const added = await wb.addFiles(files)
  await router.push('/ocr')
  if (added[0]) wb.open('ocr', added[0].id)
}

function deliver(files: File[]) {
  if (!files.length) return
  if (ui.fileHandler) ui.fileHandler(files)
  else void fallback(files)
}

const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes('Files')

function onDragEnter(e: DragEvent) {
  if (!hasFiles(e)) return
  e.preventDefault()
  depth++
  dragging.value = true
}
function onDragOver(e: DragEvent) {
  if (!hasFiles(e)) return
  e.preventDefault()
  e.dataTransfer!.dropEffect = 'copy'
}
function onDragLeave(e: DragEvent) {
  if (!hasFiles(e)) return
  depth = Math.max(0, depth - 1)
  if (!depth) dragging.value = false
}
async function onDrop(e: DragEvent) {
  if (!hasFiles(e)) return
  e.preventDefault()
  depth = 0
  dragging.value = false
  const files = await filesFromDrop(e.dataTransfer!)
  if (files.length) deliver(files)
  else ui.toast('error', t('drop.noImages'))
}

function editing(target: EventTarget | null) {
  return target instanceof HTMLElement && !!target.closest('input, textarea, [contenteditable="true"]')
}

function onPaste(e: ClipboardEvent) {
  if (editing(e.target)) return
  const files = imagesFromClipboard(e)
  if (!files.length) return
  e.preventDefault()
  deliver(files)
}

function onKey(e: KeyboardEvent) {
  if (e.key === '?' && !editing(e.target) && !e.ctrlKey && !e.metaKey) {
    ui.shortcuts = !ui.shortcuts
    e.preventDefault()
  }
}

onMounted(() => {
  window.addEventListener('dragenter', onDragEnter)
  window.addEventListener('dragover', onDragOver)
  window.addEventListener('dragleave', onDragLeave)
  window.addEventListener('drop', onDrop)
  window.addEventListener('paste', onPaste)
  window.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  window.removeEventListener('dragenter', onDragEnter)
  window.removeEventListener('dragover', onDragOver)
  window.removeEventListener('dragleave', onDragLeave)
  window.removeEventListener('drop', onDrop)
  window.removeEventListener('paste', onPaste)
  window.removeEventListener('keydown', onKey)
})
</script>

<template>
  <TooltipProvider :delay-duration="350">
    <div class="flex h-dvh overflow-hidden">
      <aside class="hidden shrink-0 border-r border-line bg-surface/60 lg:block"><SideNav /></aside>
      <div class="flex min-w-0 flex-1 flex-col">
        <TopBar @menu="drawer = true" />
        <main class="relative min-h-0 flex-1 overflow-hidden"><slot /></main>
      </div>
    </div>

    <DialogRoot v-model:open="drawer">
      <DialogPortal>
        <DialogOverlay class="fixed inset-0 z-50 bg-black/40 backdrop-blur-[2px] data-[state=open]:animate-fade-in lg:hidden" />
        <DialogContent class="fixed inset-y-0 left-0 z-50 border-r border-line bg-surface shadow-pop data-[state=open]:animate-[fade-in_.2s] lg:hidden" :aria-describedby="undefined">
          <VisuallyHidden><DialogTitle>{{ t('nav.main') }}</DialogTitle></VisuallyHidden>
          <SideNav drawer @navigate="drawer = false" />
        </DialogContent>
      </DialogPortal>
    </DialogRoot>

    <Transition enter-from-class="opacity-0" enter-active-class="transition duration-150" leave-to-class="opacity-0" leave-active-class="transition duration-150">
      <div v-if="dragging" class="pointer-events-none fixed inset-0 z-[70] flex items-center justify-center bg-accent/10 p-6 backdrop-blur-[3px]">
        <div class="absolute inset-4 rounded-3xl border-2 border-dashed border-accent" />
        <div class="flex flex-col items-center gap-3 rounded-2xl bg-surface px-8 py-6 shadow-pop">
          <ImageDown class="size-8 text-accent" />
          <p class="text-[15px] font-semibold">{{ t('drop.release') }}</p>
        </div>
      </div>
    </Transition>

    <ApiKeyDialog />
    <ShortcutsDialog />
    <Toaster />
  </TooltipProvider>
</template>
