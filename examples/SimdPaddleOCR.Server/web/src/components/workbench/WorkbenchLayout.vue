<script setup lang="ts">
import { CircleCheck, History, Play, Square } from '@lucide/vue'
import { computed, onBeforeUnmount, onMounted, type Component } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Mode } from '@/api/types'
import { useFileTarget } from '@/composables/useFileTarget'
import { formatMs } from '@/lib/format'
import { useUi } from '@/stores/ui'
import { useWorkbench } from '@/stores/workbench'
import ImageViewer from '../viewer/ImageViewer.vue'
import Button from '../ui/Button.vue'
import Spinner from '../ui/Spinner.vue'
import Tip from '../ui/Tip.vue'
import DropZone from './DropZone.vue'
import ToolHeader from './ToolHeader.vue'
import ErrorNotice from './ErrorNotice.vue'
import InputRail from './InputRail.vue'

const props = defineProps<{
  mode: Mode
  icon: Component
  /** what the viewer shows; defaults to the run's page image or the input */
  source?: CanvasImageSource | null
  compare?: CanvasImageSource | null
}>()

const { t } = useI18n()
const wb = useWorkbench()
const ui = useUi()

const input = computed(() => wb.input(wb.selected[props.mode]))
const run = computed(() => (input.value ? wb.runs[props.mode][input.value.id] : undefined))
const running = computed(() => run.value?.status === 'running')
const shown = computed(() => props.source ?? run.value?.pageImage?.bitmap ?? input.value?.image?.bitmap ?? null)
const dims = computed(() => {
  const page = (run.value?.result as { page?: { width: number; height: number } } | undefined)?.page
  if (page) return { w: page.width, h: page.height }
  const img = input.value?.image
  return { w: img?.width ?? 0, h: img?.height ?? 0 }
})

async function addFiles(files: File[]) {
  const added = await wb.addFiles(files)
  const first = added[0]
  if (first) {
    if (!first.image) ui.toast('info', t('workbench.noPreview'), first.name)
    wb.open(props.mode, first.id)
  }
}

async function sample(file: string) {
  try {
    await wb.openSample(props.mode, file)
  } catch (e) {
    ui.toast('error', t('errors.sampleFailed'), e instanceof Error ? e.message : String(e))
  }
}

useFileTarget((files) => void addFiles(files))

function onKey(e: KeyboardEvent) {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && input.value) {
    e.preventDefault()
    void wb.execute(props.mode)
  }
}
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <div class="flex h-full min-h-0 flex-col">
    <!-- header: title, options, actions -->
    <ToolHeader :icon="icon" :title="t(`nav.${mode}`)">
      <template #options><slot name="options" /></template>
      <template #actions>
        <slot name="actions" :run="run" :input="input" />
        <Tip v-if="input" :text="running ? t('workbench.cancel') : t('workbench.rerun')" kbd="Ctrl ↵">
          <Button v-if="running" variant="secondary" size="sm" @click="wb.cancel(mode)"><Square class="size-3.5 fill-current" /> {{ t('workbench.cancel') }}</Button>
          <Button v-else variant="primary" size="sm" @click="wb.execute(mode)"><Play class="size-3.5 fill-current" /> {{ t('workbench.run') }}</Button>
        </Tip>
      </template>
    </ToolHeader>

    <div v-if="!input" class="min-h-0 flex-1 overflow-auto">
      <DropZone :mode="mode" multiple @files="addFiles" @sample="sample" />
    </div>

    <div v-else class="grid min-h-0 flex-1 grid-cols-1 grid-rows-[72px_minmax(320px,56vh)_auto] overflow-auto lg:grid-cols-[76px_minmax(0,1fr)_minmax(360px,420px)] lg:grid-rows-1 lg:overflow-hidden 2xl:grid-cols-[76px_minmax(0,1fr)_480px]">
      <InputRail class="border-b border-line lg:hidden" horizontal :inputs="wb.inputs" :selected="input.id" @open="wb.open(mode, $event)" @remove="wb.removeInput" @files="addFiles" />
      <InputRail class="hidden border-r border-line bg-surface/40 lg:flex" :inputs="wb.inputs" :selected="input.id" @open="wb.open(mode, $event)" @remove="wb.removeInput" @files="addFiles" />

      <section class="relative min-h-0 min-w-0">
        <ImageViewer :source="shown" :width="dims.w" :height="dims.h" :compare="compare" :scanning="running">
          <template #overlay="{ scale }"><slot name="overlay" :scale="scale" /></template>
          <template #hud>
            <div class="pointer-events-none absolute top-3 left-3 z-20 flex flex-wrap items-center gap-2" data-viewer-ui>
              <Transition mode="out-in" enter-from-class="opacity-0 -translate-y-1" enter-active-class="transition duration-200" leave-to-class="opacity-0" leave-active-class="transition duration-150">
                <div v-if="running" key="run" class="glass pointer-events-auto flex h-8 items-center gap-2 rounded-xl border border-line pr-1 pl-3 text-[13px] font-medium shadow-card">
                  <Spinner class="size-3.5 text-accent" /> {{ t('workbench.running') }}
                  <button type="button" class="rounded-lg px-2 py-1 text-xs text-fg-3 hover:bg-surface-2 hover:text-fg" @click="wb.cancel(mode)">{{ t('workbench.cancel') }}</button>
                </div>
                <div v-else-if="run?.status === 'done' && run.result" key="done" class="glass flex h-8 items-center gap-2 rounded-xl border border-line px-3 text-[13px] font-medium shadow-card">
                  <template v-if="run.fromHistory"><History class="size-3.5 text-fg-3" /> {{ t('workbench.fromHistory') }}</template>
                  <template v-else><CircleCheck class="size-3.5 text-success" /> <span class="tabular" data-timing>{{ formatMs((run.result as { timings: { totalMs: number } }).timings.totalMs) }}</span></template>
                </div>
              </Transition>
              <div class="pointer-events-auto"><slot name="toolbar" /></div>
            </div>
            <div v-if="!shown" class="absolute inset-0 flex items-center justify-center p-8 text-center text-[13px] text-fg-3">{{ t('workbench.noPreview') }}</div>
          </template>
        </ImageViewer>
      </section>

      <aside class="flex min-h-[420px] min-w-0 flex-col border-t border-line bg-surface lg:min-h-0 lg:border-t-0 lg:border-l">
        <div v-if="run?.status === 'error'" class="p-4 pb-0"><ErrorNotice :error="run.error" @retry="wb.execute(mode)" /></div>
        <slot v-if="run?.result" name="inspector" :run="run" :input="input" />
        <div v-else-if="running" class="space-y-3 p-5" aria-busy="true">
          <div class="skeleton h-4 w-1/3" />
          <div v-for="i in 7" :key="i" class="skeleton h-9" :style="{ opacity: 1 - i * 0.11 }" />
        </div>
      </aside>
    </div>
  </div>
</template>
