<script setup lang="ts">
import { CircleCheck, CircleX, Clock, FileArchive, Images, Plus, RotateCw, Square, Trash2, X } from '@lucide/vue'
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { useErrorText } from '@/composables/useErrorText'
import { useFileTarget } from '@/composables/useFileTarget'
import { downloadBlob } from '@/lib/download'
import { formatMs } from '@/lib/format'
import { ACCEPT } from '@/lib/image'
import { SAMPLES, sampleUrl } from '@/lib/samples'
import { useUi } from '@/stores/ui'
import { useBatch, type BatchMode } from '@/stores/batch'
import { useServer } from '@/stores/server'
import { useWorkbench } from '@/stores/workbench'
import type { BatchItem } from '@/lib/batch'
import type { BatchResult } from '@/stores/batch'
import ModelPicker from '@/components/workbench/ModelPicker.vue'
import DropZone from '@/components/workbench/DropZone.vue'
import ToolHeader from '@/components/workbench/ToolHeader.vue'
import Button from '@/components/ui/Button.vue'
import LanguagePicker from '@/components/ui/LanguagePicker.vue'
import Segmented from '@/components/ui/Segmented.vue'
import Spinner from '@/components/ui/Spinner.vue'

const { t } = useI18n()
const router = useRouter()
const batch = useBatch()
const server = useServer()
const wb = useWorkbench()
const errorText = useErrorText()
const picker = ref<HTMLInputElement>()

useFileTarget((files) => batch.add(files))

const modes = computed(() => (['ocr', 'document', 'table', 'seal'] as BatchMode[]).map((m) => ({ value: m, label: t(`nav.${m}`) })))
const model = computed({ get: () => batch.options[batch.mode].model, set: (v: string) => (batch.options[batch.mode].model = v) })
const language = computed({
  get: () => (batch.mode === 'ocr' || batch.mode === 'document' ? batch.options[batch.mode].language : 'zh'),
  set: (v: string) => {
    if (batch.mode === 'ocr' || batch.mode === 'document') batch.options[batch.mode].language = v
  },
})
const concurrency = computed({ get: () => String(batch.concurrency), set: (v: string) => batch.setConcurrency(Number(v)) })
const progress = computed(() => (batch.stats.total ? (batch.stats.finished / batch.stats.total) * 100 : 0))
const busy = computed(() => batch.stats.queued + batch.stats.running > 0)

const ui = useUi()
const loadingSamples = ref(false)

/** Every sample image, so the queue can be tried without files at hand. */
async function addSamples() {
  loadingSamples.value = true
  try {
    const files = await Promise.all(SAMPLES.map(async (s) => {
      const response = await fetch(sampleUrl(s.file))
      if (!response.ok) throw new Error(`${s.file}: HTTP ${response.status}`)
      const blob = await response.blob()
      return new File([blob], s.file, { type: blob.type })
    }))
    batch.add(files)
  } catch (e) {
    ui.toast('error', t('errors.sampleFailed'), e instanceof Error ? e.message : String(e))
  } finally {
    loadingSamples.value = false
  }
}

function picked(e: Event) {
  const input = e.target as HTMLInputElement
  if (input.files?.length) batch.add([...input.files])
  input.value = ''
}

async function open(item: BatchItem<BatchResult>) {
  if (item.status !== 'done' || !item.result) return
  await wb.adopt(item.result.mode, item.file, item.result.response, item.result.fields)
  await router.push(`/${item.result.mode}`)
}

function summary(item: BatchItem<BatchResult>): string {
  const r = item.result
  if (!r) return ''
  const resp = r.response as { lines?: unknown[]; regions?: unknown[]; cells?: unknown[] }
  if (r.mode === 'document') return t('batch.regions', { n: resp.regions?.length ?? 0 }, resp.regions?.length ?? 0)
  if (r.mode === 'table') return t('batch.cells', { n: resp.cells?.length ?? 0 }, resp.cells?.length ?? 0)
  return t('batch.lines', { n: resp.lines?.length ?? 0 }, resp.lines?.length ?? 0)
}

function exportZip() {
  downloadBlob(batch.zip(), `simdpaddleocr-batch-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.zip`)
}
</script>

<template>
  <div class="flex h-full min-h-0 flex-col">
    <ToolHeader :icon="Images" :title="t('nav.batch')">
      <template #options>
        <Segmented v-model="batch.mode" :options="modes" :label="t('batch.mode')" />
        <ModelPicker v-model="model" />
        <LanguagePicker v-if="server.models && (batch.mode === 'ocr' || batch.mode === 'document')" v-model="language" :languages="server.models.languages" />
        <div class="flex items-center gap-2">
          <span class="text-xs font-medium text-fg-3">{{ t('batch.concurrency') }}</span>
          <Segmented v-model="concurrency" size="sm" :options="['1', '2', '3', '4'].map((v) => ({ value: v, label: v }))" :label="t('batch.concurrency')" />
        </div>
      </template>
      <template #actions>
        <Button size="sm" @click="picker?.click()"><Plus class="size-3.5" /> {{ t('batch.add') }}</Button>
        <Button v-if="batch.stats.total" size="sm" variant="primary" :disabled="!batch.stats.done" @click="exportZip"><FileArchive class="size-3.5" /> {{ t('batch.zip') }}</Button>
      </template>
      <input ref="picker" type="file" class="hidden" :accept="ACCEPT" multiple @change="picked" />
    </ToolHeader>

    <div v-if="!batch.stats.total" class="min-h-0 flex-1 overflow-auto">
      <DropZone multiple @files="batch.add">
        <p class="mt-4 text-center text-xs text-fg-3">{{ t('batch.folderHint') }}</p>
        <Button class="mt-6" variant="secondary" size="sm" :disabled="loadingSamples" @click="addSamples"><Spinner v-if="loadingSamples" class="size-3.5" /><Images v-else class="size-3.5" /> {{ t('batch.samples') }}</Button>
      </DropZone>
    </div>

    <template v-else>
      <div class="flex shrink-0 flex-wrap items-center gap-x-5 gap-y-2 border-b border-line px-4 py-3 lg:px-5">
        <div class="min-w-48 flex-1">
          <div class="mb-1.5 flex items-baseline justify-between text-xs">
            <span class="font-medium">{{ t('batch.progress', { done: batch.stats.finished, total: batch.stats.total }) }}</span>
            <span class="tabular text-fg-3">{{ batch.stats.done ? t('batch.avg', { ms: formatMs(batch.stats.avgMs) }) : '' }}</span>
          </div>
          <div class="h-1.5 overflow-hidden rounded-full bg-surface-3">
            <div class="h-full rounded-full bg-gradient-to-r from-accent to-accent-3 transition-[width] duration-500" :style="{ width: `${progress}%` }" />
          </div>
        </div>
        <div class="tabular flex gap-3 text-xs">
          <span class="flex items-center gap-1 text-success"><CircleCheck class="size-3.5" /> {{ batch.stats.done }}</span>
          <span v-if="batch.stats.failed" class="flex items-center gap-1 text-danger"><CircleX class="size-3.5" /> {{ batch.stats.failed }}</span>
          <span v-if="batch.stats.queued" class="flex items-center gap-1 text-fg-3"><Clock class="size-3.5" /> {{ batch.stats.queued }}</span>
        </div>
        <div class="flex gap-1.5">
          <Button v-if="batch.stats.failed || batch.stats.canceled" size="sm" variant="ghost" @click="batch.queue.retryFailed()"><RotateCw class="size-3.5" /> {{ t('batch.retryFailed') }}</Button>
          <Button v-if="busy" size="sm" variant="ghost" @click="batch.queue.cancelAll()"><Square class="size-3.5" /> {{ t('batch.cancelAll') }}</Button>
          <Button size="sm" variant="ghost" @click="batch.clear()"><Trash2 class="size-3.5" /> {{ t('batch.clear') }}</Button>
        </div>
      </div>

      <div class="min-h-0 flex-1 overflow-auto p-4 lg:p-5">
        <TransitionGroup tag="ul" class="grid grid-cols-2 gap-3 sm:grid-cols-[repeat(auto-fill,minmax(180px,1fr))] sm:gap-3.5"
          enter-from-class="opacity-0 scale-95" enter-active-class="transition duration-300" leave-to-class="opacity-0 scale-95" leave-active-class="transition duration-150">
          <li v-for="item in batch.items" :key="item.id" class="group card relative overflow-hidden">
            <button type="button" class="block w-full text-left" :disabled="item.status !== 'done'" @click="open(item)">
              <div class="relative aspect-[4/3] overflow-hidden bg-surface-2">
                <img :src="batch.thumb(item.file)" alt="" class="size-full object-cover" loading="lazy" />
                <div v-if="item.status === 'running'" class="absolute inset-0 overflow-hidden bg-accent/10">
                  <div class="absolute inset-x-0 h-16 -translate-y-full animate-scan bg-gradient-to-b from-transparent to-accent-3/50" />
                </div>
                <div v-if="item.status === 'queued' || item.status === 'canceled'" class="absolute inset-0 bg-surface/50" />
                <span :class="['absolute top-2 left-2 flex h-6 items-center gap-1 rounded-md px-1.5 text-[11px] font-medium shadow-card backdrop-blur',
                  { queued: 'bg-surface/90 text-fg-2', running: 'bg-accent text-white', done: 'bg-success text-white', failed: 'bg-danger text-white', canceled: 'bg-surface/90 text-fg-3' }[item.status]]">
                  <Spinner v-if="item.status === 'running'" class="size-3" />
                  <CircleCheck v-else-if="item.status === 'done'" class="size-3" />
                  <CircleX v-else-if="item.status === 'failed'" class="size-3" />
                  {{ t(`batch.status.${item.status}`) }}
                </span>
              </div>
              <div class="p-2.5">
                <p class="truncate text-[13px] font-medium" :title="item.file.name">{{ item.file.name }}</p>
                <p class="tabular mt-0.5 truncate text-[11px] text-fg-3">
                  <template v-if="item.status === 'done'">{{ summary(item) }} · {{ formatMs(item.ms) }}</template>
                  <span v-else-if="item.status === 'failed'" class="text-danger" :title="errorText(item.error).detail">{{ errorText(item.error).title }}</span>
                  <template v-else>&nbsp;</template>
                </p>
              </div>
            </button>
            <div class="absolute top-2 right-2 flex gap-1 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100">
              <button v-if="item.status === 'failed' || item.status === 'canceled'" type="button" :aria-label="t('common.retry')" class="flex size-6 items-center justify-center rounded-md bg-surface/90 text-fg-2 shadow-card hover:text-fg" @click="batch.queue.retry(item.id)"><RotateCw class="size-3.5" /></button>
              <button v-if="item.status === 'running' || item.status === 'queued'" type="button" :aria-label="t('workbench.cancel')" class="flex size-6 items-center justify-center rounded-md bg-surface/90 text-fg-2 shadow-card hover:text-fg" @click="batch.queue.cancel(item.id)"><Square class="size-3 fill-current" /></button>
              <button type="button" :aria-label="t('common.remove')" class="flex size-6 items-center justify-center rounded-md bg-surface/90 text-fg-2 shadow-card hover:text-danger" @click="batch.remove(item.id)"><X class="size-3.5" /></button>
            </div>
          </li>
        </TransitionGroup>
      </div>
    </template>
  </div>
</template>
