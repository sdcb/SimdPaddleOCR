<script setup lang="ts">
import { HardDrive, History, Search, ShieldCheck, Trash2, X } from '@lucide/vue'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import type { Mode } from '@/api/types'
import { formatBytes, relativeTime } from '@/lib/format'
import { clearHistory, deleteEntry, listEntries, type HistoryMeta } from '@/lib/history'
import { useSettings } from '@/stores/settings'
import { useUi } from '@/stores/ui'
import { useWorkbench } from '@/stores/workbench'
import Button from '@/components/ui/Button.vue'
import Dialog from '@/components/ui/Dialog.vue'
import Segmented from '@/components/ui/Segmented.vue'
import Toggle from '@/components/ui/Toggle.vue'

const { t } = useI18n()
const router = useRouter()
const settings = useSettings()
const ui = useUi()
const wb = useWorkbench()

const entries = ref<HistoryMeta[]>([])
const loading = ref(true)
const query = ref('')
const filter = ref<'all' | Mode>('all')
const usage = ref<{ usage?: number; quota?: number }>({})
const confirmClear = ref(false)
const urls = new Map<string, string>()

const filters = computed(() => [{ value: 'all' as const, label: t('history.all') }, ...(['ocr', 'document', 'table', 'seal', 'unwarp'] as Mode[]).map((m) => ({ value: m, label: t(`nav.${m}`) }))])
const shown = computed(() => {
  const q = query.value.trim().toLowerCase()
  return entries.value.filter((e) => (filter.value === 'all' || e.mode === filter.value) && (!q || e.name.toLowerCase().includes(q) || e.snippet.toLowerCase().includes(q)))
})
const stored = computed(() => entries.value.reduce((a, e) => a + e.bytes, 0))

function thumb(e: HistoryMeta) {
  let url = urls.get(e.id)
  if (!url) urls.set(e.id, (url = URL.createObjectURL(e.thumb)))
  return url
}

async function load() {
  try {
    entries.value = await listEntries()
  } catch {
    entries.value = []
  } finally {
    loading.value = false
  }
  usage.value = (await navigator.storage?.estimate?.().catch(() => ({}))) ?? {}
}

async function open(e: HistoryMeta) {
  const mode = await wb.openHistory(e.id)
  if (mode) await router.push(`/${mode}`)
  else ui.toast('error', t('history.missing'))
}

async function remove(e: HistoryMeta) {
  await deleteEntry(e.id)
  entries.value = entries.value.filter((x) => x.id !== e.id)
  const url = urls.get(e.id)
  if (url) URL.revokeObjectURL(url)
}

async function clearAll() {
  await clearHistory()
  confirmClear.value = false
  entries.value = []
  ui.toast('success', t('history.cleared'))
  void load()
}

function countLabel(e: HistoryMeta) {
  if (e.mode === 'unwarp') return `${e.width} × ${e.height}`
  return t(`history.count.${e.mode}`, { n: e.count }, e.count)
}

onMounted(load)
onBeforeUnmount(() => urls.forEach((u) => URL.revokeObjectURL(u)))
</script>

<template>
  <div class="h-full overflow-y-auto">
    <div class="mx-auto max-w-7xl px-5 py-8 sm:px-8">
      <div class="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 class="flex items-center gap-2.5 text-2xl font-semibold tracking-tight"><History class="size-6 text-accent" /> {{ t('nav.history') }}</h1>
          <p class="mt-2 flex items-center gap-1.5 text-[13px] text-fg-2"><ShieldCheck class="size-4 text-success" /> {{ t('history.local') }}</p>
        </div>
        <div class="flex flex-wrap items-center gap-3">
          <span class="tabular flex items-center gap-1.5 text-xs text-fg-3"><HardDrive class="size-3.5" />
            {{ t('history.usage', { n: entries.length, limit: settings.historyLimit, size: formatBytes(stored) }) }}
            <template v-if="usage.quota"> · {{ t('history.quota', { size: formatBytes(usage.quota) }) }}</template>
          </span>
          <Toggle v-model="settings.historyEnabled" :label="t('history.enabled')" />
          <Button size="sm" variant="ghost" :disabled="!entries.length" @click="confirmClear = true"><Trash2 class="size-3.5" /> {{ t('history.clear') }}</Button>
        </div>
      </div>

      <div class="mt-6 flex flex-wrap items-center gap-3">
        <div class="flex h-9 w-full max-w-sm items-center gap-2 rounded-xl border border-line bg-surface px-3 shadow-card focus-within:border-accent">
          <Search class="size-4 text-fg-3" />
          <input v-model="query" :placeholder="t('history.search')" class="w-full bg-transparent text-[13px] outline-none placeholder:text-fg-3" />
          <button v-if="query" type="button" class="text-fg-3 hover:text-fg" :aria-label="t('common.clear')" @click="query = ''"><X class="size-3.5" /></button>
        </div>
        <div class="no-scrollbar -mx-5 max-w-[calc(100%+2.5rem)] overflow-x-auto px-5 sm:mx-0 sm:max-w-full sm:px-0"><Segmented v-model="filter" :options="filters" :label="t('history.filter')" /></div>
      </div>

      <div v-if="!settings.historyEnabled" class="mt-6 rounded-xl border border-warning/30 bg-warning-soft px-4 py-3 text-[13px] text-fg-2">{{ t('history.disabled') }}</div>

      <div v-if="loading" class="mt-6 grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-4">
        <div v-for="i in 8" :key="i" class="skeleton h-64 rounded-2xl" />
      </div>
      <div v-else-if="!shown.length" class="mt-16 flex flex-col items-center text-center">
        <div class="relative mb-6">
          <div class="absolute inset-0 rounded-full bg-accent/20 blur-2xl" />
          <svg viewBox="0 0 120 100" class="relative w-36" fill="none">
            <rect x="20" y="18" width="70" height="56" rx="10" class="fill-surface stroke-line-strong" stroke-width="2" />
            <rect x="30" y="28" width="70" height="56" rx="10" class="fill-surface stroke-line-strong" stroke-width="2" />
            <rect x="40" y="38" width="38" height="5" rx="2.5" class="fill-accent/40" />
            <rect x="40" y="50" width="50" height="5" rx="2.5" class="fill-line-strong" />
            <rect x="40" y="62" width="28" height="5" rx="2.5" class="fill-line-strong" />
          </svg>
        </div>
        <p class="text-[15px] font-semibold">{{ entries.length ? t('common.noMatches') : t('history.empty') }}</p>
        <p class="mt-1.5 max-w-sm text-[13px] text-fg-3">{{ t('history.emptySub') }}</p>
        <Button v-if="!entries.length" class="mt-5" variant="primary" @click="router.push('/ocr')">{{ t('home.start') }}</Button>
      </div>
      <TransitionGroup v-else tag="ul" class="mt-6 grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-4"
        enter-from-class="opacity-0 translate-y-2" enter-active-class="transition duration-300" leave-to-class="opacity-0 scale-95" leave-active-class="transition duration-200">
        <li v-for="e in shown" :key="e.id" class="group card relative overflow-hidden transition-all hover:-translate-y-0.5 hover:shadow-pop">
          <button type="button" class="block w-full text-left" @click="open(e)">
            <div class="relative aspect-[4/3] overflow-hidden border-b border-line bg-surface-2">
              <img :src="thumb(e)" alt="" class="size-full object-cover object-top transition-transform duration-500 group-hover:scale-[1.03]" loading="lazy" />
              <span class="absolute bottom-2 left-2 rounded-md bg-black/60 px-1.5 py-0.5 text-[11px] font-medium text-white backdrop-blur">{{ t(`nav.${e.mode}`) }}</span>
            </div>
            <div class="p-3.5">
              <p class="truncate text-[13.5px] font-medium" :title="e.name">{{ e.name }}</p>
              <p class="mt-1 line-clamp-2 h-9 text-xs leading-relaxed text-fg-3">{{ e.snippet || '—' }}</p>
              <p class="tabular mt-2 flex items-center justify-between text-[11px] text-fg-3">
                <span>{{ countLabel(e) }}</span><span :title="new Date(e.createdAt).toLocaleString()">{{ relativeTime(e.createdAt, settings.locale) }}</span>
              </p>
            </div>
          </button>
          <button type="button" :aria-label="t('common.remove')" class="absolute top-2 right-2 flex size-7 items-center justify-center rounded-lg bg-surface/90 text-fg-2 opacity-0 shadow-card transition-opacity group-hover:opacity-100 hover:text-danger focus-visible:opacity-100" @click="remove(e)">
            <Trash2 class="size-3.5" />
          </button>
        </li>
      </TransitionGroup>
    </div>

    <Dialog v-model:open="confirmClear" :title="t('history.clearTitle')" :description="t('history.clearBody', { n: entries.length }, entries.length)">
      <div class="flex justify-end gap-2">
        <Button @click="confirmClear = false">{{ t('common.cancel') }}</Button>
        <Button variant="danger" @click="clearAll">{{ t('history.clear') }}</Button>
      </div>
    </Dialog>
  </div>
</template>
