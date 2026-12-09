<script setup lang="ts">
import { Activity, Boxes, Cpu, Download, Gauge, KeyRound, MemoryStick, RefreshCw, Server } from '@lucide/vue'
import { useDocumentVisibility, useIntervalFn } from '@vueuse/core'
import { computed, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { ModelInfo } from '@/api/types'
import { useErrorText } from '@/composables/useErrorText'
import { backendLabel, formatBytes, formatDuration, formatMs } from '@/lib/format'
import { useServer } from '@/stores/server'
import { useSettings } from '@/stores/settings'
import { useUi } from '@/stores/ui'
import Sparkline from '@/components/system/Sparkline.vue'
import Badge from '@/components/ui/Badge.vue'
import Button from '@/components/ui/Button.vue'

const { t, te } = useI18n()
const server = useServer()
const settings = useSettings()
const ui = useUi()
const errorText = useErrorText()
const visible = useDocumentVisibility()

const sys = computed(() => server.system)
const memory = ref<{ t: number; v: number }[]>([])
const MAX_SAMPLES = 90

function sample() {
  const s = sys.value
  if (!s) return
  memory.value = [...memory.value.slice(-(MAX_SAMPLES - 1)), { t: Date.now(), v: s.memory.workingSetBytes }]
}
watch(sys, sample)
const { pause, resume } = useIntervalFn(() => void server.refreshSystem(), 2000, { immediate: false })
watch(visible, (v) => (v === 'visible' ? resume() : pause()), { immediate: true })
onMounted(() => void server.refresh())

const utilization = computed(() => (sys.value ? sys.value.gate.active / sys.value.limits.maxConcurrency : 0))
const models = computed(() => server.models?.models ?? [])
const unloaded = computed(() => models.value.filter((m) => m.status !== 'loaded'))
const statusTone = (s: ModelInfo['status']) => ({ loaded: 'success', loading: 'accent', failed: 'danger', unloaded: 'neutral' } as const)[s]
const kindLabel = (k: string) => (te(`system.kind.${k}`) ? t(`system.kind.${k}`) : k)

async function load(id: string) {
  try {
    await server.loadModel(id)
  } catch (e) {
    ui.toast('error', t('system.loadFailed', { id }), errorText(e).detail)
  }
}

async function loadAll() {
  for (const m of unloaded.value) await load(m.id)
  ui.toast('success', t('system.allLoaded'))
}
</script>

<template>
  <div class="h-full overflow-y-auto">
    <div class="mx-auto max-w-7xl space-y-6 px-5 py-8 sm:px-8">
      <div class="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 class="flex items-center gap-2.5 text-2xl font-semibold tracking-tight"><Activity class="size-6 text-accent" /> {{ t('nav.system') }}</h1>
          <p class="mt-2 text-[13px] text-fg-2">{{ t('system.subtitle') }}</p>
        </div>
        <Button size="sm" @click="server.refresh()"><RefreshCw class="size-3.5" /> {{ t('common.refresh') }}</Button>
      </div>

      <div v-if="!sys" class="grid gap-4 md:grid-cols-2 xl:grid-cols-4"><div v-for="i in 4" :key="i" class="skeleton h-48 rounded-2xl" /></div>
      <template v-else>
        <div class="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <section class="card p-5">
            <h2 class="flex items-center gap-2 text-[13px] font-semibold"><Server class="size-4 text-fg-3" /> {{ t('system.server') }}</h2>
            <dl class="mt-4 space-y-2.5 text-[13px]">
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.version') }}</dt><dd class="truncate font-mono text-xs" :title="sys.server.version">{{ sys.server.version }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.library') }}</dt><dd class="truncate font-mono text-xs" :title="sys.server.libraryVersion">{{ sys.server.libraryVersion }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.build') }}</dt><dd>{{ sys.server.build }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.uptime') }}</dt><dd :title="new Date(sys.server.startedAt).toLocaleString()">{{ formatDuration(sys.server.uptimeSeconds, settings.locale) }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.ready') }}</dt><dd><Badge :tone="sys.server.ready ? 'success' : 'warning'">{{ sys.server.ready ? t('status.online') : t('status.starting') }}</Badge></dd></div>
            </dl>
          </section>
          <section class="card p-5">
            <h2 class="flex items-center gap-2 text-[13px] font-semibold"><Cpu class="size-4 text-fg-3" /> {{ t('system.hardware') }}</h2>
            <p class="mt-4 text-[13px] font-medium leading-snug">{{ sys.hardware.cpuName ?? sys.runtime.architecture }}</p>
            <p class="tabular mt-1 text-xs text-fg-3">{{ t('system.coresN', { n: sys.hardware.logicalCores }, sys.hardware.logicalCores) }} · {{ sys.runtime.architecture }}</p>
            <div class="mt-3 flex flex-wrap gap-1.5">
              <span v-for="i in sys.hardware.instructionSets" :key="i" class="rounded-md border border-accent/25 bg-accent-soft px-2 py-0.5 font-mono text-[11px] font-semibold text-accent">{{ i }}</span>
            </div>
            <p class="mt-3 text-xs text-fg-3">{{ t('system.backend') }} <span class="font-medium text-fg">{{ backendLabel(sys.hardware.backend) }}</span></p>
          </section>
          <section class="card p-5">
            <h2 class="flex items-center gap-2 text-[13px] font-semibold"><Boxes class="size-4 text-fg-3" /> {{ t('system.runtime') }}</h2>
            <dl class="mt-4 space-y-2.5 text-[13px]">
              <div class="flex justify-between gap-3"><dt class="text-fg-3">.NET</dt><dd>{{ sys.runtime.framework.replace('.NET ', '') }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="shrink-0 text-fg-3">{{ t('system.os') }}</dt><dd class="truncate" :title="sys.runtime.os">{{ sys.runtime.os }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.container') }}</dt><dd>{{ sys.runtime.container ? t('common.yes') : t('common.no') }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.apiKey') }}</dt><dd class="flex items-center gap-1"><KeyRound class="size-3.5 text-fg-3" />{{ sys.apiKeyRequired ? t('system.required') : t('system.off') }}</dd></div>
            </dl>
          </section>
          <section class="card p-5">
            <h2 class="flex items-center gap-2 text-[13px] font-semibold"><Gauge class="size-4 text-fg-3" /> {{ t('system.limits') }}</h2>
            <dl class="mt-4 space-y-2.5 text-[13px]">
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.maxUpload') }}</dt><dd class="tabular">{{ formatBytes(sys.limits.maxUploadBytes) }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.maxPixels') }}</dt><dd class="tabular">{{ (sys.limits.maxImagePixels / 1e6).toFixed(0) }} MP</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.concurrency') }}</dt><dd class="tabular">{{ sys.limits.maxConcurrency }}</dd></div>
              <div class="flex justify-between gap-3"><dt class="text-fg-3">{{ t('system.queue') }}</dt><dd class="tabular">{{ sys.limits.maxQueue }}</dd></div>
            </dl>
          </section>
        </div>

        <div class="grid gap-4 lg:grid-cols-[3fr_2fr]">
          <section class="card p-5">
            <div class="flex flex-wrap items-baseline justify-between gap-2">
              <h2 class="flex items-center gap-2 text-[13px] font-semibold"><MemoryStick class="size-4 text-fg-3" /> {{ t('system.memory') }}</h2>
              <span class="tabular text-2xl font-semibold tracking-tight">{{ formatBytes(sys.memory.workingSetBytes) }}</span>
            </div>
            <div class="mt-6"><Sparkline :points="memory" :format="formatBytes" :label="t('system.workingSet')" /></div>
            <dl class="tabular mt-4 grid grid-cols-3 gap-3 text-[13px]">
              <div><dt class="text-xs text-fg-3">{{ t('system.peak') }}</dt><dd class="mt-0.5 font-medium">{{ formatBytes(sys.memory.peakWorkingSetBytes) }}</dd></div>
              <div><dt class="text-xs text-fg-3">{{ t('system.managed') }}</dt><dd class="mt-0.5 font-medium">{{ formatBytes(sys.memory.managedHeapBytes) }}</dd></div>
              <div><dt class="text-xs text-fg-3">{{ t('system.available') }}</dt><dd class="mt-0.5 font-medium">{{ formatBytes(sys.memory.availableBytes) }}</dd></div>
            </dl>
            <p class="mt-3 text-[11px] text-fg-3">{{ t('system.memoryNote') }}</p>
          </section>
          <section class="card p-5">
            <h2 class="flex items-center gap-2 text-[13px] font-semibold"><Activity class="size-4 text-fg-3" /> {{ t('system.gate') }}</h2>
            <div class="mt-5 flex items-end gap-2">
              <span class="tabular text-4xl font-semibold tracking-tight">{{ sys.gate.active }}</span>
              <span class="tabular pb-1 text-[13px] text-fg-3">/ {{ sys.limits.maxConcurrency }} {{ t('system.running') }}</span>
              <span class="flex-1" />
              <span class="tabular pb-1 text-[13px]"><span class="font-semibold">{{ sys.gate.queued }}</span> <span class="text-fg-3">{{ t('system.queued') }}</span></span>
            </div>
            <div class="mt-3 flex h-2 gap-0.5">
              <div v-for="i in sys.limits.maxConcurrency" :key="i" :class="['h-full flex-1 rounded-[3px] transition-colors', i <= sys.gate.active ? 'bg-[var(--series-1)]' : 'bg-surface-3']" />
            </div>
            <p class="mt-1.5 text-[11px] text-fg-3">{{ t('system.utilization', { pct: Math.round(utilization * 100) }) }}</p>
            <dl class="tabular mt-5 grid grid-cols-3 gap-x-3 gap-y-3 text-[13px]">
              <div><dt class="text-xs text-fg-3">{{ t('system.completed') }}</dt><dd class="mt-0.5 font-medium">{{ sys.gate.completed }}</dd></div>
              <div><dt class="text-xs text-fg-3">{{ t('system.avgLatency') }}</dt><dd class="mt-0.5 font-medium">{{ sys.gate.completed ? formatMs(sys.gate.averageMs) : '–' }}</dd></div>
              <div><dt class="text-xs text-fg-3">{{ t('system.rejected') }}</dt><dd :class="['mt-0.5 font-medium', sys.gate.rejected && 'text-warning']">{{ sys.gate.rejected }}</dd></div>
              <div><dt class="text-xs text-fg-3">{{ t('system.canceled') }}</dt><dd class="mt-0.5 font-medium">{{ sys.gate.canceled }}</dd></div>
              <div><dt class="text-xs text-fg-3">{{ t('system.faulted') }}</dt><dd :class="['mt-0.5 font-medium', sys.gate.faulted && 'text-danger']">{{ sys.gate.faulted }}</dd></div>
            </dl>
          </section>
        </div>

        <section class="card overflow-hidden">
          <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
            <div>
              <h2 class="flex items-center gap-2 text-[13px] font-semibold"><Boxes class="size-4 text-fg-3" /> {{ t('system.models') }}</h2>
              <p class="mt-0.5 text-xs text-fg-3">{{ t('system.modelsSub', { loaded: server.loadedCount, total: models.length }) }}</p>
            </div>
            <Button size="sm" :disabled="!unloaded.length || server.loading.size > 0" @click="loadAll"><Download class="size-3.5" /> {{ t('system.loadAll') }}</Button>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-[13px]">
              <thead>
                <tr class="border-b border-line text-left text-xs text-fg-3">
                  <th class="px-5 py-2.5 font-medium">{{ t('system.model') }}</th>
                  <th class="px-3 py-2.5 font-medium">{{ t('system.kindTitle') }}</th>
                  <th class="px-3 py-2.5 font-medium">{{ t('system.status') }}</th>
                  <th class="px-3 py-2.5 text-right font-medium">{{ t('system.size') }}</th>
                  <th class="px-3 py-2.5 text-right font-medium">{{ t('system.loadTime') }}</th>
                  <th class="px-5 py-2.5" />
                </tr>
              </thead>
              <tbody class="divide-y divide-line">
                <tr v-for="m in models" :key="m.id" class="hover:bg-surface-2/60">
                  <td class="px-5 py-2.5"><span class="font-mono text-xs font-medium">{{ m.id }}</span><span class="ml-2 text-fg-3">{{ m.name }}</span></td>
                  <td class="px-3 py-2.5 text-fg-2">{{ kindLabel(m.kind) }}</td>
                  <td class="px-3 py-2.5"><Badge :tone="statusTone(server.loading.has(m.id) ? 'loading' : m.status)" :title="m.error ?? undefined">{{ t(`system.modelStatus.${server.loading.has(m.id) ? 'loading' : m.status}`) }}</Badge></td>
                  <td class="tabular px-3 py-2.5 text-right text-fg-2">{{ formatBytes(m.sizeBytes) }}</td>
                  <td class="tabular px-3 py-2.5 text-right text-fg-2">{{ m.loadMs != null ? formatMs(m.loadMs) : '–' }}</td>
                  <td class="px-5 py-2.5 text-right">
                    <Button v-if="m.status !== 'loaded'" size="xs" variant="ghost" :loading="server.loading.has(m.id)" @click="load(m.id)">{{ t('system.load') }}</Button>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </template>
    </div>
  </div>
</template>
