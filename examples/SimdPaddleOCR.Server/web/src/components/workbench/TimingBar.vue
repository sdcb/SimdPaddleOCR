<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Timings } from '@/api/types'
import { formatMs } from '@/lib/format'

const props = defineProps<{ timings: Timings; roundTripMs?: number }>()
const { t } = useI18n()

// Four groups keep the bar within three validated series colors plus a neutral.
const GROUPS = [
  { key: 'prepare', color: 'color-mix(in oklab, var(--fg-3) 55%, transparent)', stages: ['queueMs', 'decodeMs'] },
  { key: 'page', color: 'var(--series-2)', stages: ['orientationMs', 'unwarpMs'] },
  { key: 'layoutMs', color: 'var(--series-3)', stages: ['layoutMs'] },
  { key: 'inferenceMs', color: 'var(--series-1)', stages: ['inferenceMs'] },
] as const

const ms = (k: string) => (props.timings[k as keyof Timings] as number | null | undefined) ?? 0

const parts = computed(() => {
  const list = GROUPS.map((g) => ({
    key: g.key, color: g.color, ms: g.stages.reduce((a, s) => a + ms(s), 0),
    detail: g.stages.filter((s) => ms(s) > 0.05).map((s) => `${t(`timing.${s}`)} ${formatMs(ms(s))}`).join(' · '),
  })).filter((g) => g.ms > 0.05)
  const total = list.reduce((a, s) => a + s.ms, 0) || 1
  return list.map((s) => ({ ...s, pct: (s.ms / total) * 100 }))
})
const network = computed(() => (props.roundTripMs ? Math.max(0, props.roundTripMs - props.timings.totalMs) : 0))
</script>

<template>
  <div class="space-y-2" data-timing>
    <div class="flex items-baseline justify-between">
      <span class="text-xs font-medium text-fg-3">{{ t('timing.title') }}</span>
      <span class="tabular text-[13px] font-semibold">{{ formatMs(timings.totalMs) }}
        <span v-if="roundTripMs" class="font-normal text-fg-3" :title="t('timing.networkHint', { ms: formatMs(network) })">· {{ t('timing.roundTrip') }} {{ formatMs(roundTripMs) }}</span>
      </span>
    </div>
    <div class="flex h-2 gap-0.5" role="img" :aria-label="parts.map((p) => `${t(`timing.${p.key}`)} ${formatMs(p.ms)}`).join(', ')">
      <div v-for="p in parts" :key="p.key" class="h-full rounded-[3px] transition-[width] duration-500" :style="{ width: `${Math.max(p.pct, 1.5)}%`, background: p.color }"
        :title="p.detail || `${t(`timing.${p.key}`)} ${formatMs(p.ms)}`" />
    </div>
    <div class="flex flex-wrap gap-x-3.5 gap-y-1">
      <span v-for="p in parts" :key="p.key" class="tabular flex items-center gap-1.5 text-[11px] text-fg-2" :title="p.detail">
        <span class="size-2 rounded-full" :style="{ background: p.color }" />{{ t(`timing.${p.key}`) }} <span class="text-fg-3">{{ formatMs(p.ms) }}</span>
      </span>
    </div>
  </div>
</template>
