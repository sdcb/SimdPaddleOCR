<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { postImage } from '@/api/client'
import type { LayoutResponse } from '@/api/types'
import { formatMs } from '@/lib/format'
import { svgPoints } from '@/lib/geometry'
import { textWidth } from '@/lib/measure'
import { labelColor } from '@/lib/palette'
import { sampleUrl } from '@/lib/samples'

const { t, te } = useI18n()
const SAMPLE = 'layout.jpg'
// once per page load: navigating back to home replays it without another request
let cached: Promise<LayoutResponse | null> | undefined

const result = ref<LayoutResponse | null>(null)
const failed = ref(false)
const ready = ref(false)

const regions = computed(() => {
  const r = result.value
  if (!r) return []
  const ordered = [...r.regions].sort((a, b) => (a.order ?? 999) - (b.order ?? 999))
  return ordered.map((g, i) => ({ ...g, delay: 250 + i * 90, color: labelColor(g.label) }))
})
const labelOf = (l: string) => (te(`labels.${l}`) ? t(`labels.${l}`) : l)
const FONT = '600 15px "Inter Variable", "PingFang SC", "Microsoft YaHei UI", sans-serif'
const tagWidth = (g: { label: string; order?: number | null }) =>
  16 + textWidth(labelOf(g.label), FONT) + (g.order != null ? 8 + textWidth(String(g.order), FONT) : 0)

onMounted(async () => {
  cached ??= (async () => {
    try {
      const blob = await (await fetch(sampleUrl(SAMPLE))).blob()
      return (await postImage<LayoutResponse>('/api/v1/layout', blob, SAMPLE, {})).data
    } catch {
      return null
    }
  })()
  const r = await cached
  // let the scan run at least once before the reveal
  setTimeout(() => {
    result.value = r
    failed.value = !r
    ready.value = true
  }, 900)
})
</script>

<template>
  <div class="relative">
    <div class="absolute -inset-6 rounded-[2rem] bg-gradient-to-br from-accent/25 via-accent-2/15 to-accent-3/25 blur-2xl" />
    <figure class="relative overflow-hidden rounded-2xl border border-white/40 bg-white shadow-[0_30px_80px_-20px_rgb(30_27_75/0.45)] ring-1 ring-black/5 dark:border-white/10">
      <div class="flex h-8 items-center gap-1.5 border-b border-black/5 bg-neutral-50 px-3">
        <span class="size-2.5 rounded-full bg-[#ff5f57]" /><span class="size-2.5 rounded-full bg-[#febc2e]" /><span class="size-2.5 rounded-full bg-[#28c840]" />
        <span class="ml-2 font-mono text-[10.5px] text-neutral-500">POST /api/v1/layout</span>
        <span class="flex-1" />
        <span v-if="result" class="tabular font-mono text-[10.5px] text-emerald-600">200 · {{ formatMs(result.timings.totalMs) }}</span>
      </div>
      <div class="relative">
        <img :src="sampleUrl(SAMPLE)" alt="" class="block w-full" width="865" height="1123" />
        <svg v-if="result" class="absolute inset-0 size-full" :viewBox="`0 0 ${result.page.width} ${result.page.height}`" preserveAspectRatio="none">
          <g v-for="(g, i) in regions" :key="i" class="hero-region" :style="{ animationDelay: `${g.delay}ms` }">
            <polygon :points="svgPoints(g.polygon)" :fill="g.color" fill-opacity="0.12" :stroke="g.color" stroke-width="2.5" stroke-linejoin="round" />
            <g :transform="`translate(${g.bbox[0]} ${Math.max(0, g.bbox[1]! - 26)})`">
              <rect :width="tagWidth(g)" height="24" rx="6" :fill="g.color" />
              <text x="8" y="17" fill="#fff" font-size="15" font-weight="600" font-family="Inter Variable, PingFang SC, Microsoft YaHei UI, sans-serif"><tspan v-if="g.order != null">{{ g.order }}</tspan><tspan :dx="g.order != null ? 8 : 0">{{ labelOf(g.label) }}</tspan></text>
            </g>
          </g>
        </svg>
        <div v-if="!ready" class="pointer-events-none absolute inset-0 overflow-hidden">
          <div class="absolute inset-x-0 h-32 -translate-y-full animate-scan bg-gradient-to-b from-transparent via-cyan-400/20 to-cyan-400/50">
            <div class="absolute inset-x-0 bottom-0 h-0.5 bg-cyan-400 shadow-[0_0_16px_3px_rgb(34_211_238)]" />
          </div>
        </div>
      </div>
    </figure>
    <p class="relative mt-4 text-center text-xs text-fg-3">
      <template v-if="result">{{ t('home.demoCaption', { n: result.regions.length, ms: formatMs(result.timings.totalMs) }, result.regions.length) }}</template>
      <template v-else-if="failed">{{ t('home.demoOffline') }}</template>
      <template v-else>{{ t('home.demoRunning') }}</template>
    </p>
  </div>
</template>

<style scoped>
.hero-region {
  opacity: 0;
  transform-box: fill-box;
  transform-origin: center;
  animation: region-in 0.55s var(--ease-out-expo) forwards;
}
@keyframes region-in {
  from { opacity: 0; transform: scale(0.96); }
  to { opacity: 1; transform: none; }
}
@media (prefers-reduced-motion: reduce) {
  .hero-region { animation: none; opacity: 1; }
}
</style>
