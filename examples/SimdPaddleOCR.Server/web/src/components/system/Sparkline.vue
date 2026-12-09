<script setup lang="ts">
import { computed, ref } from 'vue'

const props = withDefaults(defineProps<{
  points: { t: number; v: number }[]
  format: (v: number) => string
  height?: number
  label: string
}>(), { height: 72 })

const W = 600
const hover = ref<number | null>(null)
const box = ref<SVGSVGElement>()

const range = computed(() => {
  const vs = props.points.map((p) => p.v)
  const min = Math.min(...vs), max = Math.max(...vs)
  const pad = (max - min) * 0.15 || max * 0.05 || 1
  return { min: Math.max(0, min - pad), max: max + pad }
})
const xy = computed(() => {
  const n = props.points.length
  const { min, max } = range.value
  return props.points.map((p, i) => ({
    x: n > 1 ? (i / (n - 1)) * W : W,
    y: 4 + (1 - (p.v - min) / (max - min || 1)) * (props.height - 8),
    ...p,
  }))
})
const line = computed(() => xy.value.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '))
const area = computed(() => (xy.value.length ? `${line.value} L${W},${props.height} L${xy.value[0]!.x},${props.height} Z` : ''))
const active = computed(() => (hover.value === null ? xy.value[xy.value.length - 1] : xy.value[hover.value]))

function move(e: PointerEvent) {
  const r = box.value!.getBoundingClientRect()
  const x = ((e.clientX - r.left) / r.width) * W
  let best = 0
  xy.value.forEach((p, i) => Math.abs(p.x - x) < Math.abs(xy.value[best]!.x - x) && (best = i))
  hover.value = best
}
</script>

<template>
  <div class="relative">
    <svg ref="box" :viewBox="`0 0 ${W} ${height}`" preserveAspectRatio="none" class="block w-full overflow-visible" :style="{ height: `${height}px` }"
      role="img" :aria-label="label" @pointermove="move" @pointerleave="hover = null">
      <defs>
        <linearGradient :id="`spark-${label}`" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="var(--series-1)" stop-opacity="0.22" />
          <stop offset="1" stop-color="var(--series-1)" stop-opacity="0" />
        </linearGradient>
      </defs>
      <line v-for="f in [0.5]" :key="f" x1="0" :x2="W" :y1="height * f" :y2="height * f" stroke="var(--line)" stroke-dasharray="3 4" vector-effect="non-scaling-stroke" />
      <path v-if="area" :d="area" :fill="`url(#spark-${label})`" />
      <path v-if="line" :d="line" fill="none" stroke="var(--series-1)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke" />
      <line v-if="hover !== null && active" :x1="active.x" :x2="active.x" y1="0" :y2="height" stroke="var(--fg-3)" stroke-width="1" vector-effect="non-scaling-stroke" />
      <!-- 2px surface ring on the marker -->
      <circle v-if="active" :cx="active.x" :cy="active.y" r="4" fill="var(--series-1)" stroke="var(--surface)" stroke-width="2" vector-effect="non-scaling-stroke" />
    </svg>
    <div v-if="hover !== null && active" class="pointer-events-none absolute -top-9 z-10 -translate-x-1/2 rounded-lg border border-line bg-surface px-2 py-1 text-[11px] whitespace-nowrap shadow-pop"
      :style="{ left: `${(active.x / W) * 100}%` }">
      <span class="tabular font-semibold text-fg">{{ format(active.v) }}</span>
      <span class="ml-1.5 text-fg-3">{{ new Date(active.t).toLocaleTimeString() }}</span>
    </div>
  </div>
</template>
