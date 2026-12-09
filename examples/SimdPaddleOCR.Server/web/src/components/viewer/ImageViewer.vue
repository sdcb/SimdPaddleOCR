<script setup lang="ts">
import { Maximize, Minus, Plus } from '@lucide/vue'
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { fitView, zoomAt, type View } from '@/lib/geometry'
import Tip from '../ui/Tip.vue'

const props = defineProps<{
  source: CanvasImageSource | null
  /** size of the coordinate space the overlay uses; the source is drawn to fill it */
  width: number
  height: number
  /** drawn left of the split handle (before / after) */
  compare?: CanvasImageSource | null
  scanning?: boolean
}>()

const { t } = useI18n()
const box = ref<HTMLDivElement>()
const canvas = ref<HTMLCanvasElement>()
const size = ref({ w: 0, h: 0 })
const view = shallowRef<View>({ scale: 1, x: 0, y: 0 })
/** follow resizes and new images until the user zooms or pans */
const fitted = ref(true)
const split = ref(0.5)
const panning = ref(false)

const percent = computed(() => `${Math.round(view.value.scale * 100)}%`)
const transform = computed(() => `translate(${view.value.x} ${view.value.y}) scale(${view.value.scale})`)
const imageRect = computed(() => ({
  left: view.value.x, top: view.value.y, width: props.width * view.value.scale, height: props.height * view.value.scale,
}))

function fit() {
  if (!props.width || !size.value.w) return
  view.value = fitView(props.width, props.height, size.value.w, size.value.h, size.value.w < 500 ? 12 : 28)
  fitted.value = true
}

function setView(v: View) {
  view.value = v
  fitted.value = false
}

function zoomBy(factor: number, sx = size.value.w / 2, sy = size.value.h / 2) {
  setView(zoomAt(view.value, factor, sx, sy))
}

function actualSize(sx = size.value.w / 2, sy = size.value.h / 2) {
  zoomBy(1 / view.value.scale, sx, sy)
}

let frame = 0
function draw() {
  cancelAnimationFrame(frame)
  frame = requestAnimationFrame(() => {
    const c = canvas.value
    if (!c) return
    const dpr = window.devicePixelRatio || 1
    const w = Math.round(size.value.w * dpr), h = Math.round(size.value.h * dpr)
    if (c.width !== w || c.height !== h) {
      c.width = w
      c.height = h
    }
    const ctx = c.getContext('2d')!
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(0, 0, w, h)
    if (!props.source) return
    const { scale, x, y } = view.value
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, dpr * x, dpr * y)
    ctx.imageSmoothingEnabled = scale < 3
    ctx.imageSmoothingQuality = 'high'
    ctx.shadowColor = 'rgba(0,0,0,0.18)'
    ctx.shadowBlur = 24 / scale
    ctx.shadowOffsetY = 4 / scale
    ctx.fillStyle = '#fff'
    ctx.fillRect(0, 0, props.width, props.height)
    ctx.shadowColor = 'transparent'
    ctx.drawImage(props.source, 0, 0, props.width, props.height)
    if (props.compare) {
      // the "before" image left of the handle
      const sx = (split.value * size.value.w - x) / scale
      ctx.save()
      ctx.beginPath()
      ctx.rect(0, 0, Math.max(0, Math.min(props.width, sx)), props.height)
      ctx.clip()
      ctx.drawImage(props.compare, 0, 0, props.width, props.height)
      ctx.restore()
    }
  })
}

watch([view, () => props.source, () => props.compare, split, size], draw)
watch(() => [props.width, props.height], () => fit())

let observer: ResizeObserver | undefined
onMounted(() => {
  observer = new ResizeObserver(([e]) => {
    size.value = { w: e!.contentRect.width, h: e!.contentRect.height }
    if (fitted.value) fit()
  })
  observer.observe(box.value!)
  window.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  observer?.disconnect()
  cancelAnimationFrame(frame)
  window.removeEventListener('keydown', onKey)
})

function local(e: { clientX: number; clientY: number }) {
  const r = box.value!.getBoundingClientRect()
  return { x: e.clientX - r.left, y: e.clientY - r.top }
}

function onWheel(e: WheelEvent) {
  e.preventDefault()
  const p = local(e)
  if (e.ctrlKey || e.metaKey || Math.abs(e.deltaY) >= 40 || e.deltaMode !== 0 || !e.deltaX) {
    // mouse wheel, or a trackpad pinch (ctrlKey)
    const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY
    zoomBy(Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.0016)), p.x, p.y)
  } else {
    setView({ ...view.value, x: view.value.x - e.deltaX, y: view.value.y - e.deltaY })
  }
}

// pointer: one pointer pans (after a small threshold, so clicks on overlay shapes still work), two pinch
const pointers = new Map<number, { x: number; y: number }>()
let drag: { x: number; y: number; view: View; moved: boolean } | null = null
let pinch: { d: number; view: View; mid: { x: number; y: number } } | null = null
let dragSplit = false
let suppressClick = false

function onDown(e: PointerEvent) {
  if (e.button !== 0 && e.pointerType === 'mouse') return
  if ((e.target as HTMLElement).closest('[data-viewer-ui]')) return
  pointers.set(e.pointerId, local(e))
  if (pointers.size === 1) drag = { ...local(e), view: view.value, moved: false }
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()] as [{ x: number; y: number }, { x: number; y: number }]
    pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), view: view.value, mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 } }
    drag = null
  }
}

function onMove(e: PointerEvent) {
  if (dragSplit) {
    split.value = Math.min(1, Math.max(0, local(e).x / size.value.w))
    return
  }
  if (!pointers.has(e.pointerId)) return
  pointers.set(e.pointerId, local(e))
  if (pinch && pointers.size === 2) {
    const [a, b] = [...pointers.values()] as [{ x: number; y: number }, { x: number; y: number }]
    const d = Math.hypot(a.x - b.x, a.y - b.y)
    const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }
    const zoomed = zoomAt(pinch.view, d / pinch.d, pinch.mid.x, pinch.mid.y)
    setView({ ...zoomed, x: zoomed.x + mid.x - pinch.mid.x, y: zoomed.y + mid.y - pinch.mid.y })
    return
  }
  if (!drag) return
  const p = local(e)
  const dx = p.x - drag.x, dy = p.y - drag.y
  if (!drag.moved && Math.hypot(dx, dy) < 4) return
  if (!drag.moved) {
    drag.moved = true
    panning.value = true
    box.value!.setPointerCapture(e.pointerId)
  }
  setView({ ...drag.view, x: drag.view.x + dx, y: drag.view.y + dy })
}

function onUp(e: PointerEvent) {
  if (dragSplit) {
    dragSplit = false
    return
  }
  suppressClick = !!drag?.moved || !!pinch
  pointers.delete(e.pointerId)
  if (pointers.size < 2) pinch = null
  if (pointers.size === 0) {
    drag = null
    panning.value = false
  }
}

function onClickCapture(e: MouseEvent) {
  if (suppressClick) {
    e.stopPropagation()
    e.preventDefault()
    suppressClick = false
  }
}

function onDblClick(e: MouseEvent) {
  if ((e.target as HTMLElement).closest('[data-viewer-ui]')) return
  const p = local(e)
  if (fitted.value || view.value.scale < 0.99) actualSize(p.x, p.y)
  else fit()
}

function onKey(e: KeyboardEvent) {
  const el = e.target as HTMLElement
  if (el.closest('input, textarea, select, [contenteditable="true"], [role="dialog"]') || e.ctrlKey || e.metaKey || e.altKey) return
  if (e.key === '0') fit()
  else if (e.key === '1') actualSize()
  else if (e.key === '+' || e.key === '=') zoomBy(1.25)
  else if (e.key === '-' || e.key === '_') zoomBy(0.8)
  else return
  e.preventDefault()
}

function startSplit(e: PointerEvent) {
  dragSplit = true
  box.value!.setPointerCapture(e.pointerId)
}

defineExpose({ fit, zoomBy, actualSize, view })
</script>

<template>
  <div ref="box" class="dot-grid relative size-full touch-none overflow-hidden bg-viewer select-none" :class="panning ? 'cursor-grabbing' : 'cursor-grab'"
    @wheel="onWheel" @pointerdown="onDown" @pointermove="onMove" @pointerup="onUp" @pointercancel="onUp" @click.capture="onClickCapture" @dblclick="onDblClick">
    <canvas ref="canvas" class="absolute inset-0 size-full" />
    <svg v-if="source" class="pointer-events-none absolute inset-0 size-full overflow-visible">
      <g :transform="transform">
        <slot name="overlay" :scale="view.scale" />
      </g>
    </svg>

    <!-- scanning while a request runs -->
    <div v-if="scanning && source" class="pointer-events-none absolute overflow-hidden" :style="{ left: `${imageRect.left}px`, top: `${imageRect.top}px`, width: `${imageRect.width}px`, height: `${imageRect.height}px` }">
      <div class="absolute inset-0 bg-accent/5" />
      <div class="absolute inset-x-0 h-24 -translate-y-full animate-scan bg-gradient-to-b from-transparent via-accent-3/25 to-accent-3/60">
        <div class="absolute inset-x-0 bottom-0 h-px bg-accent-3 shadow-[0_0_12px_2px_var(--color-accent-3)]" />
      </div>
    </div>

    <!-- compare handle -->
    <div v-if="compare && source" data-viewer-ui class="absolute inset-y-0 z-10 w-0" :style="{ left: `${split * 100}%` }">
      <div class="absolute inset-y-0 -left-px w-0.5 bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.15)]" />
      <button type="button" :aria-label="t('viewer.compare')" class="absolute top-1/2 -left-4 flex size-8 -translate-y-1/2 cursor-ew-resize items-center justify-center rounded-full bg-white text-neutral-700 shadow-pop"
        @pointerdown.stop="startSplit">
        <svg viewBox="0 0 24 24" class="size-4" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m9 6-6 6 6 6M15 6l6 6-6 6" /></svg>
      </button>
      <span class="absolute top-14 right-3 rounded-md bg-black/55 px-1.5 py-0.5 text-[11px] font-medium whitespace-nowrap text-white backdrop-blur">{{ t('viewer.before') }}</span>
      <span class="absolute top-14 left-3 rounded-md bg-black/55 px-1.5 py-0.5 text-[11px] font-medium whitespace-nowrap text-white backdrop-blur">{{ t('viewer.after') }}</span>
    </div>

    <slot name="hud" />

    <div v-if="source" data-viewer-ui class="glass absolute right-3 bottom-3 flex items-center gap-0.5 rounded-xl border border-line p-1 shadow-card">
      <Tip :text="t('viewer.zoomOut')" kbd="-"><button type="button" class="flex size-7 items-center justify-center rounded-lg text-fg-2 hover:bg-surface-2 hover:text-fg" :aria-label="t('viewer.zoomOut')" @click="zoomBy(0.8)"><Minus class="size-3.5" /></button></Tip>
      <Tip :text="t('viewer.actualSize')" kbd="1"><button type="button" class="tabular h-7 w-13 rounded-lg text-xs font-medium text-fg-2 hover:bg-surface-2 hover:text-fg" @click="actualSize()">{{ percent }}</button></Tip>
      <Tip :text="t('viewer.zoomIn')" kbd="+"><button type="button" class="flex size-7 items-center justify-center rounded-lg text-fg-2 hover:bg-surface-2 hover:text-fg" :aria-label="t('viewer.zoomIn')" @click="zoomBy(1.25)"><Plus class="size-3.5" /></button></Tip>
      <div class="mx-0.5 h-4 w-px bg-line" />
      <Tip :text="t('viewer.fit')" kbd="0"><button type="button" class="flex size-7 items-center justify-center rounded-lg text-fg-2 hover:bg-surface-2 hover:text-fg" :aria-label="t('viewer.fit')" @click="fit()"><Maximize class="size-3.5" /></button></Tip>
    </div>
  </div>
</template>
