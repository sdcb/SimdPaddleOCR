<script setup lang="ts">
import { Braces, Code2, Copy, FileDown, FileJson, ImageDown, List, Search, SlidersHorizontal, ScanText, Type } from '@lucide/vue'
import { PopoverContent, PopoverPortal, PopoverRoot, PopoverTrigger, TabsContent } from 'reka-ui'
import { computed, nextTick, ref, shallowRef, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { OcrLine } from '@/api/types'
import { useExport } from '@/composables/useExport'
import { useModeOption } from '@/composables/useModeOption'
import { useRun } from '@/composables/useRun'
import { json } from '@/lib/download'
import { formatPercent, tier } from '@/lib/format'
import { svgPoints } from '@/lib/geometry'
import { renderCharacterOverlay, renderTextOverlay } from '@/lib/overlay'
import { CONFIDENCE } from '@/lib/palette'
import { renderAnnotated } from '@/lib/render'
import { useServer } from '@/stores/server'
import ApiPanel from '@/components/workbench/ApiPanel.vue'
import ExportMenu from '@/components/workbench/ExportMenu.vue'
import JsonPanel from '@/components/workbench/JsonPanel.vue'
import ModelPicker from '@/components/workbench/ModelPicker.vue'
import TimingBar from '@/components/workbench/TimingBar.vue'
import WorkbenchLayout from '@/components/workbench/WorkbenchLayout.vue'
import Badge from '@/components/ui/Badge.vue'
import CopyButton from '@/components/ui/CopyButton.vue'
import LanguagePicker from '@/components/ui/LanguagePicker.vue'
import Segmented from '@/components/ui/Segmented.vue'
import Tabs from '@/components/ui/Tabs.vue'
import Toggle from '@/components/ui/Toggle.vue'

const { t } = useI18n()
const server = useServer()
const ex = useExport()
const { input, result, base, fileBase } = useRun('ocr')

const model = useModeOption('ocr', 'model')
const language = useModeOption('ocr', 'language')
const orientation = useModeOption('ocr', 'orientation')
const unwarp = useModeOption('ocr', 'unwarp')
const characters = useModeOption('ocr', 'characters')
const preset = useModeOption('ocr', 'characterPreset')
const allowed = useModeOption('ocr', 'allowedCharacters')
const blocked = useModeOption('ocr', 'blockedCharacters')
const allowedDraft = ref(allowed.value)
const blockedDraft = ref(blocked.value)
watch(allowed, (v) => (allowedDraft.value = v))
watch(blocked, (v) => (blockedDraft.value = v))
const filterActive = computed(() => !!preset.value || !!allowed.value || !!blocked.value)

type Display = 'boxes' | 'text' | 'chars'
const display = ref<Display>('boxes')
const displayOptions = computed(() => [
  { value: 'boxes' as Display, label: t('ocr.boxes') },
  { value: 'text' as Display, label: t('ocr.textOverlay') },
  ...(hasChars.value ? [{ value: 'chars' as Display, label: t('ocr.charBoxes') }] : []),
])
const hasChars = computed(() => !!result.value?.lines.some((l) => l.characters?.length))
watch(hasChars, (h) => {
  if (!h && display.value === 'chars') display.value = 'boxes'
})

const tab = ref<'lines' | 'text' | 'json' | 'api'>('lines')
const query = ref('')
const minScore = ref(0)
const hovered = ref<number | null>(null)
const flash = ref<number | null>(null)
const listEl = ref<HTMLElement>()

interface Row { line: OcrLine; index: number; match: boolean; visible: boolean }
const rows = computed<Row[]>(() => {
  const q = query.value.trim().toLowerCase()
  return (result.value?.lines ?? []).map((line, index) => ({
    line, index, match: !!q && line.text.toLowerCase().includes(q), visible: line.score >= minScore.value && (!q || line.text.toLowerCase().includes(q)),
  }))
})
const visibleRows = computed(() => rows.value.filter((r) => r.visible))
const stats = computed(() => {
  const lines = result.value?.lines ?? []
  const chars = lines.reduce((a, l) => a + [...l.text].length, 0)
  const avg = lines.length ? lines.reduce((a, l) => a + l.score, 0) / lines.length : 0
  return { lines: lines.length, chars, avg }
})

// the text overlay is computed once per result
const textCanvas = shallowRef<HTMLCanvasElement | null>(null)
watch([display, result, base], () => {
  textCanvas.value = null
  const img = base.value, r = result.value
  if (!img || !r || display.value === 'boxes') return
  const lines = r.lines.map((l) => ({ text: l.text, polygon: l.polygon, characters: l.characters }))
  textCanvas.value = display.value === 'text'
    ? renderTextOverlay(img.bitmap, r.page.width, r.page.height, lines)
    : renderCharacterOverlay(img.bitmap, r.page.width, r.page.height, lines)
}, { immediate: true })

function color(score: number) {
  return CONFIDENCE[tier(score)]
}

async function focusLine(i: number) {
  tab.value = 'lines'
  flash.value = i
  await nextTick()
  listEl.value?.querySelector(`[data-line="${i}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  setTimeout(() => flash.value === i && (flash.value = null), 1200)
}

function annotated() {
  const r = result.value!, img = base.value!
  if (textCanvas.value) return textCanvas.value
  return renderAnnotated(img.bitmap, r.page.width, r.page.height, r.lines.map((l) => ({ polygon: l.polygon, color: color(l.score), fillAlpha: 0.08 })))
}

const exportGroups = computed(() => {
  const r = result.value
  if (!r) return []
  return [
    { label: t('export.data'), items: [
      { label: t('export.txt'), icon: FileDown, action: () => ex.text(r.text + '\n', `${fileBase.value}.txt`) },
      { label: t('export.json'), icon: FileJson, action: () => ex.text(json(r), `${fileBase.value}.json`, 'application/json') },
      { label: t('export.copyText'), icon: Copy, action: () => ex.copy(r.text) },
    ] },
    { label: t('export.image'), items: [
      { label: t('export.png'), icon: ImageDown, disabled: !base.value, action: () => ex.png(annotated, `${fileBase.value}-ocr.png`) },
      ...(ex.canCopyImage ? [{ label: t('export.copyPng'), icon: Copy, disabled: !base.value, action: () => ex.copyPng(annotated) }] : []),
    ] },
  ]
})
</script>

<template>
  <WorkbenchLayout mode="ocr" :icon="ScanText" :source="textCanvas">
    <template #options>
      <ModelPicker v-model="model" />
      <LanguagePicker v-if="server.models" v-model="language" :languages="server.models.languages" />
      <Toggle v-model="orientation" :label="t('options.orientation')" :hint="t('options.orientationHint')" />
      <Toggle v-model="unwarp" :label="t('options.unwarp')" :hint="t('options.unwarpHint')" />
      <Toggle v-model="characters" :label="t('options.characters')" :hint="t('options.charactersHint')" />
      <PopoverRoot>
        <PopoverTrigger :class="['inline-flex h-7 items-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium hover:bg-surface-2', filterActive ? 'bg-accent-soft text-accent' : 'text-fg-2']">
          <SlidersHorizontal class="size-3.5" /> {{ t('options.characterFilter') }}
        </PopoverTrigger>
        <PopoverPortal>
          <PopoverContent align="start" :side-offset="6" class="z-50 w-80 space-y-4 rounded-xl border border-line bg-surface p-4 shadow-pop data-[state=open]:animate-fade-in">
            <div>
              <p class="mb-2 text-xs font-medium text-fg-3">{{ t('options.preset') }}</p>
              <Segmented v-model="preset" size="sm" :options="[{ value: '', label: t('options.presetNone') }, { value: 'digits', label: t('options.presetDigits') }, { value: 'ascii', label: t('options.presetAscii') }]" />
            </div>
            <label class="block" :class="preset && 'pointer-events-none opacity-40'">
              <span class="mb-1.5 block text-xs font-medium text-fg-3">{{ t('options.allowed') }}</span>
              <input v-model="allowedDraft" class="h-8 w-full rounded-lg border border-line bg-surface-2 px-2.5 font-mono text-[13px] outline-none focus:border-accent" :placeholder="t('options.allowedPlaceholder')"
                @change="allowed = allowedDraft" @keydown.enter="allowed = allowedDraft" />
            </label>
            <label class="block" :class="preset && 'pointer-events-none opacity-40'">
              <span class="mb-1.5 block text-xs font-medium text-fg-3">{{ t('options.blocked') }}</span>
              <input v-model="blockedDraft" class="h-8 w-full rounded-lg border border-line bg-surface-2 px-2.5 font-mono text-[13px] outline-none focus:border-accent" :placeholder="t('options.blockedPlaceholder')"
                @change="blocked = blockedDraft" @keydown.enter="blocked = blockedDraft" />
            </label>
            <p class="text-[11px] leading-relaxed text-fg-3">{{ t('options.filterHint') }}</p>
          </PopoverContent>
        </PopoverPortal>
      </PopoverRoot>
    </template>

    <template #actions><ExportMenu v-if="result" :groups="exportGroups" /></template>

    <template #toolbar>
      <div v-if="result" class="glass rounded-xl border border-line p-0.5 shadow-card"><Segmented v-model="display" size="sm" :options="displayOptions" /></div>
    </template>

    <template #overlay>
      <g v-if="result && display === 'boxes'">
        <polygon v-for="r in rows" v-show="r.visible || r.match" :key="r.index" :points="svgPoints(r.line.polygon)"
          :fill="r.match ? '#facc15' : hovered === r.index || flash === r.index ? 'var(--color-accent)' : color(r.line.score)"
          :fill-opacity="r.match ? 0.35 : hovered === r.index || flash === r.index ? 0.22 : 0.07"
          :stroke="hovered === r.index || flash === r.index ? 'var(--color-accent)' : r.match ? '#eab308' : color(r.line.score)"
          :stroke-width="hovered === r.index ? 2.5 : 1.5" vector-effect="non-scaling-stroke" stroke-linejoin="round"
          class="pointer-events-auto cursor-pointer transition-[fill-opacity] duration-150"
          @mouseenter="hovered = r.index" @mouseleave="hovered = null" @click="focusLine(r.index)" />
      </g>
      <g v-if="result && display === 'chars'">
        <template v-for="r in rows" :key="r.index">
          <polygon v-for="(c, ci) in r.line.characters ?? []" :key="ci" :points="svgPoints(c.polygon)" fill="none" stroke="#f43f5e" :stroke-opacity="0.85" stroke-width="1" vector-effect="non-scaling-stroke" />
        </template>
      </g>
      <g v-if="result && hovered !== null && display !== 'boxes'">
        <polygon :points="svgPoints(result.lines[hovered]!.polygon)" fill="none" stroke="var(--color-accent)" stroke-width="2.5" vector-effect="non-scaling-stroke" />
      </g>
    </template>

    <template #inspector="{ run: r }">
      <div v-if="result" class="flex min-h-0 flex-1 flex-col">
        <div class="space-y-4 border-b border-line p-4">
          <div class="grid grid-cols-3 gap-2">
            <div class="rounded-xl bg-surface-2 px-3 py-2"><p class="text-[11px] text-fg-3">{{ t('ocr.lines') }}</p><p class="tabular text-lg font-semibold">{{ stats.lines }}</p></div>
            <div class="rounded-xl bg-surface-2 px-3 py-2"><p class="text-[11px] text-fg-3">{{ t('ocr.characters') }}</p><p class="tabular text-lg font-semibold">{{ stats.chars }}</p></div>
            <div class="rounded-xl bg-surface-2 px-3 py-2"><p class="text-[11px] text-fg-3">{{ t('ocr.avgConfidence') }}</p><p class="tabular text-lg font-semibold">{{ formatPercent(stats.avg) }}</p></div>
          </div>
          <TimingBar :timings="result.timings" :round-trip-ms="r.roundTripMs" />
          <div v-if="result.page.orientation || result.page.unwarped" class="flex flex-wrap gap-1.5">
            <Badge v-if="result.page.orientation" tone="accent">{{ t('ocr.rotated', { degrees: result.page.orientation.degrees }) }}</Badge>
            <Badge v-if="result.page.unwarped" tone="accent">{{ t('ocr.unwarped') }}</Badge>
          </div>
        </div>

        <Tabs v-model="tab" :tabs="[{ value: 'lines', label: t('ocr.tabLines'), icon: List, count: stats.lines }, { value: 'text', label: t('ocr.tabText'), icon: Type }, { value: 'json', label: 'JSON', icon: Braces }, { value: 'api', label: 'API', icon: Code2 }]"
          class="min-h-0 flex-1">
          <TabsContent value="lines" class="flex min-h-0 flex-1 flex-col">
            <div class="flex items-center gap-3 border-b border-line px-4 py-2.5">
              <div class="flex h-8 flex-1 items-center gap-2 rounded-lg border border-line bg-surface-2 px-2.5 focus-within:border-accent">
                <Search class="size-3.5 text-fg-3" />
                <input v-model="query" :placeholder="t('ocr.search')" class="w-full bg-transparent text-[13px] outline-none placeholder:text-fg-3" />
              </div>
              <label class="flex items-center gap-2 text-[11px] text-fg-3" :title="t('ocr.minConfidence')">
                <input v-model.number="minScore" type="range" min="0" max="0.99" step="0.01" class="w-20 accent-[var(--color-accent)]" :aria-label="t('ocr.minConfidence')" />
                <span class="tabular w-8">≥{{ Math.round(minScore * 100) }}</span>
              </label>
            </div>
            <ol ref="listEl" class="min-h-0 flex-1 overflow-auto p-2">
              <li v-for="row in visibleRows" :key="row.index" :data-line="row.index">
                <button type="button" :class="['group flex w-full items-start gap-3 rounded-xl px-2.5 py-2 text-left transition-colors', hovered === row.index || flash === row.index ? 'bg-accent-soft' : 'hover:bg-surface-2']"
                  :title="t('ocr.clickToCopy')" @mouseenter="hovered = row.index" @mouseleave="hovered = null" @click="ex.copy(row.line.text, t('ocr.line'))">
                  <span class="tabular mt-0.5 w-6 shrink-0 text-right font-mono text-[11px] text-fg-3">{{ row.index + 1 }}</span>
                  <span class="min-w-0 flex-1 text-[13.5px] leading-relaxed break-words">
                    <template v-if="row.line.text">{{ row.line.text }}</template>
                    <span v-else class="text-fg-3 italic">{{ t('ocr.empty') }}</span>
                  </span>
                  <span class="tabular mt-0.5 flex shrink-0 items-center gap-1.5 text-[11px] text-fg-3">
                    <span v-if="row.line.angle === 180" class="rounded bg-surface-3 px-1">180°</span>
                    <span class="size-1.5 rounded-full" :style="{ background: color(row.line.score) }" />{{ formatPercent(row.line.score, 0) }}
                  </span>
                </button>
              </li>
              <li v-if="!visibleRows.length" class="px-4 py-10 text-center text-[13px] text-fg-3">{{ stats.lines ? t('common.noMatches') : t('ocr.noText') }}</li>
            </ol>
          </TabsContent>
          <TabsContent value="text" class="flex min-h-0 flex-1 flex-col gap-3 p-4">
            <div class="flex justify-end"><CopyButton :text="result.text" :label="t('export.copyText')" variant="secondary" /></div>
            <textarea readonly :value="result.text" class="min-h-0 flex-1 resize-none rounded-xl border border-line bg-surface-2/60 p-3.5 text-[13.5px] leading-relaxed outline-none" />
          </TabsContent>
          <TabsContent value="json" class="flex min-h-0 flex-1 flex-col"><JsonPanel :value="result" :name="fileBase" /></TabsContent>
          <TabsContent value="api" class="flex min-h-0 flex-1 flex-col"><ApiPanel mode="ocr" :fields="r.fields" :file-name="input?.name ?? 'image.jpg'" /></TabsContent>
        </Tabs>
      </div>
    </template>
  </WorkbenchLayout>
</template>
