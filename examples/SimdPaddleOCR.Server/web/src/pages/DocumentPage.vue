<script setup lang="ts">
import { Braces, Code2, Copy, FileDown, FileJson, FileText, ImageDown, LayoutList, ScrollText } from '@lucide/vue'
import { TabsContent } from 'reka-ui'
import { computed, nextTick, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useExport } from '@/composables/useExport'
import { useModeOption } from '@/composables/useModeOption'
import { useRun } from '@/composables/useRun'
import type { DocumentRegion } from '@/api/types'
import { json } from '@/lib/download'
import { centroid, svgPoints } from '@/lib/geometry'
import { renderMarkdown } from '@/lib/markdown'
import { textWidth } from '@/lib/measure'
import { labelColor } from '@/lib/palette'
import { renderAnnotated } from '@/lib/render'
import { useServer } from '@/stores/server'
import ApiPanel from '@/components/workbench/ApiPanel.vue'
import ExportMenu from '@/components/workbench/ExportMenu.vue'
import JsonPanel from '@/components/workbench/JsonPanel.vue'
import ModelPicker from '@/components/workbench/ModelPicker.vue'
import RegionCard from '@/components/workbench/RegionCard.vue'
import TimingBar from '@/components/workbench/TimingBar.vue'
import WorkbenchLayout from '@/components/workbench/WorkbenchLayout.vue'
import Badge from '@/components/ui/Badge.vue'
import CodeBlock from '@/components/ui/CodeBlock.vue'
import CopyButton from '@/components/ui/CopyButton.vue'
import LanguagePicker from '@/components/ui/LanguagePicker.vue'
import Segmented from '@/components/ui/Segmented.vue'
import Tabs from '@/components/ui/Tabs.vue'
import Toggle from '@/components/ui/Toggle.vue'

const { t, te } = useI18n()
const server = useServer()
const ex = useExport()
const { input, result, base, fileBase } = useRun('document')

const model = useModeOption('document', 'model')
const language = useModeOption('document', 'language')
const orientation = useModeOption('document', 'orientation')
const unwarp = useModeOption('document', 'unwarp')
const tables = useModeOption('document', 'tables')
const seals = useModeOption('document', 'seals')

const tab = ref<'regions' | 'markdown' | 'text' | 'json' | 'api'>('regions')
const mdView = ref<'preview' | 'source'>('preview')
const showOrder = ref(true)
const showLabels = ref(true)
const hovered = ref<number | null>(null)
const listEl = ref<HTMLElement>()

const labelOf = (l: string) => (te(`labels.${l}`) ? t(`labels.${l}`) : l)
const labelWidth = (r: DocumentRegion) =>
  12 + textWidth(labelOf(r.label)) + (r.order != null ? 6 + textWidth(String(r.order), '600 11px "JetBrains Mono Variable", monospace') : 0)
const regions = computed(() => result.value?.regions ?? [])
const legend = computed(() => {
  const counts = new Map<string, number>()
  for (const r of regions.value) counts.set(r.label, (counts.get(r.label) ?? 0) + 1)
  return [...counts].map(([label, n]) => ({ label, n, color: labelColor(label) }))
})
const orderPath = computed(() => regions.value.filter((r) => r.order != null).sort((a, b) => a.order! - b.order!).map((r) => centroid(r.polygon)))
const markdownHtml = computed(() => (result.value ? renderMarkdown(result.value.markdown, { image: t('document.phImage'), chart: t('document.phChart'), formula: t('document.phFormula') }) : ''))

async function focusRegion(i: number) {
  tab.value = 'regions'
  hovered.value = i
  await nextTick()
  listEl.value?.querySelector(`[data-region="${i}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
}

function annotated() {
  const r = result.value!
  return renderAnnotated(base.value!.bitmap, r.page.width, r.page.height, r.regions.map((g) => ({
    polygon: g.polygon, color: labelColor(g.label), fillAlpha: 0.1, label: `${g.order ?? '·'} ${labelOf(g.label)}`,
  })))
}

const exportGroups = computed(() => {
  const r = result.value
  if (!r) return []
  return [
    { label: t('export.data'), items: [
      { label: t('export.md'), icon: FileDown, action: () => ex.text(r.markdown, `${fileBase.value}.md`, 'text/markdown;charset=utf-8') },
      { label: t('export.txt'), icon: FileDown, action: () => ex.text(r.text + '\n', `${fileBase.value}.txt`) },
      { label: t('export.json'), icon: FileJson, action: () => ex.text(json(r), `${fileBase.value}.json`, 'application/json') },
      { label: t('export.copyMd'), icon: Copy, action: () => ex.copy(r.markdown, 'Markdown') },
    ] },
    { label: t('export.image'), items: [
      { label: t('export.png'), icon: ImageDown, disabled: !base.value, action: () => ex.png(annotated, `${fileBase.value}-layout.png`) },
      ...(ex.canCopyImage ? [{ label: t('export.copyPng'), icon: Copy, disabled: !base.value, action: () => ex.copyPng(annotated) }] : []),
    ] },
  ]
})
</script>

<template>
  <WorkbenchLayout mode="document" :icon="FileText">
    <template #options>
      <ModelPicker v-model="model" />
      <LanguagePicker v-if="server.models" v-model="language" :languages="server.models.languages" />
      <Toggle v-model="orientation" :label="t('options.orientation')" :hint="t('options.orientationHint')" />
      <Toggle v-model="unwarp" :label="t('options.unwarp')" :hint="t('options.unwarpHint')" />
      <Toggle v-model="tables" :label="t('options.tables')" :hint="t('options.tablesHint')" />
      <Toggle v-model="seals" :label="t('options.seals')" :hint="t('options.sealsHint')" />
    </template>

    <template #actions><ExportMenu v-if="result" :groups="exportGroups" /></template>

    <template #toolbar>
      <div v-if="result" class="glass flex h-8 items-center gap-3 rounded-xl border border-line px-3 shadow-card">
        <Toggle v-model="showOrder" :label="t('document.readingOrder')" />
        <Toggle v-model="showLabels" :label="t('document.labels')" />
      </div>
    </template>

    <template #overlay="{ scale }">
      <g v-if="result">
        <g v-for="(r, i) in regions" :key="i" class="pointer-events-auto cursor-pointer" @mouseenter="hovered = i" @mouseleave="hovered = null" @click="focusRegion(i)">
          <polygon :points="svgPoints(r.polygon)" :fill="labelColor(r.label)" :fill-opacity="hovered === i ? 0.22 : 0.07"
            :stroke="labelColor(r.label)" :stroke-width="hovered === i ? 2.5 : 1.5" vector-effect="non-scaling-stroke" stroke-linejoin="round"
            :stroke-dasharray="r.kind === 'skipped' ? '5 4' : undefined" class="transition-[fill-opacity] duration-150" />
        </g>
        <polyline v-if="showOrder && orderPath.length > 1" :points="svgPoints(orderPath)" fill="none" stroke="var(--color-accent)" stroke-opacity="0.7"
          stroke-width="1.75" vector-effect="non-scaling-stroke" stroke-linejoin="round" class="order-flow" />
        <template v-if="showLabels">
          <g v-for="(r, i) in regions" :key="`l${i}`" :transform="`translate(${r.bbox[0]} ${r.bbox[1]}) scale(${1 / scale})`">
            <rect x="0" y="-19" :width="labelWidth(r)" height="18" rx="4" :fill="labelColor(r.label)" />
            <text x="6" y="-6" fill="#fff" font-size="11" font-weight="600" font-family="Inter Variable, PingFang SC, Microsoft YaHei UI, sans-serif">
              <tspan v-if="r.order != null" font-family="JetBrains Mono Variable, monospace">{{ r.order }}</tspan><tspan :dx="r.order != null ? 6 : 0">{{ labelOf(r.label) }}</tspan>
            </text>
          </g>
        </template>
        <g v-if="showOrder && !showLabels">
          <g v-for="(r, i) in regions.filter((x) => x.order != null)" :key="`o${i}`" :transform="`translate(${centroid(r.polygon)[0]} ${centroid(r.polygon)[1]}) scale(${1 / scale})`">
            <circle r="10" fill="var(--color-accent)" stroke="#fff" stroke-width="2" />
            <text text-anchor="middle" y="4" fill="#fff" font-size="10.5" font-weight="700" font-family="JetBrains Mono Variable, monospace">{{ r.order }}</text>
          </g>
        </g>
      </g>
    </template>

    <template #inspector="{ run: r }">
      <div v-if="result" class="flex min-h-0 flex-1 flex-col">
        <div class="space-y-3.5 border-b border-line p-4">
          <TimingBar :timings="result.timings" :round-trip-ms="r.roundTripMs" />
          <div class="flex flex-wrap gap-1.5">
            <button v-for="l in legend" :key="l.label" type="button" class="inline-flex h-6 items-center gap-1.5 rounded-md bg-surface-2 px-2 text-[11px] font-medium text-fg-2 hover:text-fg"
              @mouseenter="hovered = regions.findIndex((x) => x.label === l.label)" @mouseleave="hovered = null">
              <span class="size-2 rounded-full" :style="{ background: l.color }" />{{ labelOf(l.label) }}<span class="tabular text-fg-3">{{ l.n }}</span>
            </button>
            <Badge v-if="result.page.orientation" tone="accent">{{ t('ocr.rotated', { degrees: result.page.orientation.degrees }) }}</Badge>
            <Badge v-if="result.page.unwarped" tone="accent">{{ t('ocr.unwarped') }}</Badge>
            <Badge v-if="result.layout.correction.kind !== 'none'" tone="warning">{{ t(`document.correction.${result.layout.correction.kind}`) }}</Badge>
          </div>
        </div>
        <Tabs v-model="tab" :tabs="[{ value: 'regions', label: t('document.tabRegions'), icon: LayoutList, count: regions.length }, { value: 'markdown', label: 'Markdown', icon: ScrollText }, { value: 'text', label: t('ocr.tabText'), icon: FileText }, { value: 'json', label: 'JSON', icon: Braces }, { value: 'api', label: 'API', icon: Code2 }]"
          class="min-h-0 flex-1">
          <TabsContent value="regions" class="min-h-0 flex-1 overflow-auto">
            <div ref="listEl" class="space-y-2 p-3">
              <RegionCard v-for="(g, i) in regions" :key="i" :data-region="i" :region="g" :active="hovered === i" @mouseenter="hovered = i" @mouseleave="hovered = null" />
            </div>
          </TabsContent>
          <TabsContent value="markdown" class="flex min-h-0 flex-1 flex-col">
            <div class="flex items-center gap-2 border-b border-line px-4 py-2">
              <Segmented v-model="mdView" size="sm" :options="[{ value: 'preview', label: t('document.preview') }, { value: 'source', label: t('document.source') }]" />
              <div class="flex-1" />
              <CopyButton :text="result.markdown" :label="t('export.copyMd')" variant="secondary" />
            </div>
            <div v-if="mdView === 'preview'" class="prose-doc min-h-0 flex-1 overflow-auto px-5 py-4" v-html="markdownHtml" />
            <div v-else class="min-h-0 flex-1 overflow-auto p-4"><CodeBlock :code="result.markdown" language="markdown" wrap :copy="false" /></div>
          </TabsContent>
          <TabsContent value="text" class="flex min-h-0 flex-1 flex-col gap-3 p-4">
            <div class="flex justify-end"><CopyButton :text="result.text" :label="t('export.copyText')" variant="secondary" /></div>
            <textarea readonly :value="result.text" class="min-h-0 flex-1 resize-none rounded-xl border border-line bg-surface-2/60 p-3.5 text-[13.5px] leading-relaxed outline-none" />
          </TabsContent>
          <TabsContent value="json" class="flex min-h-0 flex-1 flex-col"><JsonPanel :value="result" :name="fileBase" /></TabsContent>
          <TabsContent value="api" class="flex min-h-0 flex-1 flex-col"><ApiPanel mode="document" :fields="r.fields" :file-name="input?.name ?? 'page.jpg'" /></TabsContent>
        </Tabs>
      </div>
    </template>
  </WorkbenchLayout>
</template>
