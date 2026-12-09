<script setup lang="ts">
import { Braces, Code2, Copy, FileCode, FileDown, FileJson, FileSpreadsheet, ImageDown, Table2, Type } from '@lucide/vue'
import { TabsContent } from 'reka-ui'
import { computed, nextTick, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useExport } from '@/composables/useExport'
import { useModeOption } from '@/composables/useModeOption'
import { useRun } from '@/composables/useRun'
import { json } from '@/lib/download'
import { formatPercent } from '@/lib/format'
import { svgPoints } from '@/lib/geometry'
import { renderAnnotated } from '@/lib/render'
import { sanitizeTable, tableGrid, toCsv, toTsv } from '@/lib/table'
import ApiPanel from '@/components/workbench/ApiPanel.vue'
import ExportMenu from '@/components/workbench/ExportMenu.vue'
import JsonPanel from '@/components/workbench/JsonPanel.vue'
import ModelPicker from '@/components/workbench/ModelPicker.vue'
import TimingBar from '@/components/workbench/TimingBar.vue'
import WorkbenchLayout from '@/components/workbench/WorkbenchLayout.vue'
import Button from '@/components/ui/Button.vue'
import CodeBlock from '@/components/ui/CodeBlock.vue'
import CopyButton from '@/components/ui/CopyButton.vue'
import Tabs from '@/components/ui/Tabs.vue'

const { t } = useI18n()
const ex = useExport()
const { input, result, base, fileBase } = useRun('table')
const model = useModeOption('table', 'model')

const tab = ref<'table' | 'text' | 'html' | 'json' | 'api'>('table')
const hovered = ref<number | null>(null)
const tableEl = ref<HTMLElement>()

const html = computed(() => (result.value ? sanitizeTable(result.value.html) : ''))
const grid = computed(() => (result.value ? tableGrid(result.value.html) : []))
const shape = computed(() => ({ rows: grid.value.length, cols: grid.value[0]?.length ?? 0 }))
const prettyHtml = computed(() => html.value.replace(/<tr>/g, '\n  <tr>').replace(/<\/table>/, '\n</table>'))

// link the rendered <td>s (document order = cells order) with the boxes on the image
function tds(): HTMLElement[] {
  return [...(tableEl.value?.querySelectorAll<HTMLElement>('td') ?? [])]
}
function onTableOver(e: MouseEvent) {
  const td = (e.target as HTMLElement).closest('td')
  hovered.value = td ? tds().indexOf(td) : null
}
watch(hovered, (i) => tds().forEach((td, k) => (td.dataset.hover = String(k === i))))
watch(html, async () => {
  await nextTick()
  hovered.value = null
})

function annotated() {
  const r = result.value!
  return renderAnnotated(base.value!.bitmap, r.page.width, r.page.height, r.cells.map((c) => ({ polygon: c.polygon, color: '#10b981', fillAlpha: 0.06 })))
}

const exportGroups = computed(() => {
  const r = result.value
  if (!r) return []
  return [
    { label: t('export.spreadsheet'), items: [
      { label: t('table.copyTsv'), icon: Copy, hint: 'Excel', action: () => ex.copy(toTsv(grid.value), t('table.tsv')) },
      { label: t('export.csv'), icon: FileSpreadsheet, action: () => ex.text(toCsv(grid.value), `${fileBase.value}.csv`, 'text/csv;charset=utf-8') },
    ] },
    { label: t('export.data'), items: [
      { label: t('table.copyHtml'), icon: FileCode, action: () => ex.copy(html.value, 'HTML') },
      { label: t('export.html'), icon: FileDown, action: () => ex.text(`<!doctype html><meta charset="utf-8">\n${html.value}\n`, `${fileBase.value}.html`, 'text/html;charset=utf-8') },
      { label: t('export.json'), icon: FileJson, action: () => ex.text(json(r), `${fileBase.value}.json`, 'application/json') },
    ] },
    { label: t('export.image'), items: [
      { label: t('export.png'), icon: ImageDown, disabled: !base.value, action: () => ex.png(annotated, `${fileBase.value}-table.png`) },
      ...(ex.canCopyImage ? [{ label: t('export.copyPng'), icon: Copy, disabled: !base.value, action: () => ex.copyPng(annotated) }] : []),
    ] },
  ]
})
</script>

<template>
  <WorkbenchLayout mode="table" :icon="Table2">
    <template #options><ModelPicker v-model="model" /></template>
    <template #actions><ExportMenu v-if="result" :groups="exportGroups" /></template>

    <template #overlay>
      <g v-if="result">
        <polygon v-for="(c, i) in result.cells" :key="i" :points="svgPoints(c.polygon)" class="pointer-events-auto cursor-pointer transition-[fill-opacity] duration-150"
          :fill="hovered === i ? 'var(--color-accent)' : '#10b981'" :fill-opacity="hovered === i ? 0.25 : 0.05"
          :stroke="hovered === i ? 'var(--color-accent)' : '#10b981'" :stroke-width="hovered === i ? 2.5 : 1.25" vector-effect="non-scaling-stroke"
          @mouseenter="hovered = i" @mouseleave="hovered = null" @click="tab = 'table'" />
      </g>
    </template>

    <template #inspector="{ run: r }">
      <div v-if="result" class="flex min-h-0 flex-1 flex-col">
        <div class="space-y-4 border-b border-line p-4">
          <div class="grid grid-cols-3 gap-2">
            <div class="rounded-xl bg-surface-2 px-3 py-2"><p class="text-[11px] text-fg-3">{{ t('table.type') }}</p><p class="text-[15px] font-semibold">{{ t(`table.${result.type}`) }} <span class="tabular text-xs font-normal text-fg-3">{{ formatPercent(result.typeScore, 0) }}</span></p></div>
            <div class="rounded-xl bg-surface-2 px-3 py-2"><p class="text-[11px] text-fg-3">{{ t('table.size') }}</p><p class="tabular text-[15px] font-semibold">{{ shape.rows }} × {{ shape.cols }}</p></div>
            <div class="rounded-xl bg-surface-2 px-3 py-2"><p class="text-[11px] text-fg-3">{{ t('table.structure') }}</p><p class="tabular text-[15px] font-semibold">{{ formatPercent(result.structureScore) }}</p></div>
          </div>
          <TimingBar :timings="result.timings" :round-trip-ms="r.roundTripMs" />
        </div>
        <Tabs v-model="tab" :tabs="[{ value: 'table', label: t('table.tabTable'), icon: Table2 }, { value: 'text', label: t('ocr.tabText'), icon: Type }, { value: 'html', label: 'HTML', icon: FileCode }, { value: 'json', label: 'JSON', icon: Braces }, { value: 'api', label: 'API', icon: Code2 }]"
          class="min-h-0 flex-1">
          <TabsContent value="table" class="flex min-h-0 flex-1 flex-col">
            <div class="flex items-center gap-2 border-b border-line px-4 py-2">
              <Button size="sm" variant="primary" @click="ex.copy(toTsv(grid), t('table.tsv'))"><Copy class="size-3.5" /> {{ t('table.copyForExcel') }}</Button>
              <Button size="sm" @click="ex.text(toCsv(grid), `${fileBase}.csv`, 'text/csv;charset=utf-8')"><FileSpreadsheet class="size-3.5" /> CSV</Button>
            </div>
            <div ref="tableEl" class="result-table min-h-0 flex-1 overflow-auto p-4" @mouseover="onTableOver" @mouseleave="hovered = null" v-html="html" />
          </TabsContent>
          <TabsContent value="text" class="flex min-h-0 flex-1 flex-col gap-3 p-4">
            <div class="flex justify-end"><CopyButton :text="result.text" :label="t('export.copyText')" variant="secondary" /></div>
            <textarea readonly :value="result.text" class="min-h-0 flex-1 resize-none rounded-xl border border-line bg-surface-2/60 p-3.5 text-[13.5px] leading-relaxed outline-none" />
          </TabsContent>
          <TabsContent value="html" class="min-h-0 flex-1 overflow-auto p-4"><CodeBlock :code="prettyHtml" language="xml" wrap /></TabsContent>
          <TabsContent value="json" class="flex min-h-0 flex-1 flex-col"><JsonPanel :value="result" :name="fileBase" /></TabsContent>
          <TabsContent value="api" class="flex min-h-0 flex-1 flex-col"><ApiPanel mode="table" :fields="r.fields" :file-name="input?.name ?? 'table.jpg'" /></TabsContent>
        </Tabs>
      </div>
    </template>
  </WorkbenchLayout>
</template>
