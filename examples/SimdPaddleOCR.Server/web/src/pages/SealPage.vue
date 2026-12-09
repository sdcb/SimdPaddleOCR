<script setup lang="ts">
import { Braces, Code2, Copy, FileDown, FileJson, ImageDown, List, Stamp } from '@lucide/vue'
import { TabsContent } from 'reka-ui'
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useExport } from '@/composables/useExport'
import { useModeOption } from '@/composables/useModeOption'
import { useRun } from '@/composables/useRun'
import { json } from '@/lib/download'
import { formatPercent, tier } from '@/lib/format'
import { svgPoints } from '@/lib/geometry'
import { CONFIDENCE } from '@/lib/palette'
import { renderAnnotated } from '@/lib/render'
import ApiPanel from '@/components/workbench/ApiPanel.vue'
import ExportMenu from '@/components/workbench/ExportMenu.vue'
import JsonPanel from '@/components/workbench/JsonPanel.vue'
import ModelPicker from '@/components/workbench/ModelPicker.vue'
import TimingBar from '@/components/workbench/TimingBar.vue'
import WorkbenchLayout from '@/components/workbench/WorkbenchLayout.vue'
import CopyButton from '@/components/ui/CopyButton.vue'
import Tabs from '@/components/ui/Tabs.vue'

const { t } = useI18n()
const ex = useExport()
const { input, result, base, fileBase } = useRun('seal')
const model = useModeOption('seal', 'model')
const tab = ref<'lines' | 'json' | 'api'>('lines')
const hovered = ref<number | null>(null)
const SEAL = '#ec4899'

function annotated() {
  const r = result.value!
  return renderAnnotated(base.value!.bitmap, r.page.width, r.page.height, r.lines.map((l) => ({ polygon: l.polygon, color: SEAL, fillAlpha: 0.12 })))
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
      { label: t('export.png'), icon: ImageDown, disabled: !base.value, action: () => ex.png(annotated, `${fileBase.value}-seal.png`) },
      ...(ex.canCopyImage ? [{ label: t('export.copyPng'), icon: Copy, disabled: !base.value, action: () => ex.copyPng(annotated) }] : []),
    ] },
  ]
})
</script>

<template>
  <WorkbenchLayout mode="seal" :icon="Stamp">
    <template #options>
      <ModelPicker v-model="model" />
      <span class="text-xs text-fg-3">{{ t('seal.hint') }}</span>
    </template>
    <template #actions><ExportMenu v-if="result" :groups="exportGroups" /></template>

    <template #overlay>
      <g v-if="result">
        <polygon v-for="(l, i) in result.lines" :key="i" :points="svgPoints(l.polygon)" class="pointer-events-auto cursor-pointer transition-[fill-opacity] duration-150"
          :fill="SEAL" :fill-opacity="hovered === i ? 0.3 : 0.1" :stroke="hovered === i ? 'var(--color-accent)' : SEAL" :stroke-width="hovered === i ? 2.5 : 1.75"
          vector-effect="non-scaling-stroke" stroke-linejoin="round" @mouseenter="hovered = i" @mouseleave="hovered = null" />
      </g>
    </template>

    <template #inspector="{ run: r }">
      <div v-if="result" class="flex min-h-0 flex-1 flex-col">
        <div class="space-y-4 border-b border-line p-4"><TimingBar :timings="result.timings" :round-trip-ms="r.roundTripMs" /></div>
        <Tabs v-model="tab" :tabs="[{ value: 'lines', label: t('seal.tabText'), icon: List, count: result.lines.length }, { value: 'json', label: 'JSON', icon: Braces }, { value: 'api', label: 'API', icon: Code2 }]" class="min-h-0 flex-1">
          <TabsContent value="lines" class="min-h-0 flex-1 overflow-auto p-3">
            <div v-if="result.lines.length" class="space-y-2">
              <div v-for="(l, i) in result.lines" :key="i" :class="['group flex items-center gap-3 rounded-xl border p-3 transition-colors', hovered === i ? 'border-accent bg-accent-soft' : 'border-line']"
                @mouseenter="hovered = i" @mouseleave="hovered = null">
                <span class="flex size-9 shrink-0 items-center justify-center rounded-full border-2 border-dashed text-pink-500" :style="{ borderColor: SEAL }"><Stamp class="size-4" /></span>
                <div class="min-w-0 flex-1">
                  <p class="text-[15px] font-medium break-words">{{ l.text || t('ocr.empty') }}</p>
                  <p class="tabular mt-0.5 flex items-center gap-1.5 text-[11px] text-fg-3">
                    <span class="size-1.5 rounded-full" :style="{ background: CONFIDENCE[tier(l.score)] }" />{{ t('seal.recognition') }} {{ formatPercent(l.score) }} · {{ t('seal.detection') }} {{ formatPercent(l.detectionScore) }}
                  </p>
                </div>
                <CopyButton :text="l.text" class="opacity-0 group-hover:opacity-100" />
              </div>
            </div>
            <p v-else class="px-4 py-10 text-center text-[13px] text-fg-3">{{ t('seal.none') }}</p>
          </TabsContent>
          <TabsContent value="json" class="flex min-h-0 flex-1 flex-col"><JsonPanel :value="result" :name="fileBase" /></TabsContent>
          <TabsContent value="api" class="flex min-h-0 flex-1 flex-col"><ApiPanel mode="seal" :fields="r.fields" :file-name="input?.name ?? 'seal.png'" /></TabsContent>
        </Tabs>
      </div>
    </template>
  </WorkbenchLayout>
</template>
