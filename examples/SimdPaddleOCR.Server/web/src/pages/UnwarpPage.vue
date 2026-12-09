<script setup lang="ts">
import { Braces, Code2, Download, Info, ScanLine, Send } from '@lucide/vue'
import { TabsContent } from 'reka-ui'
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { formOf, toApiError } from '@/api/client'
import { useErrorText } from '@/composables/useErrorText'
import { useRun } from '@/composables/useRun'
import { downloadBlob } from '@/lib/download'
import { base64ToBlob } from '@/lib/image'
import { useSettings } from '@/stores/settings'
import { useUi } from '@/stores/ui'
import { useWorkbench } from '@/stores/workbench'
import ApiPanel from '@/components/workbench/ApiPanel.vue'
import JsonPanel from '@/components/workbench/JsonPanel.vue'
import TimingBar from '@/components/workbench/TimingBar.vue'
import WorkbenchLayout from '@/components/workbench/WorkbenchLayout.vue'
import Button from '@/components/ui/Button.vue'
import Tabs from '@/components/ui/Tabs.vue'
import Toggle from '@/components/ui/Toggle.vue'

const { t } = useI18n()
const router = useRouter()
const wb = useWorkbench()
const ui = useUi()
const settings = useSettings()
const errorText = useErrorText()
const { input, result, run, fileBase } = useRun('unwarp')
const tab = ref<'info' | 'json' | 'api'>('info')
const compare = ref(true)
const pngBusy = ref(false)

const before = computed(() => (run.value?.pageImage && compare.value ? input.value?.image?.bitmap ?? null : null))
const jpeg = computed(() => (result.value ? base64ToBlob(result.value.image.data, result.value.image.contentType) : null))

async function downloadPng() {
  if (!input.value) return
  pngBusy.value = true
  try {
    // lossless: ask the server for PNG instead of re-encoding the JPEG
    const headers: HeadersInit = settings.apiKey ? { 'X-API-Key': settings.apiKey } : {}
    const response = await fetch('/api/v1/unwarp?format=png', { method: 'POST', body: formOf(input.value.file, input.value.name, {}), headers })
    if (!response.ok) throw await toApiError(response)
    downloadBlob(await response.blob(), `${fileBase.value}-unwarped.png`)
  } catch (e) {
    ui.toast('error', errorText(e).title, errorText(e).detail)
  } finally {
    pngBusy.value = false
  }
}

async function sendTo(mode: 'ocr' | 'document') {
  if (!jpeg.value) return
  const item = await wb.addInput(jpeg.value, `${fileBase.value}-unwarped.jpg`)
  await router.push(`/${mode}`)
  wb.open(mode, item.id)
}
</script>

<template>
  <WorkbenchLayout mode="unwarp" :icon="ScanLine" :compare="before">
    <template #options><span class="text-xs text-fg-3">{{ t('unwarp.hint') }}</span></template>
    <template #toolbar>
      <div v-if="result" class="glass flex h-8 items-center gap-3 rounded-xl border border-line px-3 shadow-card">
        <Toggle v-model="compare" :label="t('unwarp.compare')" />
      </div>
    </template>

    <template #inspector="{ run: r }">
      <div v-if="result" class="flex min-h-0 flex-1 flex-col">
        <div class="space-y-4 border-b border-line p-4">
          <TimingBar :timings="result.timings" :round-trip-ms="r.roundTripMs" />
          <div class="grid grid-cols-2 gap-2">
            <Button variant="primary" :loading="pngBusy" @click="downloadPng"><Download class="size-4" /> {{ t('unwarp.downloadPng') }}</Button>
            <Button @click="jpeg && downloadBlob(jpeg, `${fileBase}-unwarped.jpg`)"><Download class="size-4" /> {{ t('unwarp.downloadJpeg') }}</Button>
            <Button @click="sendTo('ocr')"><Send class="size-4" /> {{ t('unwarp.sendOcr') }}</Button>
            <Button @click="sendTo('document')"><Send class="size-4" /> {{ t('unwarp.sendDocument') }}</Button>
          </div>
        </div>
        <Tabs v-model="tab" :tabs="[{ value: 'info', label: t('unwarp.tabInfo'), icon: Info }, { value: 'json', label: 'JSON', icon: Braces }, { value: 'api', label: 'API', icon: Code2 }]" class="min-h-0 flex-1">
          <TabsContent value="info" class="min-h-0 flex-1 overflow-auto p-4">
            <dl class="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2.5 text-[13px]">
              <dt class="text-fg-3">{{ t('unwarp.size') }}</dt><dd class="tabular">{{ result.image.width }} × {{ result.image.height }}</dd>
              <dt class="text-fg-3">{{ t('unwarp.format') }}</dt><dd>{{ result.image.contentType }}</dd>
            </dl>
            <p class="mt-5 text-[13px] leading-relaxed text-fg-2">{{ t('unwarp.about') }}</p>
          </TabsContent>
          <TabsContent value="json" class="flex min-h-0 flex-1 flex-col"><JsonPanel :value="result" :name="fileBase" /></TabsContent>
          <TabsContent value="api" class="flex min-h-0 flex-1 flex-col"><ApiPanel mode="unwarp" :fields="r.fields" :file-name="input?.name ?? 'page.jpg'" /></TabsContent>
        </Tabs>
      </div>
    </template>
  </WorkbenchLayout>
</template>
