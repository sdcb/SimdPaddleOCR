<script setup lang="ts">
import { Download } from '@lucide/vue'
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { downloadText, json } from '@/lib/download'
import { formatBytes } from '@/lib/format'
import Button from '../ui/Button.vue'
import CodeBlock from '../ui/CodeBlock.vue'
import CopyButton from '../ui/CopyButton.vue'

const props = defineProps<{ value: unknown; name: string }>()
const { t } = useI18n()

const full = computed(() => json(props.value))
const size = computed(() => new Blob([full.value]).size)
// base64 images make the JSON unreadable; shorten them for display only
const shown = computed(() => JSON.stringify(props.value, (k, v) => (k === 'data' && typeof v === 'string' && v.length > 120 ? `${v.slice(0, 48)}… (${formatBytes((v.length * 3) / 4)} base64)` : v), 2))
</script>

<template>
  <div class="flex min-h-0 flex-1 flex-col gap-3 p-4">
    <div class="flex items-center gap-2">
      <span class="tabular text-xs text-fg-3">{{ formatBytes(size) }}</span>
      <div class="flex-1" />
      <CopyButton :text="() => full" :label="t('common.copy')" variant="secondary" />
      <Button size="sm" @click="downloadText(full, `${name}.json`, 'application/json')"><Download class="size-3.5" /> {{ t('common.download') }}</Button>
    </div>
    <CodeBlock :code="shown" language="json" :copy="false" class="min-h-0 flex-1 overflow-hidden [&>pre]:h-full" />
  </div>
</template>
