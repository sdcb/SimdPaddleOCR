<script setup lang="ts">
import { RotateCw, TriangleAlert } from '@lucide/vue'
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { useErrorText } from '@/composables/useErrorText'
import Button from '../ui/Button.vue'

const props = defineProps<{ error: unknown }>()
defineEmits<{ retry: [] }>()
const { t } = useI18n()
const text = useErrorText()
const info = computed(() => text(props.error))
</script>

<template>
  <div role="alert" class="rounded-2xl border border-danger/25 bg-danger-soft p-4">
    <div class="flex items-start gap-3">
      <TriangleAlert class="mt-0.5 size-4.5 shrink-0 text-danger" />
      <div class="min-w-0 flex-1">
        <p class="text-[13px] font-semibold text-danger">{{ info.title }}</p>
        <p v-if="info.detail" class="mt-1 text-[13px] break-words text-fg-2">{{ info.detail }}</p>
        <ul v-if="info.fields?.length" class="mt-2 space-y-0.5 text-xs text-fg-2">
          <li v-for="[k, v] in info.fields" :key="k"><code class="font-medium text-fg">{{ k }}</code>: {{ v }}</li>
        </ul>
        <p v-if="info.traceId" class="mt-2 font-mono text-[11px] text-fg-3">{{ t('errors.traceId') }} {{ info.traceId }}</p>
      </div>
      <Button size="sm" variant="secondary" @click="$emit('retry')"><RotateCw class="size-3.5" /> {{ t('common.retry') }}</Button>
    </div>
  </div>
</template>
