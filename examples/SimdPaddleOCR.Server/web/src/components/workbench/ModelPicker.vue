<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import Segmented from '../ui/Segmented.vue'

const model = defineModel<string>({ required: true })
const { t } = useI18n()
const options = computed(() => (['tiny', 'small', 'medium'] as const).map((m) => ({ value: m, label: t(`models.${m}`), hint: t(`models.${m}Hint`) })))
</script>

<template>
  <div class="flex items-center gap-2">
    <span class="text-xs font-medium text-fg-3">{{ t('options.model') }}</span>
    <Segmented v-model="model" :options="options" :label="t('options.model')" />
  </div>
</template>
