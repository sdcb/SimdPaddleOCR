<script setup lang="ts" generic="T extends string">
import { ToggleGroupItem, ToggleGroupRoot } from 'reka-ui'

defineProps<{ options: { value: T; label: string; hint?: string }[]; size?: 'sm' | 'md'; label?: string }>()
const model = defineModel<T>({ required: true })

function update(v: unknown) {
  // a toggle group can be emptied by clicking the active item; a segmented control cannot
  if (typeof v === 'string' && v) model.value = v as T
}
</script>

<template>
  <ToggleGroupRoot type="single" :model-value="model" :aria-label="label" class="inline-flex rounded-[10px] border border-line bg-surface-2 p-0.5"
    @update:model-value="update">
    <ToggleGroupItem v-for="o in options" :key="o.value" :value="o.value" :title="o.hint"
      :class="[size === 'sm' ? 'h-6 px-2 text-xs' : 'h-7 px-3 text-[13px]',
        'relative rounded-lg font-medium whitespace-nowrap text-fg-2 transition-all hover:text-fg data-[state=on]:bg-surface data-[state=on]:text-fg data-[state=on]:shadow-[0_1px_3px_rgb(0_0_0/0.12)]']">
      {{ o.label }}
    </ToggleGroupItem>
  </ToggleGroupRoot>
</template>
