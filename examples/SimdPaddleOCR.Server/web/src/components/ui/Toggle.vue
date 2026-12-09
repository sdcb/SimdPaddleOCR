<script setup lang="ts">
import { SwitchRoot, SwitchThumb } from 'reka-ui'
import { useId } from 'vue'

defineProps<{ label?: string; hint?: string; disabled?: boolean }>()
const model = defineModel<boolean>({ required: true })
const id = useId()
</script>

<template>
  <label :for="id" :title="hint" class="inline-flex cursor-pointer select-none items-center gap-2 text-[13px] text-fg-2 hover:text-fg"
    :class="disabled && 'pointer-events-none opacity-50'">
    <SwitchRoot :id="id" v-model="model" :disabled="disabled"
      class="relative inline-flex h-[18px] w-8 shrink-0 items-center rounded-full bg-line-strong transition-colors data-[state=checked]:bg-accent">
      <SwitchThumb class="block size-3.5 translate-x-0.5 rounded-full bg-white shadow-sm transition-transform duration-200 data-[state=checked]:translate-x-4" />
    </SwitchRoot>
    <span v-if="label">{{ label }}</span>
  </label>
</template>
