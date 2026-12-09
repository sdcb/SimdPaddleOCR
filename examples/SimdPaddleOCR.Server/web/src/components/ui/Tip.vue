<script setup lang="ts">
import { TooltipContent, TooltipPortal, TooltipRoot, TooltipTrigger } from 'reka-ui'

defineProps<{ text: string; side?: 'top' | 'bottom' | 'left' | 'right'; kbd?: string; disabled?: boolean }>()
</script>

<template>
  <TooltipRoot :delay-duration="350" :disabled="disabled">
    <TooltipTrigger as-child><slot /></TooltipTrigger>
    <TooltipPortal>
      <TooltipContent :side="side ?? 'bottom'" :side-offset="6"
        class="z-50 flex items-center gap-2 rounded-lg bg-fg px-2.5 py-1.5 text-xs font-medium text-bg shadow-pop data-[state=delayed-open]:animate-fade-in">
        {{ text }}
        <kbd v-if="kbd" class="rounded border border-bg/20 px-1 font-mono text-[10px] opacity-70">{{ kbd }}</kbd>
      </TooltipContent>
    </TooltipPortal>
  </TooltipRoot>
</template>
