<script setup lang="ts">
withDefaults(defineProps<{ tone?: 'neutral' | 'accent' | 'success' | 'warning' | 'danger'; mono?: boolean }>(), { tone: 'neutral' })
</script>

<template>
  <span :class="['inline-flex h-5 items-center gap-1 rounded-md px-1.5 text-[11px] font-medium whitespace-nowrap', mono && 'font-mono',
    { neutral: 'bg-surface-3 text-fg-2', accent: 'bg-accent-soft text-accent', success: 'bg-success-soft text-success',
      warning: 'bg-warning-soft text-warning', danger: 'bg-danger-soft text-danger' }[tone]]"><slot /></span>
</template>
