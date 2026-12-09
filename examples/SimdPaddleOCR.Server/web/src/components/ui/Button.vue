<script setup lang="ts">
import { LoaderCircle } from '@lucide/vue'
import { computed } from 'vue'

const props = withDefaults(defineProps<{
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger' | 'outline'
  size?: 'xs' | 'sm' | 'md' | 'lg'
  loading?: boolean
  disabled?: boolean
  icon?: boolean
  type?: 'button' | 'submit'
}>(), { variant: 'secondary', size: 'md', type: 'button' })

const classes = computed(() => [
  'relative inline-flex shrink-0 select-none items-center justify-center gap-1.5 whitespace-nowrap font-medium transition-[background,color,box-shadow,transform,border-color] duration-150 active:scale-[0.97] disabled:pointer-events-none disabled:opacity-50',
  {
    primary: 'bg-accent text-accent-fg shadow-[0_1px_0_rgb(255_255_255/0.2)_inset,0_1px_2px_rgb(0_0_0/0.15)] hover:bg-accent-hover',
    secondary: 'border border-line bg-surface text-fg shadow-card hover:border-line-strong hover:bg-surface-2',
    outline: 'border border-line-strong text-fg hover:bg-surface-2',
    ghost: 'text-fg-2 hover:bg-surface-2 hover:text-fg',
    danger: 'bg-danger text-white hover:brightness-110',
  }[props.variant],
  props.icon
    ? { xs: 'size-6 rounded-md', sm: 'size-7 rounded-lg', md: 'size-8.5 rounded-lg', lg: 'size-10 rounded-xl' }[props.size]
    : { xs: 'h-6 rounded-md px-2 text-xs', sm: 'h-7 rounded-lg px-2.5 text-[13px]', md: 'h-8.5 rounded-lg px-3.5 text-[13px]', lg: 'h-11 rounded-xl px-5 text-[15px]' }[props.size],
])
</script>

<template>
  <button :type="type" :class="classes" :disabled="disabled || loading">
    <LoaderCircle v-if="loading" class="size-4 animate-spin" />
    <slot />
  </button>
</template>
