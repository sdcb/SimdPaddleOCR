<script setup lang="ts">
import type { Component } from 'vue'

defineProps<{ icon: Component; title: string }>()
</script>

<template>
  <!-- desktop: title | options | actions on one wrapping row; phones: title + actions, then options scrolling sideways -->
  <header class="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2.5 border-b border-line bg-surface/70 px-4 py-2.5 backdrop-blur lg:px-5">
    <div class="order-1 flex flex-1 items-center gap-2.5 md:flex-none">
      <div class="flex size-8 items-center justify-center rounded-lg bg-accent-soft text-accent"><component :is="icon" class="size-4.5" /></div>
      <h1 class="text-[15px] font-semibold tracking-tight">{{ title }}</h1>
    </div>
    <div class="order-2 hidden h-5 w-px bg-line md:block" />
    <div class="no-scrollbar order-3 -mx-4 flex w-[calc(100%+2rem)] flex-nowrap items-center gap-x-4 gap-y-2 overflow-x-auto px-4 py-0.5 *:shrink-0 md:order-2 md:mx-0 md:w-auto md:flex-1 md:flex-wrap md:overflow-visible md:px-0">
      <slot name="options" />
    </div>
    <div class="order-2 flex items-center gap-2 md:order-3"><slot name="actions" /></div>
    <slot />
  </header>
</template>
