<script setup lang="ts" generic="T extends string">
import { TabsIndicator, TabsList, TabsRoot, TabsTrigger } from 'reka-ui'
import type { Component } from 'vue'

defineProps<{ tabs: { value: T; label: string; icon?: Component; count?: number }[]; size?: 'sm' | 'md' }>()
const model = defineModel<T>({ required: true })
</script>

<template>
  <TabsRoot v-model="model" class="flex min-h-0 flex-col">
    <TabsList class="no-scrollbar relative flex shrink-0 items-center gap-0.5 overflow-x-auto border-b border-line px-2.5">
      <TabsTrigger v-for="tab in tabs" :key="tab.value" :value="tab.value"
        :class="[size === 'sm' ? 'h-9 text-xs' : 'h-10 text-[13px]', 'relative flex items-center gap-1.5 px-1.5 font-medium whitespace-nowrap text-fg-3 transition-colors hover:text-fg data-[state=active]:text-fg']">
        <component :is="tab.icon" v-if="tab.icon" class="size-3.5" />
        {{ tab.label }}
        <span v-if="tab.count != null" class="tabular rounded bg-surface-3 px-1 text-[10px] text-fg-2">{{ tab.count }}</span>
      </TabsTrigger>
      <TabsIndicator class="absolute bottom-0 left-0 h-0.5 w-(--reka-tabs-indicator-size) translate-x-(--reka-tabs-indicator-position) rounded-full bg-accent transition-[width,translate] duration-300" />
    </TabsList>
    <slot />
  </TabsRoot>
</template>
