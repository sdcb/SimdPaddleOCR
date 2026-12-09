<script lang="ts">
import type { Component } from 'vue'

export interface MenuItem {
  label: string
  icon?: Component
  hint?: string
  disabled?: boolean
  action: () => void
}
export interface MenuGroup {
  label?: string
  items: MenuItem[]
}
</script>

<script setup lang="ts">
import { DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuPortal, DropdownMenuRoot, DropdownMenuSeparator, DropdownMenuTrigger } from 'reka-ui'

defineProps<{ groups: MenuGroup[]; align?: 'start' | 'end' }>()
</script>

<template>
  <DropdownMenuRoot :modal="false">
    <DropdownMenuTrigger as-child><slot /></DropdownMenuTrigger>
    <DropdownMenuPortal>
      <DropdownMenuContent :align="align ?? 'end'" :side-offset="6"
        class="z-50 min-w-52 rounded-xl border border-line bg-surface p-1 shadow-pop data-[state=open]:animate-fade-in">
        <template v-for="(g, gi) in groups" :key="gi">
          <DropdownMenuSeparator v-if="gi > 0" class="my-1 h-px bg-line" />
          <DropdownMenuLabel v-if="g.label" class="px-2.5 pt-1.5 pb-1 text-[11px] font-medium tracking-wide text-fg-3 uppercase">{{ g.label }}</DropdownMenuLabel>
          <DropdownMenuItem v-for="item in g.items" :key="item.label" :disabled="item.disabled" class="flex h-8 cursor-default items-center gap-2.5 rounded-lg px-2.5 text-[13px] text-fg outline-none data-[disabled]:opacity-40 data-[highlighted]:bg-surface-2"
            @select="item.action">
            <component :is="item.icon" v-if="item.icon" class="size-4 text-fg-3" />
            <span class="flex-1">{{ item.label }}</span>
            <span v-if="item.hint" class="font-mono text-[11px] text-fg-3">{{ item.hint }}</span>
          </DropdownMenuItem>
        </template>
      </DropdownMenuContent>
    </DropdownMenuPortal>
  </DropdownMenuRoot>
</template>
