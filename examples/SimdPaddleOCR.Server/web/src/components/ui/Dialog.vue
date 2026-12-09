<script setup lang="ts">
import { X } from '@lucide/vue'
import { DialogClose, DialogContent, DialogDescription, DialogOverlay, DialogPortal, DialogRoot, DialogTitle } from 'reka-ui'

defineProps<{ title: string; description?: string; width?: string }>()
const open = defineModel<boolean>('open', { required: true })
</script>

<template>
  <DialogRoot v-model:open="open">
    <DialogPortal>
      <DialogOverlay class="fixed inset-0 z-50 bg-black/40 backdrop-blur-[2px] data-[state=open]:animate-fade-in" />
      <DialogContent :class="['fixed top-1/2 left-1/2 z-50 max-h-[85vh] w-[calc(100vw-2rem)] -translate-x-1/2 -translate-y-1/2 overflow-auto rounded-2xl border border-line bg-surface p-6 shadow-pop focus:outline-none data-[state=open]:animate-fade-up', width ?? 'max-w-md']">
        <DialogTitle class="pr-8 text-base font-semibold tracking-tight">{{ title }}</DialogTitle>
        <DialogDescription v-if="description" class="mt-1.5 text-[13px] text-fg-2">{{ description }}</DialogDescription>
        <div class="mt-5"><slot /></div>
        <DialogClose class="absolute top-4 right-4 rounded-lg p-1.5 text-fg-3 hover:bg-surface-2 hover:text-fg" aria-label="Close">
          <X class="size-4" />
        </DialogClose>
      </DialogContent>
    </DialogPortal>
  </DialogRoot>
</template>
