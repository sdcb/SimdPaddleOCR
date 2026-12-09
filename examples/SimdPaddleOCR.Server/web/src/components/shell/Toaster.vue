<script setup lang="ts">
import { CircleCheck, CircleX, Info, X } from '@lucide/vue'
import { useUi } from '@/stores/ui'

const ui = useUi()
const icons = { success: CircleCheck, error: CircleX, info: Info }
const tones = { success: 'text-success', error: 'text-danger', info: 'text-accent' }
</script>

<template>
  <div class="pointer-events-none fixed inset-x-0 bottom-4 z-[60] flex flex-col items-center gap-2 px-4 sm:right-4 sm:left-auto sm:items-end" aria-live="polite">
    <TransitionGroup enter-from-class="opacity-0 translate-y-2 scale-95" enter-active-class="transition duration-300 ease-out-expo" leave-to-class="opacity-0 scale-95" leave-active-class="transition duration-150">
      <div v-for="toast in ui.toasts" :key="toast.id" role="status"
        class="pointer-events-auto flex w-full max-w-sm items-start gap-3 rounded-xl border border-line bg-surface p-3 pr-2 shadow-pop">
        <component :is="icons[toast.kind]" :class="['mt-0.5 size-4 shrink-0', tones[toast.kind]]" />
        <div class="min-w-0 flex-1">
          <p class="text-[13px] font-medium">{{ toast.title }}</p>
          <p v-if="toast.description" class="mt-0.5 text-xs break-words text-fg-3">{{ toast.description }}</p>
        </div>
        <button type="button" class="rounded-md p-1 text-fg-3 hover:bg-surface-2 hover:text-fg" aria-label="Dismiss" @click="ui.dismiss(toast.id)"><X class="size-3.5" /></button>
      </div>
    </TransitionGroup>
  </div>
</template>
