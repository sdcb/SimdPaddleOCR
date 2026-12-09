<script setup lang="ts">
import { Plus, X } from '@lucide/vue'
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ACCEPT } from '@/lib/image'
import type { Input } from '@/stores/workbench'

defineProps<{ inputs: Input[]; selected: string | null; horizontal?: boolean }>()
const emit = defineEmits<{ open: [string]; remove: [string]; files: [File[]] }>()
const { t } = useI18n()
const picker = ref<HTMLInputElement>()

function picked(e: Event) {
  const input = e.target as HTMLInputElement
  if (input.files?.length) emit('files', [...input.files])
  input.value = ''
}
</script>

<template>
  <nav :aria-label="t('workbench.images')" :class="['flex gap-2 overflow-auto', horizontal ? 'flex-row px-3 py-2' : 'flex-col p-2.5']">
    <button type="button" :title="t('workbench.addImage')" :aria-label="t('workbench.addImage')"
      class="flex size-14 shrink-0 items-center justify-center rounded-xl border border-dashed border-line-strong text-fg-3 transition-colors hover:border-accent hover:text-accent"
      @click="picker?.click()">
      <Plus class="size-5" />
    </button>
    <input ref="picker" type="file" class="hidden" :accept="ACCEPT" multiple @change="picked" />
    <TransitionGroup enter-from-class="opacity-0 scale-90" enter-active-class="transition duration-300" leave-to-class="opacity-0 scale-90" leave-active-class="transition duration-200 absolute">
      <div v-for="i in inputs" :key="i.id" class="group relative shrink-0">
        <button type="button" :title="i.name" :aria-label="i.name" :aria-current="i.id === selected ? 'true' : undefined"
          :class="['block size-14 overflow-hidden rounded-xl border-2 bg-surface-2 transition-all', i.id === selected ? 'border-accent shadow-[0_0_0_3px_var(--color-accent-soft)]' : 'border-transparent opacity-75 hover:opacity-100']"
          @click="emit('open', i.id)">
          <img v-if="i.image" :src="i.url" alt="" class="size-full object-cover" />
          <span v-else class="flex size-full items-center justify-center font-mono text-[10px] text-fg-3 uppercase">{{ i.name.split('.').pop() }}</span>
        </button>
        <button type="button" :aria-label="t('common.remove')" class="absolute -top-1.5 -right-1.5 hidden size-5 items-center justify-center rounded-full border border-line bg-surface text-fg-2 shadow-card group-hover:flex hover:text-danger"
          @click="emit('remove', i.id)">
          <X class="size-3" />
        </button>
      </div>
    </TransitionGroup>
  </nav>
</template>
