<script setup lang="ts">
import { Camera, ClipboardPaste, ImagePlus } from '@lucide/vue'
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Mode } from '@/api/types'
import { ACCEPT } from '@/lib/image'
import { sampleUrl, samplesFor } from '@/lib/samples'
import Button from '../ui/Button.vue'
import Kbd from '../ui/Kbd.vue'

const props = defineProps<{ mode?: Mode; multiple?: boolean; compact?: boolean }>()
const emit = defineEmits<{ files: [File[]]; sample: [string] }>()
const { t } = useI18n()
const picker = ref<HTMLInputElement>()
const camera = ref<HTMLInputElement>()
const samples = computed(() => (props.mode ? samplesFor(props.mode) : []))
const touch = typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches
const mac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)

function picked(e: Event) {
  const input = e.target as HTMLInputElement
  if (input.files?.length) emit('files', [...input.files])
  input.value = ''
}
</script>

<template>
  <div class="flex size-full flex-col items-center justify-center p-6">
    <button type="button" :class="['group relative flex w-full max-w-xl flex-col items-center rounded-3xl border-2 border-dashed border-line-strong bg-surface/60 text-center transition-all hover:border-accent hover:bg-accent-soft/40', compact ? 'px-6 py-8' : 'px-8 py-14']"
      @click="picker?.click()">
      <div class="relative mb-5">
        <div class="absolute inset-0 rounded-2xl bg-accent/30 blur-xl transition-opacity group-hover:opacity-100 opacity-60" />
        <div class="relative flex size-14 items-center justify-center rounded-2xl bg-gradient-to-br from-accent to-accent-2 text-white shadow-pop transition-transform duration-300 group-hover:-translate-y-1 group-hover:scale-105">
          <ImagePlus class="size-6" />
        </div>
      </div>
      <p class="text-[15px] font-semibold tracking-tight">{{ multiple ? t('drop.titleMany') : t('drop.title') }}</p>
      <p class="mt-1.5 text-[13px] text-fg-3">{{ t('drop.formats') }}</p>
      <p v-if="!touch" class="mt-4 flex items-center gap-1.5 text-xs text-fg-3">
        <ClipboardPaste class="size-3.5" /> {{ t('drop.paste') }} <Kbd>{{ mac ? '⌘' : 'Ctrl' }}</Kbd><Kbd>V</Kbd>
      </p>
    </button>
    <input ref="picker" type="file" class="hidden" :accept="ACCEPT" :multiple="multiple" @change="picked" />
    <input ref="camera" type="file" class="hidden" accept="image/*" capture="environment" @change="picked" />
    <Button v-if="touch" class="mt-4" variant="secondary" @click="camera?.click()"><Camera class="size-4" /> {{ t('drop.camera') }}</Button>

    <div v-if="samples.length" class="mt-8 w-full max-w-xl">
      <p class="mb-3 text-center text-xs font-medium tracking-wide text-fg-3 uppercase">{{ t('drop.orSample') }}</p>
      <div class="flex flex-wrap justify-center gap-2.5">
        <button v-for="s in samples" :key="s.file" type="button" class="group flex items-center gap-2.5 rounded-xl border border-line bg-surface p-1.5 pr-3.5 text-left shadow-card transition-all hover:-translate-y-0.5 hover:border-accent/50 hover:shadow-pop"
          @click="emit('sample', s.file)">
          <img :src="sampleUrl(s.file)" alt="" class="size-10 rounded-lg border border-line object-cover" loading="lazy" />
          <span class="text-[13px] font-medium">{{ t(`samples.${s.key}`) }}</span>
        </button>
      </div>
    </div>
    <slot />
  </div>
</template>
