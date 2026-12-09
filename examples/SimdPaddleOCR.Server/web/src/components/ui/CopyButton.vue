<script setup lang="ts">
import { Check, Copy } from '@lucide/vue'
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { copyText } from '@/lib/download'
import { useUi } from '@/stores/ui'
import Button from './Button.vue'

const props = withDefaults(defineProps<{ text: string | (() => string); label?: string; size?: 'xs' | 'sm' | 'md'; variant?: 'ghost' | 'secondary' }>(), { size: 'sm', variant: 'ghost' })
const { t } = useI18n()
const ui = useUi()
const done = ref(false)
let timer: ReturnType<typeof setTimeout> | undefined

async function copy() {
  try {
    await copyText(typeof props.text === 'function' ? props.text() : props.text)
    done.value = true
    clearTimeout(timer)
    timer = setTimeout(() => (done.value = false), 1400)
  } catch {
    ui.toast('error', t('common.copyFailed'))
  }
}
</script>

<template>
  <Button :variant="variant" :size="size" :icon="!label" :aria-label="label ?? t('common.copy')" :title="label ? undefined : t('common.copy')" @click="copy">
    <Transition mode="out-in" enter-from-class="scale-50 opacity-0" leave-to-class="scale-50 opacity-0" enter-active-class="transition duration-150" leave-active-class="transition duration-100">
      <Check v-if="done" class="size-3.5 text-success" />
      <Copy v-else class="size-3.5" />
    </Transition>
    <span v-if="label">{{ done ? t('common.copied') : label }}</span>
  </Button>
</template>
