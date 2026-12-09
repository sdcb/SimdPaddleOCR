<script setup lang="ts">
import { useI18n } from 'vue-i18n'
import { useUi } from '@/stores/ui'
import Dialog from '../ui/Dialog.vue'
import Kbd from '../ui/Kbd.vue'

const { t } = useI18n()
const ui = useUi()
const mod = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl'
const rows: { keys: string[]; label: string }[] = [
  { keys: [mod, 'V'], label: 'shortcuts.paste' },
  { keys: [mod, 'Enter'], label: 'shortcuts.run' },
  { keys: ['0'], label: 'shortcuts.fit' },
  { keys: ['1'], label: 'shortcuts.actual' },
  { keys: ['+', '−'], label: 'shortcuts.zoom' },
  { keys: [t('shortcuts.drag')], label: 'shortcuts.pan' },
  { keys: [t('shortcuts.dblclick')], label: 'shortcuts.toggleZoom' },
  { keys: ['?'], label: 'shortcuts.help' },
]
</script>

<template>
  <Dialog v-model:open="ui.shortcuts" :title="t('shortcuts.title')">
    <ul class="divide-y divide-line">
      <li v-for="r in rows" :key="r.label" class="flex items-center justify-between py-2.5 text-[13px]">
        <span class="text-fg-2">{{ t(r.label) }}</span>
        <span class="flex gap-1"><Kbd v-for="k in r.keys" :key="k">{{ k }}</Kbd></span>
      </li>
    </ul>
  </Dialog>
</template>
