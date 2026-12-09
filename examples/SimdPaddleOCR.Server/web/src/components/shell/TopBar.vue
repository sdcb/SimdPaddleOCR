<script setup lang="ts">
import { Keyboard, KeyRound, Languages, Menu, Moon, Sun } from '@lucide/vue'
import { useI18n } from 'vue-i18n'
import { useServer } from '@/stores/server'
import { useSettings } from '@/stores/settings'
import { useUi } from '@/stores/ui'
import Tip from '../ui/Tip.vue'
import Logo from './Logo.vue'
import StatusPill from './StatusPill.vue'

defineEmits<{ menu: [] }>()
const { t } = useI18n()
const settings = useSettings()
const server = useServer()
const ui = useUi()

function toggleLocale() {
  settings.localePref = settings.locale === 'zh' ? 'en' : 'zh'
}
</script>

<template>
  <header class="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-surface/70 px-3 backdrop-blur-xl sm:px-4">
    <button type="button" class="rounded-lg p-2 text-fg-2 hover:bg-surface-2 lg:hidden" :aria-label="t('nav.open')" @click="$emit('menu')"><Menu class="size-5" /></button>
    <RouterLink to="/" class="flex items-center gap-2 lg:hidden"><Logo class="size-7" /><span class="hidden text-[13.5px] font-semibold tracking-tight sm:inline">SimdPaddleOCR</span></RouterLink>
    <div class="flex-1" />
    <StatusPill />
    <div class="flex items-center">
      <Tip :text="t('shortcuts.title')" kbd="?">
        <button type="button" class="hidden size-9 items-center justify-center rounded-lg text-fg-2 hover:bg-surface-2 hover:text-fg md:flex" :aria-label="t('shortcuts.title')" @click="ui.shortcuts = true"><Keyboard class="size-[18px]" /></button>
      </Tip>
      <Tip :text="server.system?.apiKeyRequired || settings.apiKey ? t('apiKey.title') : t('apiKey.notRequired')">
        <button type="button" :class="['relative flex size-9 items-center justify-center rounded-lg hover:bg-surface-2 hover:text-fg', server.status === 'locked' ? 'text-warning' : 'text-fg-2']" :aria-label="t('apiKey.title')" @click="ui.askKey()">
          <KeyRound class="size-[18px]" />
          <span v-if="settings.apiKey" class="absolute top-2 right-2 size-1.5 rounded-full bg-success" />
        </button>
      </Tip>
      <Tip :text="settings.locale === 'zh' ? 'English' : '中文'">
        <button type="button" class="flex h-9 items-center gap-1 rounded-lg px-2 text-fg-2 hover:bg-surface-2 hover:text-fg" :aria-label="t('settings.language')" @click="toggleLocale">
          <Languages class="size-[18px]" /><span class="text-xs font-semibold">{{ settings.locale === 'zh' ? '中' : 'EN' }}</span>
        </button>
      </Tip>
      <Tip :text="settings.dark ? t('settings.light') : t('settings.dark')">
        <button type="button" class="flex size-9 items-center justify-center rounded-lg text-fg-2 hover:bg-surface-2 hover:text-fg" :aria-label="t('settings.theme')" @click="settings.cycleTheme()">
          <Transition mode="out-in" enter-from-class="rotate-90 opacity-0" enter-active-class="transition duration-200" leave-to-class="-rotate-90 opacity-0" leave-active-class="transition duration-150">
            <Moon v-if="!settings.dark" class="size-[18px]" />
            <Sun v-else class="size-[18px]" />
          </Transition>
        </button>
      </Tip>
    </div>
  </header>
</template>
