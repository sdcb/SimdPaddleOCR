<script setup lang="ts">
import { PanelLeftClose, PanelLeftOpen } from '@lucide/vue'
import { useI18n } from 'vue-i18n'
import { NAV } from '@/lib/nav'
import { useSettings } from '@/stores/settings'
import Tip from '../ui/Tip.vue'
import Logo from './Logo.vue'

const props = defineProps<{ drawer?: boolean }>()
defineEmits<{ navigate: [] }>()
const { t } = useI18n()
const settings = useSettings()
const collapsed = () => settings.navCollapsed && !props.drawer
</script>

<template>
  <nav :class="['flex h-full flex-col transition-[width] duration-300 ease-out-expo', collapsed() ? 'w-[60px]' : 'w-56']" :aria-label="t('nav.main')">
    <RouterLink to="/" class="flex h-14 shrink-0 items-center gap-2.5 px-3.5" @click="$emit('navigate')">
      <Logo class="size-8 shrink-0 drop-shadow-[0_4px_12px_rgb(99_102_241/0.35)]" />
      <span v-if="!collapsed()" class="leading-tight">
        <span class="block text-[13.5px] font-semibold tracking-tight">SimdPaddleOCR</span>
        <span class="block text-[11px] text-fg-3">{{ t('app.tagline') }}</span>
      </span>
    </RouterLink>
    <div class="flex-1 space-y-4 overflow-y-auto overflow-x-hidden px-2.5 pt-2 pb-4">
      <div v-for="g in NAV" :key="g.key">
        <p v-if="g.key && !collapsed()" class="mb-1 px-2.5 text-[11px] font-medium tracking-wide text-fg-3 uppercase">{{ t(`nav.group.${g.key}`) }}</p>
        <div v-else-if="g.key" class="mx-2.5 mb-2 h-px bg-line" />
        <ul class="space-y-0.5">
          <li v-for="item in g.items" :key="item.to">
            <Tip :text="t(`nav.${item.key}`)" side="right" :disabled="!collapsed()">
              <RouterLink :to="item.to" :aria-label="collapsed() ? t(`nav.${item.key}`) : undefined"
                :class="['group relative flex h-9 items-center gap-3 rounded-lg px-2.5 text-[13.5px] font-medium text-fg-2 transition-colors hover:bg-surface-2 hover:text-fg', collapsed() && 'justify-center px-0']"
                active-class="!bg-accent-soft !text-accent" @click="$emit('navigate')">
                <component :is="item.icon" class="size-[18px] shrink-0" />
                <span v-if="!collapsed()" class="truncate">{{ t(`nav.${item.key}`) }}</span>
              </RouterLink>
            </Tip>
          </li>
        </ul>
      </div>
    </div>
    <div v-if="!drawer" class="border-t border-line p-2.5">
      <button type="button" :class="['flex h-9 w-full items-center gap-3 rounded-lg px-2.5 text-[13px] text-fg-3 hover:bg-surface-2 hover:text-fg', collapsed() && 'justify-center px-0']"
        :aria-label="collapsed() ? t('nav.expand') : t('nav.collapse')" @click="settings.navCollapsed = !settings.navCollapsed">
        <PanelLeftOpen v-if="collapsed()" class="size-[18px]" />
        <template v-else><PanelLeftClose class="size-[18px]" /> {{ t('nav.collapse') }}</template>
      </button>
    </div>
  </nav>
</template>
