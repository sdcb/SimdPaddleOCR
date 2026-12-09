import { defineStore } from 'pinia'
import { computed, ref, watch } from 'vue'
import { resolveLocale, type LocalePreference } from '@/i18n/locale'
import { DEFAULT_LIMIT } from '@/lib/history'
import { session, store } from './storage'

export type Theme = 'system' | 'light' | 'dark'

const KEY = { theme: 'spo.theme', locale: 'spo.locale', history: 'spo.history', limit: 'spo.historyLimit', apiKey: 'spo.apiKey', nav: 'spo.navCollapsed' }

export const useSettings = defineStore('settings', () => {
  const theme = ref<Theme>((store.get(KEY.theme) as Theme) || 'system')
  const localePref = ref<LocalePreference>((store.get(KEY.locale) as LocalePreference) || 'auto')
  const historyEnabled = ref(store.get(KEY.history) !== 'off')
  const historyLimit = ref(Number(store.get(KEY.limit)) || DEFAULT_LIMIT)
  const navCollapsed = ref(store.get(KEY.nav) === '1')
  // a remembered key lives in localStorage, otherwise only for this tab
  const apiKey = ref<string | null>(store.get(KEY.apiKey) ?? session.get(KEY.apiKey))
  const rememberKey = ref(store.get(KEY.apiKey) !== null)

  const systemDark = ref(matchMedia('(prefers-color-scheme: dark)').matches)
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => (systemDark.value = e.matches))
  const dark = computed(() => theme.value === 'dark' || (theme.value === 'system' && systemDark.value))
  const locale = computed(() => resolveLocale(localePref.value))

  watch(dark, (d) => document.documentElement.classList.toggle('dark', d), { immediate: true })
  watch(theme, (t) => store.set(KEY.theme, t === 'system' ? null : t))
  watch(localePref, (l) => store.set(KEY.locale, l === 'auto' ? null : l))
  watch(historyEnabled, (on) => store.set(KEY.history, on ? null : 'off'))
  watch(historyLimit, (n) => store.set(KEY.limit, n === DEFAULT_LIMIT ? null : String(n)))
  watch(navCollapsed, (c) => store.set(KEY.nav, c ? '1' : null))

  function setApiKey(key: string | null, remember: boolean) {
    apiKey.value = key
    rememberKey.value = remember
    store.set(KEY.apiKey, remember ? key : null)
    session.set(KEY.apiKey, remember ? null : key)
  }

  function cycleTheme() {
    theme.value = dark.value ? 'light' : 'dark'
  }

  return { theme, dark, localePref, locale, historyEnabled, historyLimit, navCollapsed, apiKey, rememberKey, setApiKey, cycleTheme }
})
