import { createI18n } from 'vue-i18n'
import en from './en'
import { detectLocale } from './locale'
import zh from './zh'

export type Messages = typeof en

export const i18n = createI18n<[Messages], 'en' | 'zh', false>({
  legacy: false,
  locale: detectLocale(),
  fallbackLocale: 'en',
  messages: { en, zh },
  missingWarn: false,
  fallbackWarn: false,
})
