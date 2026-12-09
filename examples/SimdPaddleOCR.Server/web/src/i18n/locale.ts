export type Locale = 'zh' | 'en'
export type LocalePreference = Locale | 'auto'

/** Chinese for any zh* browser language, English for everything else. */
export function detectLocale(languages: readonly string[] = navigator.languages ?? [navigator.language]): Locale {
  const first = languages.find((l) => !!l)
  return first?.toLowerCase().startsWith('zh') ? 'zh' : 'en'
}

export function resolveLocale(pref: LocalePreference, languages?: readonly string[]): Locale {
  return pref === 'auto' ? detectLocale(languages) : pref
}
