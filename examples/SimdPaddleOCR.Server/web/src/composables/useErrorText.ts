import { useI18n } from 'vue-i18n'
import { ApiError } from '@/api/client'

/** A localized title and the server's detail for any error a request can throw. */
export function useErrorText() {
  const { t, te } = useI18n()
  return (e: unknown): { title: string; detail?: string; traceId?: string; fields?: [string, string][] } => {
    if (e instanceof ApiError) {
      const key = `errors.${e.code}`
      return {
        title: te(key) ? t(key) : t('errors.unknown'),
        detail: e.code === 'network' ? t('errors.networkDetail') : e.detail,
        traceId: e.traceId,
        fields: Object.entries(e.errors).map(([k, v]) => [k, v.join(' ')]),
      }
    }
    return { title: t('errors.unknown'), detail: e instanceof Error ? e.message : String(e) }
  }
}
