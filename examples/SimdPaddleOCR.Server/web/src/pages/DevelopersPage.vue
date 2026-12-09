<script setup lang="ts">
import { BookOpen, Braces, Code2, ExternalLink, KeyRound, TriangleAlert } from '@lucide/vue'
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { generate, LANGUAGES, PRINT, type Language } from '@/lib/codegen'
import { API_ZH } from '@/i18n/api-zh'
import { ENDPOINTS, type SpecEndpoint } from '@/lib/spec'
import { useServer } from '@/stores/server'
import { store } from '@/stores/storage'
import Badge from '@/components/ui/Badge.vue'
import CodeBlock from '@/components/ui/CodeBlock.vue'
import Segmented from '@/components/ui/Segmented.vue'

const { t, te, locale } = useI18n()
/** The OpenAPI text is English; the Chinese UI shows its translation. */
const tr = (english: string) => (locale.value === 'zh' ? (API_ZH[english] ?? english) : english)
const tagLabel = (tag: string) => (te(`dev.tags.${tag}`) ? t(`dev.tags.${tag}`) : tag)
const server = useServer()
const lang = ref<Language>((store.get('spo.codeLang') as Language) || 'curl')
watch(lang, (l) => store.set('spo.codeLang', l))

const groups = computed(() => {
  const by = new Map<string, SpecEndpoint[]>()
  for (const e of ENDPOINTS) by.set(e.tag, [...(by.get(e.tag) ?? []), e])
  return [...by].map(([tag, endpoints]) => ({ tag, endpoints }))
})
const selectedId = ref(ENDPOINTS[0]!.id)
const selected = computed(() => ENDPOINTS.find((e) => e.id === selectedId.value)!)

const SAMPLE_FILE: Record<string, string> = { ocr: 'receipt.jpg', document: 'page.jpg', layout: 'page.jpg', table: 'table.png', seal: 'seal.png', unwarp: 'photo.jpg', orientation: 'page.jpg', detect: 'receipt.jpg', classify: 'line.png', recognize: 'line.png' }

const code = computed(() => {
  const e = selected.value
  const key = e.path.split('/').pop()!
  if (!e.upload) {
    const url = location.origin + e.path.replace('{id}', 'medium')
    const auth = server.system?.apiKeyRequired && e.path.startsWith('/api') ? ' -H "X-API-Key: $OCR_API_KEY"' : ''
    return { language: 'bash', code: `curl${e.method === 'POST' ? ' -X POST' : ''}${auth} ${url}` }
  }
  return {
    language: LANGUAGES.find((l) => l.id === lang.value)!.hljs,
    code: generate(lang.value, {
      origin: location.origin, path: e.path, fileName: SAMPLE_FILE[key] ?? 'image.jpg', fields: key === 'ocr' ? [['model', 'medium']] : [],
      apiKey: !!server.system?.apiKeyRequired, print: PRINT[key] === undefined ? 'text' : (PRINT[key] as string | null),
    }),
  }
})

const ERRORS = [
  [400, 'invalid_argument'], [401, 'unauthorized'], [404, 'not_found'], [405, 'method_not_allowed'], [413, 'payload_too_large'],
  [415, 'unsupported_media_type'], [422, 'image_decode_failed'], [422, 'image_too_large'], [503, 'server_busy'], [500, 'internal_error'],
] as const
</script>

<template>
  <div class="h-full overflow-y-auto">
    <div class="mx-auto max-w-7xl px-5 py-8 sm:px-8">
      <div class="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 class="flex items-center gap-2.5 text-2xl font-semibold tracking-tight"><Code2 class="size-6 text-accent" /> {{ t('nav.developers') }}</h1>
          <p class="mt-2 max-w-2xl text-[13px] text-fg-2">{{ t('dev.subtitle') }}</p>
        </div>
        <div class="flex gap-2">
          <a href="/scalar" target="_blank" class="inline-flex h-8.5 items-center gap-1.5 rounded-lg bg-accent px-3.5 text-[13px] font-medium text-accent-fg hover:bg-accent-hover"><BookOpen class="size-4" /> {{ t('api.reference') }} <ExternalLink class="size-3.5 opacity-70" /></a>
          <a href="/openapi/v1.json" target="_blank" class="inline-flex h-8.5 items-center gap-1.5 rounded-lg border border-line bg-surface px-3.5 text-[13px] font-medium shadow-card hover:bg-surface-2"><Braces class="size-4" /> OpenAPI</a>
        </div>
      </div>

      <div class="mt-8 grid gap-6 lg:grid-cols-[260px_minmax(0,1fr)]">
        <nav class="space-y-5 lg:sticky lg:top-0 lg:self-start" :aria-label="t('dev.endpoints')">
          <div v-for="g in groups" :key="g.tag">
            <p class="mb-1.5 px-2 text-[11px] font-medium tracking-wide text-fg-3 uppercase">{{ tagLabel(g.tag) }}</p>
            <button v-for="e in g.endpoints" :key="e.id" type="button" :class="['flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-[13px] transition-colors', e.id === selectedId ? 'bg-accent-soft text-accent' : 'text-fg-2 hover:bg-surface-2 hover:text-fg']"
              @click="selectedId = e.id">
              <span :class="['w-9 shrink-0 font-mono text-[10px] font-bold', e.method === 'GET' ? 'text-[var(--series-3)]' : 'text-[var(--series-1)]']">{{ e.method }}</span>
              <span class="truncate font-mono text-xs">{{ e.path.replace('/api/v1', '') }}</span>
            </button>
          </div>
        </nav>

        <div class="min-w-0 space-y-6">
          <section class="card p-6">
            <div class="flex flex-wrap items-center gap-2.5">
              <Badge :tone="selected.method === 'GET' ? 'success' : 'accent'" mono>{{ selected.method }}</Badge>
              <code class="text-[15px] font-semibold">{{ selected.path }}</code>
            </div>
            <h2 class="mt-3 text-lg font-semibold tracking-tight">{{ tr(selected.summary) }}</h2>
            <p class="mt-1.5 text-[13.5px] leading-relaxed text-fg-2">{{ tr(selected.description) }}</p>
            <p v-if="selected.upload" class="mt-3 text-[13px] text-fg-2">{{ t('dev.upload') }}</p>

            <div class="mt-5 flex flex-wrap items-center justify-between gap-3">
              <h3 class="text-[13px] font-semibold">{{ t('dev.example') }}</h3>
              <Segmented v-if="selected.upload" v-model="lang" size="sm" :options="LANGUAGES.map((l) => ({ value: l.id, label: l.label }))" />
            </div>
            <CodeBlock class="mt-3" :code="code.code" :language="code.language" />

            <template v-if="selected.params.length">
              <h3 class="mt-6 text-[13px] font-semibold">{{ t('dev.fields') }}</h3>
              <div class="mt-3 overflow-x-auto rounded-xl border border-line">
                <table class="w-full text-[13px]">
                  <thead><tr class="border-b border-line bg-surface-2/60 text-left text-xs text-fg-3"><th class="px-4 py-2 font-medium">{{ t('dev.field') }}</th><th class="px-4 py-2 font-medium">{{ t('dev.values') }}</th><th class="px-4 py-2 font-medium">{{ t('dev.description') }}</th></tr></thead>
                  <tbody class="divide-y divide-line">
                    <tr v-for="p in selected.params" :key="p.name" class="align-top">
                      <td class="px-4 py-2.5"><code class="font-semibold">{{ p.name }}</code></td>
                      <td class="px-4 py-2.5">
                        <div class="flex max-w-xs flex-wrap gap-1">
                          <template v-if="p.values"><code v-for="v in p.values" :key="v" class="rounded bg-surface-3 px-1 text-[11px]">{{ v }}</code></template>
                          <code v-else class="text-xs text-fg-3">{{ p.type }}</code>
                        </div>
                      </td>
                      <td class="px-4 py-2.5 text-fg-2">{{ tr(p.description) }}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </template>
            <p class="mt-5 flex flex-wrap items-center gap-1.5 text-xs text-fg-3">{{ t('dev.responses') }} <code v-for="r in selected.responses" :key="r" :class="['rounded px-1.5 py-0.5 font-medium', r.startsWith('2') ? 'bg-success-soft text-success' : 'bg-surface-3 text-fg-2']">{{ r }}</code></p>
          </section>

          <div class="grid gap-6 xl:grid-cols-2">
            <section class="card p-6">
              <h2 class="flex items-center gap-2 text-[15px] font-semibold"><KeyRound class="size-4 text-fg-3" /> {{ t('dev.authTitle') }}</h2>
              <p class="mt-2 text-[13px] leading-relaxed text-fg-2">{{ server.system?.apiKeyRequired ? t('dev.authOn') : t('dev.authOff') }}</p>
              <CodeBlock class="mt-3" language="bash" code="X-API-Key: <key>
Authorization: Bearer <key>" :copy="false" />
              <h3 class="mt-5 text-[13px] font-semibold">{{ t('dev.coordsTitle') }}</h3>
              <p class="mt-1.5 text-[13px] leading-relaxed text-fg-2">{{ t('dev.coords') }}</p>
            </section>
            <section class="card p-6">
              <h2 class="flex items-center gap-2 text-[15px] font-semibold"><TriangleAlert class="size-4 text-fg-3" /> {{ t('dev.errorsTitle') }}</h2>
              <p class="mt-2 text-[13px] leading-relaxed text-fg-2">{{ t('dev.errors') }}</p>
              <table class="mt-3 w-full text-[13px]">
                <tbody class="divide-y divide-line">
                  <tr v-for="[status, errorCode] in ERRORS" :key="errorCode"><td class="tabular w-12 py-1.5 font-mono text-xs text-fg-3">{{ status }}</td><td class="py-1.5"><code class="text-xs font-medium">{{ errorCode }}</code></td><td class="py-1.5 text-right text-xs text-fg-2">{{ t(`errors.${errorCode}`) }}</td></tr>
                </tbody>
              </table>
            </section>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
