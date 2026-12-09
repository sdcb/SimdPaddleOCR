<script setup lang="ts">
import { ExternalLink, KeyRound } from '@lucide/vue'
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Fields } from '@/api/client'
import type { Mode } from '@/api/types'
import { generate, LANGUAGES, PRINT, type Language } from '@/lib/codegen'
import { store } from '@/stores/storage'
import { useServer } from '@/stores/server'
import { apiFields, endpointOf } from '@/stores/workbench'
import CodeBlock from '../ui/CodeBlock.vue'
import Segmented from '../ui/Segmented.vue'

const props = defineProps<{ mode: Mode; fields: Fields; fileName: string }>()
const { t } = useI18n()
const server = useServer()
const lang = ref<Language>((store.get('spo.codeLang') as Language) || 'curl')

watch(lang, (l) => store.set('spo.codeLang', l))

const code = computed(() => {
  const sent = apiFields(props.mode, props.fields, server.defaults)
  return generate(lang.value, {
    origin: location.origin, path: endpointOf(props.mode), fileName: props.fileName.replace(/[^\w.\-一-鿿]+/g, '_') || 'image.jpg',
    fields: props.mode === 'unwarp' ? [] : sent, apiKey: !!server.system?.apiKeyRequired, print: PRINT[props.mode] === undefined ? 'text' : (PRINT[props.mode] as string | null),
  })
})
const hljsLang = computed(() => LANGUAGES.find((l) => l.id === lang.value)!.hljs)
</script>

<template>
  <div class="flex min-h-0 flex-1 flex-col gap-3 overflow-auto p-4">
    <p class="text-[13px] text-fg-2">{{ t('api.thisRequest') }}</p>
    <Segmented v-model="lang" size="sm" :options="LANGUAGES.map((l) => ({ value: l.id, label: l.label }))" />
    <CodeBlock :code="code" :language="hljsLang" />
    <p v-if="server.system?.apiKeyRequired" class="flex items-center gap-1.5 text-xs text-fg-3"><KeyRound class="size-3.5" /> {{ t('api.keyNote') }}</p>
    <div class="flex gap-4 text-[13px]">
      <RouterLink to="/developers" class="inline-flex items-center gap-1 font-medium text-accent hover:underline">{{ t('api.allEndpoints') }}</RouterLink>
      <a href="/scalar" target="_blank" class="inline-flex items-center gap-1 font-medium text-accent hover:underline">{{ t('api.reference') }} <ExternalLink class="size-3" /></a>
    </div>
  </div>
</template>
