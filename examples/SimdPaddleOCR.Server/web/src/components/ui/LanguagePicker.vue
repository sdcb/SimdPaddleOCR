<script setup lang="ts">
import { Check, ChevronDown, Search } from '@lucide/vue'
import { PopoverContent, PopoverPortal, PopoverRoot, PopoverTrigger } from 'reka-ui'
import { computed, nextTick, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { LanguageInfo } from '@/api/types'

const props = defineProps<{ languages: LanguageInfo[] }>()
const model = defineModel<string>({ required: true })
const { t } = useI18n()

const open = ref(false)
const query = ref('')
const active = ref(0)
const input = ref<HTMLInputElement>()
const list = ref<HTMLElement>()

const current = computed(() => props.languages.find((l) => l.code === model.value))
const filtered = computed(() => {
  const q = query.value.trim().toLowerCase()
  if (!q) return props.languages
  return props.languages.filter((l) => [l.code, l.name, l.nativeName].some((s) => s.toLowerCase().includes(q)))
})

watch(open, async (o) => {
  if (!o) return
  query.value = ''
  active.value = Math.max(0, filtered.value.findIndex((l) => l.code === model.value))
  await nextTick()
  input.value?.focus()
  scrollActive()
})
watch(query, () => (active.value = 0))

function scrollActive() {
  list.value?.querySelector<HTMLElement>(`[data-index="${active.value}"]`)?.scrollIntoView({ block: 'nearest' })
}

function pick(code: string) {
  model.value = code
  open.value = false
}

function key(e: KeyboardEvent) {
  const n = filtered.value.length
  if (e.key === 'ArrowDown') active.value = (active.value + 1) % Math.max(n, 1)
  else if (e.key === 'ArrowUp') active.value = (active.value - 1 + n) % Math.max(n, 1)
  else if (e.key === 'Enter') {
    const l = filtered.value[active.value]
    if (l) pick(l.code)
  } else return
  e.preventDefault()
  scrollActive()
}
</script>

<template>
  <PopoverRoot v-model:open="open">
    <PopoverTrigger :aria-label="t('options.language')"
      class="inline-flex h-7 items-center gap-1.5 rounded-lg border border-line bg-surface px-2.5 text-[13px] font-medium text-fg shadow-card hover:border-line-strong">
      <span>{{ current?.nativeName ?? model }}</span>
      <span class="font-mono text-[11px] text-fg-3">{{ model }}</span>
      <ChevronDown class="size-3.5 text-fg-3" />
    </PopoverTrigger>
    <PopoverPortal>
      <PopoverContent align="start" :side-offset="6" class="z-50 w-72 rounded-xl border border-line bg-surface shadow-pop data-[state=open]:animate-fade-in">
        <div class="flex items-center gap-2 border-b border-line px-3">
          <Search class="size-4 text-fg-3" />
          <input ref="input" v-model="query" :placeholder="t('options.searchLanguage')" class="h-10 w-full bg-transparent text-[13px] outline-none placeholder:text-fg-3"
            role="combobox" aria-expanded="true" @keydown="key" />
        </div>
        <div ref="list" role="listbox" class="max-h-72 overflow-auto p-1">
          <button v-for="(l, i) in filtered" :key="l.code" type="button" role="option" :data-index="i" :aria-selected="l.code === model"
            :class="['flex w-full items-center gap-3 rounded-lg px-2.5 py-1.5 text-left', i === active ? 'bg-surface-2' : '']"
            @mouseenter="active = i" @click="pick(l.code)">
            <span class="min-w-0 flex-1">
              <span class="block truncate text-[13px] font-medium">{{ l.nativeName }}</span>
              <span class="block truncate text-[11px] text-fg-3">{{ l.name }}{{ l.code === 'zh' ? ' · PP-OCRv6' : ' · PP-OCRv5' }}</span>
            </span>
            <span class="font-mono text-[11px] text-fg-3">{{ l.code }}</span>
            <Check :class="['size-4 text-accent', l.code === model ? 'opacity-100' : 'opacity-0']" />
          </button>
          <p v-if="!filtered.length" class="px-3 py-6 text-center text-[13px] text-fg-3">{{ t('common.noMatches') }}</p>
        </div>
      </PopoverContent>
    </PopoverPortal>
  </PopoverRoot>
</template>
