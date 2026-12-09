<script setup lang="ts">
import { ImageOff } from '@lucide/vue'
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { DocumentRegion } from '@/api/types'
import { formatPercent } from '@/lib/format'
import { labelColor } from '@/lib/palette'
import { sanitizeTable } from '@/lib/table'
import { joinLines } from '@/lib/text'
import CopyButton from '../ui/CopyButton.vue'

const props = defineProps<{ region: DocumentRegion; active?: boolean }>()
const { t, te } = useI18n()
const color = computed(() => labelColor(props.region.label))
const label = computed(() => (te(`labels.${props.region.label}`) ? t(`labels.${props.region.label}`) : props.region.label))
const tableHtml = computed(() => (props.region.table ? sanitizeTable(props.region.table.html) : ''))
// a text region's lines read as one paragraph, as in the Markdown
const text = computed(() => (props.region.kind === 'text' ? joinLines(props.region.text ?? '') : (props.region.text ?? '')))
const copyable = text
</script>

<template>
  <article :class="['group rounded-xl border bg-surface transition-all', active ? 'border-accent shadow-[0_0_0_3px_var(--color-accent-soft)]' : 'border-line hover:border-line-strong']">
    <header class="flex items-center gap-2 px-3 pt-2.5 pb-1.5">
      <span v-if="region.order != null" class="tabular flex size-5 items-center justify-center rounded-md font-mono text-[10px] font-semibold text-white" :style="{ background: color }">{{ region.order }}</span>
      <span class="inline-flex items-center gap-1.5 text-xs font-medium" :style="{ color }">
        <span v-if="region.order == null" class="size-2 rounded-full" :style="{ background: color }" />{{ label }}
      </span>
      <span class="tabular text-[11px] text-fg-3">{{ formatPercent(region.score, 0) }}</span>
      <div class="flex-1" />
      <CopyButton v-if="copyable" :text="copyable" size="xs" class="opacity-0 transition-opacity group-hover:opacity-100" />
    </header>
    <div class="px-3 pb-3">
      <div v-if="region.kind === 'table' && region.table" class="result-table max-h-72 overflow-auto rounded-lg" v-html="tableHtml" />
      <ul v-else-if="region.kind === 'seal'" class="space-y-1 border-l-2 border-pink-500/60 pl-2.5">
        <li v-for="(l, i) in region.seal ?? []" :key="i" class="text-[13px]">{{ l.text }}</li>
      </ul>
      <p v-else-if="region.kind === 'skipped'" class="flex items-center gap-1.5 text-xs text-fg-3"><ImageOff class="size-3.5" /> {{ t('document.skipped') }}</p>
      <p v-else-if="text" :class="['text-[13.5px] leading-relaxed break-words whitespace-pre-line', region.label === 'doc_title' ? 'text-base font-semibold' : region.label === 'paragraph_title' ? 'font-semibold' : '']">{{ text }}</p>
      <p v-else class="text-xs text-fg-3 italic">{{ t('ocr.empty') }}</p>
    </div>
  </article>
</template>
