<script setup lang="ts">
import hljs from 'highlight.js/lib/core'
import bash from 'highlight.js/lib/languages/bash'
import csharp from 'highlight.js/lib/languages/csharp'
import javascript from 'highlight.js/lib/languages/javascript'
import jsonLang from 'highlight.js/lib/languages/json'
import markdown from 'highlight.js/lib/languages/markdown'
import python from 'highlight.js/lib/languages/python'
import xml from 'highlight.js/lib/languages/xml'
import { computed } from 'vue'
import CopyButton from './CopyButton.vue'

hljs.registerLanguage('bash', bash)
hljs.registerLanguage('csharp', csharp)
hljs.registerLanguage('javascript', javascript)
hljs.registerLanguage('json', jsonLang)
hljs.registerLanguage('python', python)
hljs.registerLanguage('xml', xml)
hljs.registerLanguage('markdown', markdown)

const props = withDefaults(defineProps<{ code: string; language: string; maxHeight?: string; copy?: boolean; wrap?: boolean }>(), { copy: true })
// beyond this, highlighting costs more than it helps
const html = computed(() => (props.code.length > 400_000 ? null : hljs.highlight(props.code, { language: props.language }).value))
</script>

<template>
  <div class="group relative rounded-xl border border-line bg-surface-2/60">
    <!-- positioned by a wrapper: Button's own `relative` would win over an `absolute` passed to it -->
    <div v-if="copy" class="absolute top-2 right-2 z-10 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100">
      <CopyButton :text="code" class="bg-surface/80 backdrop-blur" />
    </div>
    <pre :class="['hljs overflow-auto p-3.5 text-[12.5px] leading-relaxed', wrap ? 'whitespace-pre-wrap break-all' : '']" :style="{ maxHeight }"><code v-if="html" v-html="html" /><code v-else>{{ code }}</code></pre>
  </div>
</template>
