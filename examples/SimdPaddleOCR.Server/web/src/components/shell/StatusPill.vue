<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink } from 'vue-router'
import { useI18n } from 'vue-i18n'
import { useServer } from '@/stores/server'
import { useUi } from '@/stores/ui'
import { backendLabel } from '@/lib/format'

const { t } = useI18n()
const server = useServer()
const ui = useUi()

const tone = computed(() => ({ online: 'bg-success', starting: 'bg-warning', connecting: 'bg-fg-3', offline: 'bg-danger', locked: 'bg-warning' })[server.status])
const isa = computed(() => server.system?.hardware.instructionSets[0])
const backend = computed(() => server.system?.hardware.backend)
const gate = computed(() => server.system?.gate)
</script>

<template>
  <component :is="server.status === 'locked' ? 'button' : RouterLink" :to="server.status === 'locked' ? undefined : '/system'" type="button"
    class="group flex h-8 items-center gap-2 rounded-full border border-line bg-surface pr-3 pl-2.5 text-xs font-medium text-fg-2 shadow-card transition-colors hover:border-line-strong hover:text-fg"
    @click="server.status === 'locked' && ui.askKey()">
    <span class="relative flex size-2">
      <span v-if="server.status === 'online' && gate && gate.active > 0" :class="[tone, 'absolute inset-0 animate-ping rounded-full opacity-70']" />
      <span v-if="server.status === 'starting' || server.status === 'connecting'" :class="[tone, 'absolute inset-0 animate-pulse rounded-full']" />
      <span :class="[tone, 'relative size-2 rounded-full']" />
    </span>
    <span>{{ t(`status.${server.status}`) }}</span>
    <template v-if="server.status === 'online' && server.system">
      <span class="hidden h-3 w-px bg-line-strong sm:block" />
      <span class="hidden font-mono text-[11px] text-fg-3 sm:inline">{{ backendLabel(backend) }}{{ isa ? ` · ${isa}` : '' }}</span>
      <span class="hidden h-3 w-px bg-line-strong md:block" />
      <span class="hidden text-fg-3 md:inline">{{ t('status.models', { n: server.loadedCount }, server.loadedCount) }}</span>
      <template v-if="gate && (gate.active || gate.queued)">
        <span class="hidden h-3 w-px bg-line-strong sm:block" />
        <span class="tabular hidden whitespace-nowrap text-accent sm:inline">{{ t('status.busy', { active: gate.active, queued: gate.queued }) }}</span>
      </template>
    </template>
  </component>
</template>
