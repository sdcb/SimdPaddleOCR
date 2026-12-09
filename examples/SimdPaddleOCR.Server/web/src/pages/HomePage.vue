<script setup lang="ts">
import { ArrowRight, BookOpen, Cpu, FileText, Images, Lock, ScanLine, ScanText, Server, Stamp, Table2, Zap } from '@lucide/vue'
import { computed, ref, type Component } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import type { Mode } from '@/api/types'
import { useFileTarget } from '@/composables/useFileTarget'
import { backendLabel, formatDuration, formatMs } from '@/lib/format'
import { sampleUrl } from '@/lib/samples'
import { useServer } from '@/stores/server'
import { useSettings } from '@/stores/settings'
import { useUi } from '@/stores/ui'
import { useWorkbench } from '@/stores/workbench'
import HeroDemo from '@/components/home/HeroDemo.vue'
import Button from '@/components/ui/Button.vue'
import Segmented from '@/components/ui/Segmented.vue'
import DropZone from '@/components/workbench/DropZone.vue'

const { t } = useI18n()
const router = useRouter()
const server = useServer()
const settings = useSettings()
const ui = useUi()
const wb = useWorkbench()

const BATCH_STACK = ['layout.jpg', 'sample.jpg', 'table-wired.jpg']

interface Capability { mode: Mode; icon: Component; sample: string; accent: string; contain?: boolean }
const capabilities: Capability[] = [
  { mode: 'ocr', icon: ScanText, sample: 'sample.jpg', accent: 'from-indigo-500 to-violet-500' },
  { mode: 'document', icon: FileText, sample: 'layout.jpg', accent: 'from-sky-500 to-indigo-500' },
  { mode: 'table', icon: Table2, sample: 'table-wired.jpg', accent: 'from-emerald-500 to-teal-500', contain: true },
  { mode: 'seal', icon: Stamp, sample: 'seal.png', accent: 'from-pink-500 to-rose-500' },
  { mode: 'unwarp', icon: ScanLine, sample: 'unwarp.jpg', accent: 'from-amber-500 to-orange-500' },
]

const target = ref<Mode>('ocr')
const targets = computed(() => capabilities.map((c) => ({ value: c.mode, label: t(`nav.${c.mode}`) })))

async function openFiles(files: File[]) {
  const added = await wb.addFiles(files)
  await router.push(`/${target.value}`)
  if (added[0]) wb.open(target.value, added[0].id)
}
useFileTarget((files) => void openFiles(files))

async function trySample(c: Capability) {
  await router.push(`/${c.mode}`)
  try {
    await wb.openSample(c.mode, c.sample)
  } catch (e) {
    ui.toast('error', t('errors.sampleFailed'), e instanceof Error ? e.message : String(e))
  }
}

const sys = computed(() => server.system)
const highlights = [
  { icon: Lock, key: 'private' },
  { icon: Cpu, key: 'cpu' },
  { icon: Zap, key: 'fast' },
]
</script>

<template>
  <div class="h-full overflow-y-auto">
    <!-- hero -->
    <section class="relative isolate overflow-hidden border-b border-line">
      <div class="pointer-events-none absolute inset-0 -z-10">
        <div class="absolute -top-40 -left-32 size-[560px] animate-float rounded-full bg-[var(--glow-1)] blur-[100px]" />
        <div class="absolute top-20 right-[-10%] size-[480px] animate-float rounded-full bg-[var(--glow-2)] blur-[100px] [animation-delay:-5s]" />
        <div class="absolute bottom-[-30%] left-[30%] size-[520px] animate-float rounded-full bg-[var(--glow-3)] blur-[110px] [animation-delay:-9s]" />
        <div class="dot-grid absolute inset-0 [mask-image:radial-gradient(ellipse_at_center,black_30%,transparent_75%)]" />
      </div>
      <div class="mx-auto grid max-w-7xl items-center gap-12 px-5 pt-12 pb-16 sm:px-8 lg:grid-cols-[1.05fr_0.95fr] lg:pt-20 lg:pb-24">
        <div class="animate-fade-up">
          <span class="inline-flex items-center gap-2 rounded-full border border-line bg-surface/70 py-1 pr-3 pl-1 text-xs font-medium text-fg-2 shadow-card backdrop-blur">
            <span class="rounded-full bg-gradient-to-r from-accent to-accent-2 px-2 py-0.5 text-[11px] font-semibold text-white">{{ sys ? `v${sys.server.libraryVersion.split('+')[0]}` : 'v3' }}</span>
            {{ t('home.eyebrow') }}
          </span>
          <h1 class="mt-6 text-[2.25rem] leading-[1.08] font-semibold tracking-[-0.035em] text-balance sm:text-6xl">
            {{ t('home.title1') }}<br /><span class="text-gradient">{{ t('home.title2') }}</span>
          </h1>
          <p class="mt-6 max-w-xl text-[15.5px] leading-relaxed text-pretty text-fg-2 sm:text-[17px]">{{ t('home.subtitle') }}</p>
          <div class="mt-8 flex flex-wrap gap-3">
            <Button variant="primary" size="lg" @click="router.push('/ocr')">{{ t('home.start') }} <ArrowRight class="size-4" /></Button>
            <Button variant="secondary" size="lg" @click="router.push('/developers')"><BookOpen class="size-4" /> {{ t('home.api') }}</Button>
          </div>
          <ul class="mt-10 grid max-w-xl gap-4 sm:grid-cols-3">
            <li v-for="h in highlights" :key="h.key" class="flex gap-3">
              <span class="flex size-8 shrink-0 items-center justify-center rounded-lg border border-line bg-surface text-accent shadow-card"><component :is="h.icon" class="size-4" /></span>
              <span class="text-[13px] leading-snug"><span class="block font-semibold">{{ t(`home.hl.${h.key}`) }}</span><span class="text-fg-3">{{ t(`home.hl.${h.key}Sub`) }}</span></span>
            </li>
          </ul>
        </div>
        <div class="mx-auto w-full max-w-[460px] animate-fade-up [animation-delay:120ms] lg:max-w-none lg:pl-6">
          <HeroDemo />
        </div>
      </div>
    </section>

    <!-- drop -->
    <section class="mx-auto max-w-7xl px-5 py-14 sm:px-8">
      <div class="card overflow-hidden">
        <div class="flex flex-wrap items-center justify-between gap-4 border-b border-line px-5 py-4">
          <div>
            <h2 class="text-[15px] font-semibold tracking-tight">{{ t('home.dropTitle') }}</h2>
            <p class="mt-0.5 text-[13px] text-fg-3">{{ t('home.dropSub') }}</p>
          </div>
          <Segmented v-model="target" :options="targets" :label="t('home.dropTarget')" />
        </div>
        <DropZone compact multiple @files="openFiles" />
      </div>
    </section>

    <!-- capabilities -->
    <section class="mx-auto max-w-7xl px-5 pb-16 sm:px-8">
      <div class="mb-8 max-w-2xl">
        <h2 class="text-2xl font-semibold tracking-tight sm:text-[1.75rem]">{{ t('home.capTitle') }}</h2>
        <p class="mt-2 text-[15px] text-fg-2">{{ t('home.capSub') }}</p>
      </div>
      <div class="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
        <article v-for="(c, i) in capabilities" :key="c.mode" class="group card flex animate-fade-up flex-col overflow-hidden transition-all duration-300 hover:-translate-y-1 hover:shadow-pop" :style="{ animationDelay: `${i * 60}ms` }">
          <div class="relative h-44 overflow-hidden border-b border-line bg-surface-2">
            <img :src="sampleUrl(c.sample)" alt="" loading="lazy" :class="['size-full transition-transform duration-700 ease-out-expo group-hover:scale-[1.04]', c.contain ? 'bg-white object-contain p-4' : 'object-cover object-top']" />
            <div class="absolute inset-0 bg-gradient-to-t from-black/35 via-transparent to-transparent" />
            <span :class="['absolute bottom-3 left-3 flex size-9 items-center justify-center rounded-xl bg-gradient-to-br text-white shadow-pop', c.accent]"><component :is="c.icon" class="size-[18px]" /></span>
          </div>
          <div class="flex flex-1 flex-col p-5">
            <h3 class="text-[15px] font-semibold tracking-tight">{{ t(`nav.${c.mode}`) }}</h3>
            <p class="mt-1.5 flex-1 text-[13.5px] leading-relaxed text-fg-2">{{ t(`home.cap.${c.mode}`) }}</p>
            <div class="mt-5 flex items-center gap-2">
              <Button variant="primary" size="sm" @click="trySample(c)">{{ t('home.try') }}</Button>
              <Button variant="ghost" size="sm" @click="router.push(`/${c.mode}`)">{{ t('home.open') }} <ArrowRight class="size-3.5" /></Button>
            </div>
          </div>
        </article>
        <article class="group card flex animate-fade-up flex-col overflow-hidden transition-all duration-300 hover:-translate-y-1 hover:shadow-pop" :style="{ animationDelay: `${capabilities.length * 60}ms` }">
          <div class="relative h-44 overflow-hidden border-b border-line bg-gradient-to-br from-accent-soft via-surface-2 to-surface-2">
            <!-- a fanned stack of pages: the batch idea without a screenshot -->
            <img v-for="(f, k) in BATCH_STACK" :key="f" :src="sampleUrl(f)" alt="" loading="lazy"
              class="absolute top-6 left-1/2 h-36 w-28 rounded-lg border border-line bg-white object-cover object-top shadow-pop transition-transform duration-500 ease-out-expo"
              :style="{ transform: `translateX(calc(-50% + ${(k - 1) * 64}px)) rotate(${(k - 1) * 8}deg)`, zIndex: k === 1 ? 2 : 1 }" />
            <div class="absolute inset-0 bg-gradient-to-t from-black/25 via-transparent to-transparent" />
            <span class="absolute bottom-3 left-3 z-10 flex size-9 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 to-fuchsia-500 text-white shadow-pop"><Images class="size-[18px]" /></span>
          </div>
          <div class="flex flex-1 flex-col p-5">
            <h3 class="text-[15px] font-semibold tracking-tight">{{ t('nav.batch') }}</h3>
            <p class="mt-1.5 flex-1 text-[13.5px] leading-relaxed text-fg-2">{{ t('home.cap.batch') }}</p>
            <div class="mt-5 flex items-center gap-2">
              <Button variant="secondary" size="sm" @click="router.push('/batch')">{{ t('home.open') }} <ArrowRight class="size-3.5" /></Button>
            </div>
          </div>
        </article>
      </div>
    </section>

    <!-- this server -->
    <section class="border-t border-line bg-surface/50">
      <div class="mx-auto grid max-w-7xl gap-8 px-5 py-12 sm:px-8 lg:grid-cols-[1fr_2fr] lg:items-center">
        <div>
          <h2 class="flex items-center gap-2 text-lg font-semibold tracking-tight"><Server class="size-5 text-accent" /> {{ t('home.serverTitle') }}</h2>
          <p class="mt-2 text-[13.5px] text-fg-2">{{ t('home.serverSub') }}</p>
          <RouterLink to="/system" class="mt-4 inline-flex items-center gap-1 text-[13px] font-medium text-accent hover:underline">{{ t('home.serverMore') }} <ArrowRight class="size-3.5" /></RouterLink>
        </div>
        <dl v-if="sys" class="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div class="card p-4"><dt class="text-xs text-fg-3">{{ t('system.backend') }}</dt><dd class="mt-1 text-[15px] font-semibold">{{ backendLabel(sys.hardware.backend) }}</dd><dd class="mt-1 flex flex-wrap gap-1"><span v-for="i in sys.hardware.instructionSets" :key="i" class="rounded bg-accent-soft px-1.5 font-mono text-[10.5px] font-medium text-accent">{{ i }}</span></dd></div>
          <div class="card p-4"><dt class="text-xs text-fg-3">{{ t('system.cores') }}</dt><dd class="tabular mt-1 text-[15px] font-semibold">{{ sys.hardware.logicalCores }}</dd><dd class="mt-1 truncate text-[11px] text-fg-3" :title="sys.hardware.cpuName ?? ''">{{ sys.hardware.cpuName ?? sys.runtime.architecture }}</dd></div>
          <div class="card p-4"><dt class="text-xs text-fg-3">{{ t('system.avgLatency') }}</dt><dd class="tabular mt-1 text-[15px] font-semibold">{{ sys.gate.completed ? formatMs(sys.gate.averageMs) : '–' }}</dd><dd class="tabular mt-1 text-[11px] text-fg-3">{{ t('system.completedN', { n: sys.gate.completed }, sys.gate.completed) }}</dd></div>
          <div class="card p-4"><dt class="text-xs text-fg-3">{{ t('system.uptime') }}</dt><dd class="mt-1 text-[15px] font-semibold">{{ formatDuration(sys.server.uptimeSeconds, settings.locale) }}</dd><dd class="mt-1 text-[11px] text-fg-3">{{ t('status.models', { n: server.loadedCount }, server.loadedCount) }}</dd></div>
        </dl>
        <div v-else class="grid grid-cols-2 gap-3 sm:grid-cols-4"><div v-for="i in 4" :key="i" class="skeleton h-24 rounded-2xl" /></div>
      </div>
    </section>

    <footer class="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-5 py-8 text-xs text-fg-3 sm:px-8">
      <span>SimdPaddleOCR Server{{ sys ? ` ${sys.server.version}` : '' }} · Apache-2.0</span>
      <span class="flex items-center gap-1.5"><Lock class="size-3.5" /> {{ t('home.footerPrivacy') }}</span>
    </footer>
  </div>
</template>
