<script setup lang="ts">
import { watchEffect } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import AppShell from './components/shell/AppShell.vue'
import { useSettings } from './stores/settings'

const { t, locale } = useI18n()
const settings = useSettings()
const route = useRoute()

watchEffect(() => {
  locale.value = settings.locale
  document.documentElement.lang = settings.locale === 'zh' ? 'zh-CN' : 'en'
  const page = route.meta.title && route.meta.title !== 'home' ? `${t(`nav.${route.meta.title}`)} · ` : ''
  document.title = `${page}SimdPaddleOCR`
})
</script>

<template>
  <AppShell>
    <RouterView v-slot="{ Component, route: r }">
      <KeepAlive :max="8" :include="['OcrPage', 'DocumentPage', 'TablePage', 'SealPage', 'UnwarpPage', 'BatchPage', 'DevelopersPage']">
        <component :is="Component" :key="r.name" />
      </KeepAlive>
    </RouterView>
  </AppShell>
</template>
