<script setup lang="ts">
import { ArrowLeft } from '@lucide/vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import Button from '@/components/ui/Button.vue'

const { t } = useI18n()
const router = useRouter()
</script>

<template>
  <div class="flex h-full flex-col items-center justify-center p-8 text-center">
    <p class="text-gradient text-7xl font-semibold tracking-tighter">404</p>
    <h1 class="mt-4 text-lg font-semibold">{{ t('notFound.title') }}</h1>
    <p class="mt-1.5 text-[13px] text-fg-3">{{ t('notFound.body') }}</p>
    <Button class="mt-6" variant="primary" @click="router.push('/')"><ArrowLeft class="size-4" /> {{ t('notFound.home') }}</Button>
  </div>
</template>
