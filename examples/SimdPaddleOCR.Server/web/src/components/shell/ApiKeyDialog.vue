<script setup lang="ts">
import { KeyRound } from '@lucide/vue'
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useServer } from '@/stores/server'
import { useSettings } from '@/stores/settings'
import { useUi } from '@/stores/ui'
import Button from '../ui/Button.vue'
import Dialog from '../ui/Dialog.vue'

const { t } = useI18n()
const ui = useUi()
const settings = useSettings()
const server = useServer()
const key = ref('')
const remember = ref(settings.rememberKey)
const show = ref(false)

watch(() => ui.keyDialog, (open) => {
  if (open) {
    key.value = settings.apiKey ?? ''
    remember.value = settings.rememberKey
  }
})

const open = computed({
  get: () => ui.keyDialog,
  set: (v) => !v && ui.closeKey(false),
})

function save() {
  const value = key.value.trim()
  if (!value) return
  settings.setApiKey(value, remember.value)
  ui.closeKey(true)
  void server.refresh()
}

function forget() {
  settings.setApiKey(null, false)
  key.value = ''
  void server.refresh()
}
</script>

<template>
  <Dialog v-model:open="open" :title="t('apiKey.title')" :description="t('apiKey.description')">
    <form class="space-y-4" @submit.prevent="save">
      <p v-if="ui.keyError === 'invalid'" class="rounded-lg bg-danger-soft px-3 py-2 text-[13px] text-danger">{{ t('apiKey.invalid') }}</p>
      <div class="flex h-10 items-center gap-2 rounded-xl border border-line bg-surface-2 px-3 focus-within:border-accent focus-within:shadow-[0_0_0_3px_var(--color-accent-soft)]">
        <KeyRound class="size-4 text-fg-3" />
        <input v-model="key" :type="show ? 'text' : 'password'" autocomplete="off" spellcheck="false" autofocus :placeholder="t('apiKey.placeholder')"
          class="w-full bg-transparent font-mono text-[13px] outline-none placeholder:font-sans placeholder:text-fg-3" />
        <button type="button" class="text-xs text-fg-3 hover:text-fg" @click="show = !show">{{ show ? t('apiKey.hide') : t('apiKey.show') }}</button>
      </div>
      <label class="flex items-center gap-2 text-[13px] text-fg-2">
        <input v-model="remember" type="checkbox" class="size-4 accent-[var(--color-accent)]" /> {{ t('apiKey.remember') }}
      </label>
      <p class="text-xs text-fg-3">{{ remember ? t('apiKey.rememberNote') : t('apiKey.sessionNote') }}</p>
      <div class="flex items-center gap-2 pt-1">
        <Button v-if="settings.apiKey" variant="ghost" size="sm" @click="forget">{{ t('apiKey.forget') }}</Button>
        <div class="flex-1" />
        <Button variant="secondary" @click="ui.closeKey(false)">{{ t('common.cancel') }}</Button>
        <Button variant="primary" type="submit" :disabled="!key.trim()">{{ t('apiKey.save') }}</Button>
      </div>
    </form>
  </Dialog>
</template>
