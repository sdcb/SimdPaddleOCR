<script setup lang="ts">
import { Download } from '@lucide/vue'
import { useI18n } from 'vue-i18n'
import Button from '../ui/Button.vue'
import Menu, { type MenuGroup } from '../ui/Menu.vue'

defineProps<{ groups: MenuGroup[] }>()
const { t } = useI18n()
</script>

<template>
  <Menu :groups="groups">
    <Button size="sm" variant="secondary"><Download class="size-3.5" /> {{ t('export.title') }}</Button>
  </Menu>
</template>
