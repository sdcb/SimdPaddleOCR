<script setup lang="ts">
import { useId } from 'vue'

// one id per instance: a gradient defined inside a hidden (display: none) copy does not paint the others
const gradient = useId()
</script>

<template>
  <svg viewBox="0 0 64 64" aria-hidden="true">
    <defs>
      <linearGradient :id="gradient" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="#6366f1" /><stop offset="0.55" stop-color="#8b5cf6" /><stop offset="1" stop-color="#06b6d4" />
      </linearGradient>
    </defs>
    <rect width="64" height="64" rx="16" :fill="`url(#${gradient})`" />
    <path d="M18 24v-6h8M46 18h-8M18 40v6h8M46 46h-8M46 24v-6M46 40v6" stroke="#fff" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" fill="none" />
    <rect x="23" y="27" width="18" height="3.5" rx="1.75" fill="#fff" />
    <rect x="23" y="34" width="11" height="3.5" rx="1.75" fill="#fff" opacity=".7" />
  </svg>
</template>
