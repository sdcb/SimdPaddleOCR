import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { ApiError, getJson, postJson } from '@/api/client'
import type { ModelInfo, ModelsResponse, SystemResponse } from '@/api/types'

export type ServerStatus = 'connecting' | 'online' | 'starting' | 'offline' | 'locked'

export const useServer = defineStore('server', () => {
  const system = ref<SystemResponse | null>(null)
  const models = ref<ModelsResponse | null>(null)
  const status = ref<ServerStatus>('connecting')
  const loading = ref(new Set<string>())

  async function refresh(): Promise<void> {
    try {
      const [s, m] = await Promise.all([
        getJson<SystemResponse>('/api/v1/system', { prompt: false }),
        getJson<ModelsResponse>('/api/v1/models', { prompt: false }),
      ])
      system.value = s
      models.value = m
      status.value = s.server.ready ? 'online' : 'starting'
    } catch (e) {
      status.value = e instanceof ApiError && e.status === 401 ? 'locked' : 'offline'
    }
  }

  async function refreshSystem(): Promise<void> {
    try {
      system.value = await getJson<SystemResponse>('/api/v1/system', { prompt: false })
      status.value = system.value.server.ready ? 'online' : 'starting'
    } catch (e) {
      status.value = e instanceof ApiError && e.status === 401 ? 'locked' : 'offline'
    }
  }

  async function loadModel(id: string): Promise<ModelInfo> {
    loading.value = new Set([...loading.value, id])
    try {
      const info = await postJson<ModelInfo>(`/api/v1/models/${encodeURIComponent(id)}/load`)
      if (models.value) models.value.models = models.value.models.map((m) => (m.id === id ? info : m))
      return info
    } finally {
      const next = new Set(loading.value)
      next.delete(id)
      loading.value = next
    }
  }

  let timer: ReturnType<typeof setInterval> | undefined
  function startPolling(ms = 15_000) {
    void refresh()
    clearInterval(timer)
    timer = setInterval(() => {
      if (document.visibilityState === 'visible') void refresh()
    }, ms)
  }

  const loadedCount = computed(() => models.value?.models.filter((m) => m.status === 'loaded').length ?? 0)
  const defaults = computed(() => models.value?.defaults ?? { model: 'tiny', language: 'zh', orientation: false })

  return { system, models, status, loading, refresh, refreshSystem, loadModel, startPolling, loadedCount, defaults }
})
