import { createPinia } from 'pinia'
import { createApp } from 'vue'
import { configureAuth } from './api/client'
import App from './App.vue'
import { i18n } from './i18n'
import { router } from './router'
import { useServer } from './stores/server'
import { useSettings } from './stores/settings'
import { useUi } from './stores/ui'
import './styles.css'

const app = createApp(App)
app.use(createPinia())
app.use(i18n)
app.use(router)

const settings = useSettings()
const ui = useUi()
configureAuth({
  key: () => settings.apiKey ?? undefined,
  onUnauthorized: (error) => ui.askKey(error),
})
useServer().startPolling()

app.mount('#app')
