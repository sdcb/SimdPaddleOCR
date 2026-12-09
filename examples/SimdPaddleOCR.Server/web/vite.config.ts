/// <reference types="vitest/config" />
import { fileURLToPath, URL } from 'node:url'
import tailwindcss from '@tailwindcss/vite'
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

// `npm run dev` serves the app with HMR and forwards the API to a server started with
// `dotnet run -p:WebBuild=false` (http://localhost:5180), so the browser sees one origin.
const server = process.env.SERVER_URL ?? 'http://localhost:5180'
// '/openapi/' with the slash: /openapi.json is the snapshot in this folder, imported by the API page
const proxied = ['/api/', '/openapi/', '/scalar', '/health/', '/samples/']

export default defineConfig({
  plugins: [vue(), tailwindcss()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  build: {
    outDir: '../wwwroot',
    emptyOutDir: true,
    target: 'es2022',
  },
  server: {
    proxy: Object.fromEntries(proxied.map((p) => [p, { target: server, changeOrigin: true }])),
  },
  test: {
    environment: 'happy-dom',
    include: ['tests/**/*.test.ts'],
  },
})
