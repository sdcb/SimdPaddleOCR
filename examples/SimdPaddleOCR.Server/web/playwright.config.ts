import { defineConfig, devices } from '@playwright/test'

// `npm run e2e` publishes the server to artifacts/server first; these start it twice: open, and with an API key.
// run from the publish folder: the content root (wwwroot/) is the working directory, as in the container
const serverDir = '../../../artifacts/server'
const PORT = 5197
const KEY_PORT = 5196
export const API_KEY = 'e2e-key'

function serve(port: number, extra = '') {
  return {
    command: `dotnet SimdPaddleOCR.Server.dll --urls http://127.0.0.1:${port} --OCR:Backend=Cpu --OCR:Preload=tiny ${extra}`.trim(),
    cwd: serverDir,
    url: `http://127.0.0.1:${port}/health/ready`,
    reuseExistingServer: !process.env.CI,
    timeout: 180_000,
    stdout: 'ignore' as const,
    stderr: 'pipe' as const,
  }
}

// Edge ships with Windows and the GitHub Ubuntu runners; PW_CHANNEL=chromium uses Playwright's own build instead.
const channel = process.env.PW_CHANNEL === 'chromium' ? undefined : (process.env.PW_CHANNEL ?? 'msedge')

export default defineConfig({
  testDir: 'e2e',
  timeout: 60_000,
  expect: { timeout: 20_000 },
  fullyParallel: true,
  workers: process.env.CI ? 2 : 4,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    channel,
    locale: 'en-US',
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'app', testIgnore: /screenshots\.spec\.ts/, use: { ...devices['Desktop Chrome'], channel } },
    { name: 'screenshots', testMatch: /screenshots\.spec\.ts/, use: { channel } },
  ],
  webServer: [serve(PORT), serve(KEY_PORT, `--OCR:ApiKey=${API_KEY}`)],
})
