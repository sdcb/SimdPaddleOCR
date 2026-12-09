import { test, type Page } from '@playwright/test'
import { expectDone } from './helpers'

/**
 * Every page in English and Chinese, light and dark, desktop and phone, for a person to look through
 * (uploaded by CI as an artifact; not compared pixel by pixel). Timings are masked.
 */
interface Shot { name: string; path: string; sample?: Record<'en' | 'zh', string> }

const SHOTS: Shot[] = [
  { name: 'home', path: '/' },
  { name: 'ocr', path: '/ocr', sample: { en: 'Product label', zh: '商品标签' } },
  { name: 'document', path: '/document', sample: { en: 'Research paper', zh: '学术论文' } },
  { name: 'table', path: '/table', sample: { en: 'Ruled table', zh: '有框线表格' } },
  { name: 'seal', path: '/seal', sample: { en: 'Invoice seal', zh: '发票印章' } },
  { name: 'unwarp', path: '/unwarp', sample: { en: 'Curved photo', zh: '弯曲的照片' } },
  { name: 'ocr-empty', path: '/ocr' },
  { name: 'batch', path: '/batch' },
  { name: 'history', path: '/history' },
  { name: 'system', path: '/system' },
  { name: 'developers', path: '/developers' },
  { name: 'not-found', path: '/no-such-page' },
]

const LOCALES = [['en', 'en-US'], ['zh', 'zh-CN']] as const
const THEMES = ['light', 'dark'] as const
const VIEWPORTS = [['desktop', { width: 1440, height: 900 }], ['phone', { width: 390, height: 844 }]] as const

async function settle(page: Page) {
  await page.waitForLoadState('networkidle')
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(700) // entrance animations
}

for (const [lang, locale] of LOCALES) {
  for (const theme of THEMES) {
    for (const [device, viewport] of VIEWPORTS) {
      test.describe(`${lang} ${theme} ${device}`, () => {
        test.use({ locale, colorScheme: theme, viewport, deviceScaleFactor: device === 'phone' ? 2 : 1, isMobile: device === 'phone', hasTouch: device === 'phone' })

        for (const shot of SHOTS) {
          test(shot.name, async ({ page }) => {
            await page.addInitScript((t) => localStorage.setItem('spo.theme', t), theme)
            await page.goto(shot.path)
            if (shot.sample) {
              await page.getByRole('button', { name: shot.sample[lang] }).click()
              await expectDone(page)
            }
            await settle(page)
            await page.screenshot({
              path: `test-results/screenshots/${shot.name}-${lang}-${theme}-${device}.png`,
              mask: [page.locator('[data-timing]')],
              maskColor: 'rgba(128, 128, 128, 0.35)',
              animations: 'disabled',
            })
          })
        }
      })
    }
  }
}
