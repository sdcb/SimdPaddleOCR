import { expect, test } from '@playwright/test'
import { API_KEY } from '../playwright.config'
import { expectDone, KEY_ORIGIN, pasteSample, runSample } from './helpers'

test.describe('home', () => {
  test('analyzes the hero page live and runs a sample from a card', async ({ page }) => {
    await page.goto('/')
    await expect(page.getByRole('heading', { level: 1 })).toContainText('Read every document')
    await expect(page.getByText(/Analyzed live on this server: \d+ regions in/)).toBeVisible()

    const card = page.locator('article', { has: page.getByRole('heading', { name: 'Text recognition' }) })
    await card.getByRole('button', { name: 'Try the sample' }).click()
    await expect(page).toHaveURL(/\/ocr$/)
    await expect(page.getByRole('listitem').filter({ hasText: '纯臻营养护发素' }).first()).toBeVisible()
  })

  test('shows the server status', async ({ page }) => {
    await page.goto('/')
    await expect(page.getByRole('banner').getByText('Online')).toBeVisible()
  })
})

test.describe('workbenches', () => {
  test('text recognition: lines, search and export menu', async ({ page }) => {
    await runSample(page, '/ocr', 'Product label')
    await expectDone(page)
    const lines = page.locator('[data-line]')
    await expect(lines.first()).toContainText('纯臻营养护发素')
    expect(await lines.count()).toBeGreaterThan(10)

    await page.getByPlaceholder('Search text').fill('ODM')
    await expect(lines).not.toHaveCount(0)
    for (const text of await lines.allTextContents()) expect(text).toContain('ODM')

    await page.getByRole('button', { name: 'Export' }).click()
    await expect(page.getByRole('menuitem', { name: 'Text (.txt)' })).toBeVisible()
  })

  test('document parsing: regions in reading order and Markdown', async ({ page }) => {
    await runSample(page, '/document', 'Research paper')
    await expectDone(page)
    await expect(page.getByText('Learning Curve').first()).toBeVisible()
    await page.getByRole('tab', { name: /Markdown/ }).click()
    await expect(page.getByRole('heading', { name: 'Learning Curve' })).toBeVisible()
  })

  test('tables: the rendered table has the recognized cells', async ({ page }) => {
    await runSample(page, '/table', 'Ruled table')
    await expectDone(page)
    await expect(page.getByRole('cell', { name: 'Ingcubic' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Copy for Excel' })).toBeVisible()
  })

  test('seals: reads the curved text', async ({ page }) => {
    await runSample(page, '/seal', 'Invoice seal')
    await expectDone(page)
    await expect(page.getByText('发票专用章')).toBeVisible()
  })

  test('unwarp: compares and hands the page to OCR', async ({ page }) => {
    await runSample(page, '/unwarp', 'Curved photo')
    await expectDone(page)
    await expect(page.getByRole('button', { name: 'PNG (lossless)' })).toBeVisible()
    await page.getByRole('button', { name: 'Recognize text' }).click()
    await expect(page).toHaveURL(/\/ocr$/)
    await expect(page.locator('[data-line]').first()).toBeVisible()
  })

  test('a pasted image opens in the current workbench', async ({ page }) => {
    await page.goto('/seal')
    await pasteSample(page, 'seal.png')
    await expectDone(page)
    await expect(page.getByText('发票专用章')).toBeVisible()
  })

  test('a pasted image on a page without a workbench goes to text recognition', async ({ page }) => {
    await page.goto('/system')
    await pasteSample(page, 'sample.jpg')
    await expect(page).toHaveURL(/\/ocr$/)
    await expect(page.locator('[data-line]').first()).toContainText('纯臻营养护发素')
  })
})

test('batch: runs every sample, cancels and retries', async ({ page }) => {
  await page.goto('/batch')
  const parallel = page.getByRole('group', { name: 'In parallel' })
  await parallel.getByRole('button', { name: '1', exact: true }).click()
  await page.getByRole('button', { name: 'Try with the sample images' }).click()
  await page.getByRole('button', { name: 'Cancel all' }).click()
  await expect(page.getByText('Canceled').first()).toBeVisible()

  await parallel.getByRole('button', { name: '4', exact: true }).click()
  await page.getByRole('button', { name: 'Retry failed' }).click()
  await expect(page.getByText('8 of 8 finished')).toBeVisible({ timeout: 60_000 })
  await expect(page.getByRole('button', { name: 'Download zip' })).toBeEnabled()

  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download zip' }).click()
  expect((await download).suggestedFilename()).toMatch(/\.zip$/)
})

test('history: a run survives a reload and replays without running again', async ({ page }) => {
  await runSample(page, '/ocr', 'Product label')
  await expectDone(page)
  await page.goto('/history')
  await page.reload()
  const card = page.getByRole('listitem').filter({ hasText: 'sample.jpg' })
  await expect(card).toBeVisible()

  let posted = false
  page.on('request', (r) => { if (r.method() === 'POST' && r.url().includes('/api/v1/')) posted = true })
  await card.click()
  await expect(page).toHaveURL(/\/ocr$/)
  await expect(page.getByText('From history')).toBeVisible()
  await expect(page.locator('[data-line]').first()).toContainText('纯臻营养护发素')
  expect(posted).toBe(false)
})

test('system: loads a model from the catalog', async ({ page }) => {
  await page.goto('/system')
  const row = page.getByRole('row').filter({ hasText: 'PP-OCRv6 small' })
  await expect(row).toBeVisible()
  const load = row.getByRole('button', { name: 'Load' })
  if (await load.isVisible()) await load.click()
  await expect(row.getByText('Loaded')).toBeVisible({ timeout: 60_000 })
})

test.describe('API key', () => {
  test('asks for the key, rejects a wrong one and continues with the right one', async ({ page }) => {
    await page.goto(`${KEY_ORIGIN}/ocr`)
    await expect(page.getByRole('banner').getByText('API key needed')).toBeVisible()
    await page.getByRole('button', { name: 'Product label' }).click()

    const dialog = page.getByRole('dialog', { name: 'API key' })
    await expect(dialog).toBeVisible()
    await dialog.getByPlaceholder('Paste the key').fill('wrong')
    await dialog.getByRole('button', { name: 'Save and continue' }).click()
    await expect(dialog.getByText('That key was not accepted')).toBeVisible()

    await dialog.getByPlaceholder('Paste the key').fill(API_KEY)
    await dialog.getByRole('button', { name: 'Save and continue' }).click()
    await expect(dialog).toBeHidden()
    await expect(page.locator('[data-line]').first()).toContainText('纯臻营养护发素')
    await expect(page.getByRole('banner').getByText('Online')).toBeVisible()
  })
})

test.describe('language', () => {
  for (const [locale, nav] of [['zh-TW', '文字识别'], ['zh-CN', '文字识别'], ['ja-JP', 'Text recognition'], ['de-DE', 'Text recognition']] as const) {
    test(`${locale} → ${nav}`, async ({ browser }) => {
      const context = await browser.newContext({ locale })
      const page = await context.newPage()
      await page.goto('/')
      await expect(page.getByRole('navigation').getByRole('link', { name: nav })).toBeVisible()
      await context.close()
    })
  }

  test('switching is remembered', async ({ page }) => {
    await page.goto('/')
    await page.getByRole('button', { name: 'Language' }).click()
    await expect(page.getByRole('navigation').getByRole('link', { name: '文字识别' })).toBeVisible()
    await page.reload()
    await expect(page.getByRole('navigation').getByRole('link', { name: '文字识别' })).toBeVisible()
    await expect(page.locator('html')).toHaveAttribute('lang', 'zh-CN')
  })
})

test('dark mode toggles and is remembered', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' })
  await page.goto('/')
  await expect(page.locator('html')).not.toHaveClass(/dark/)
  await page.getByRole('button', { name: 'Theme' }).click()
  await expect(page.locator('html')).toHaveClass(/dark/)
  await page.reload()
  await expect(page.locator('html')).toHaveClass(/dark/)
})

test('unknown routes show the app, unknown API paths a problem document', async ({ page, request }) => {
  await page.goto('/no/such/page')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  const r = await request.get('/api/v1/nope')
  expect(r.status()).toBe(404)
  expect(r.headers()['content-type']).toContain('application/problem+json')
})

test.describe('phone', () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true })

  test('opens the navigation drawer and runs a sample', async ({ page }) => {
    await page.goto('/')
    await page.getByRole('button', { name: 'Open navigation' }).click()
    await page.getByRole('navigation').getByRole('link', { name: 'Seals' }).click()
    await expect(page).toHaveURL(/\/seal$/)
    await page.getByRole('button', { name: 'Invoice seal' }).click()
    await expect(page.getByText('发票专用章')).toBeVisible()
  })
})
