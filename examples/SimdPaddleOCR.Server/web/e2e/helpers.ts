import { expect, type Page } from '@playwright/test'

export const KEY_ORIGIN = 'http://127.0.0.1:5196'

/** Opens a workbench and runs one of its samples (sample buttons show the sample's name). */
export async function runSample(page: Page, path: string, sample: string) {
  await page.goto(path)
  await page.getByRole('button', { name: sample }).click()
}

/** The run-finished chip in the viewer shows the server time, e.g. "126 ms". */
export async function expectDone(page: Page) {
  await expect(page.locator('[data-viewer-ui]').getByText(/\d+(\.\d+)? m?s$/).first()).toBeVisible()
}

/** Pastes an image file the way a browser does for Ctrl+V. */
export async function pasteSample(page: Page, file: string) {
  await page.evaluate(async (name) => {
    const blob = await (await fetch(`/samples/${name}`)).blob()
    const data = new DataTransfer()
    data.items.add(new File([blob], name, { type: blob.type }))
    document.dispatchEvent(new ClipboardEvent('paste', { clipboardData: data, bubbles: true }))
  }, file)
}
