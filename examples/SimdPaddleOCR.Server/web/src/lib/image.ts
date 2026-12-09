export interface LoadedImage {
  bitmap: ImageBitmap
  width: number
  height: number
}

export const ACCEPT = 'image/png,image/jpeg,image/webp,image/bmp,image/gif,image/tiff,.tif,.tiff,.jpg,.jpeg,.png,.webp,.bmp'

const EXT = /\.(png|jpe?g|webp|bmp|gif|tiff?)$/i

export function isImageFile(file: File): boolean {
  return file.type.startsWith('image/') || EXT.test(file.name)
}

/** Decodes with EXIF orientation applied, the same way the server reads the upload. */
export async function loadImage(blob: Blob): Promise<LoadedImage> {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' })
  return { bitmap, width: bitmap.width, height: bitmap.height }
}

export function canvasOf(width: number, height: number): HTMLCanvasElement {
  const c = document.createElement('canvas')
  c.width = Math.max(1, Math.round(width))
  c.height = Math.max(1, Math.round(height))
  return c
}

export function canvasToBlob(canvas: HTMLCanvasElement, type = 'image/png', quality?: number): Promise<Blob> {
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('canvas.toBlob failed'))), type, quality),
  )
}

/** A JPEG no larger than maxSide on its long edge. */
export async function thumbnail(source: CanvasImageSource & { width: number; height: number }, maxSide = 1600, quality = 0.82): Promise<Blob> {
  const s = Math.min(1, maxSide / Math.max(source.width, source.height))
  const c = canvasOf(source.width * s, source.height * s)
  const ctx = c.getContext('2d')!
  ctx.imageSmoothingQuality = 'high'
  ctx.fillStyle = '#fff'
  ctx.fillRect(0, 0, c.width, c.height)
  ctx.drawImage(source, 0, 0, c.width, c.height)
  return canvasToBlob(c, 'image/jpeg', quality)
}

export function base64ToBlob(data: string, type: string): Blob {
  const bin = atob(data)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  return new Blob([bytes], { type })
}

export function imagesFromClipboard(e: ClipboardEvent): File[] {
  const files: File[] = []
  for (const item of e.clipboardData?.items ?? []) {
    if (item.kind !== 'file') continue
    const f = item.getAsFile()
    if (f && isImageFile(f)) files.push(f.name ? f : new File([f], `pasted.${f.type.split('/')[1] ?? 'png'}`, { type: f.type }))
  }
  return files
}

function readEntry(entry: FileSystemEntry): Promise<File[]> {
  if (entry.isFile) {
    return new Promise((resolve) => (entry as FileSystemFileEntry).file((f) => resolve([f]), () => resolve([])))
  }
  if (!entry.isDirectory) return Promise.resolve([])
  const reader = (entry as FileSystemDirectoryEntry).createReader()
  return new Promise((resolve) => {
    const all: Promise<File[]>[] = []
    const next = () =>
      reader.readEntries(
        (batch) => {
          if (!batch.length) return void Promise.all(all).then((r) => resolve(r.flat()))
          for (const e of batch) all.push(readEntry(e))
          next() // directories are read in chunks of 100
        },
        () => resolve([]),
      )
    next()
  })
}

/** Image files of a drop, including those inside dropped folders, by name. */
export async function filesFromDrop(dt: DataTransfer): Promise<File[]> {
  const entries = [...dt.items].map((i) => (i.kind === 'file' ? i.webkitGetAsEntry?.() : null))
  let files: File[]
  if (entries.some((e) => e?.isDirectory)) files = (await Promise.all(entries.filter((e) => !!e).map(readEntry))).flat()
  else files = [...dt.files]
  return files.filter(isImageFile).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }))
}
