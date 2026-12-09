export type Language = 'curl' | 'python' | 'csharp' | 'javascript'

export const LANGUAGES: { id: Language; label: string; hljs: string }[] = [
  { id: 'curl', label: 'cURL', hljs: 'bash' },
  { id: 'python', label: 'Python', hljs: 'python' },
  { id: 'csharp', label: 'C#', hljs: 'csharp' },
  { id: 'javascript', label: 'JavaScript', hljs: 'javascript' },
]

export interface Request {
  /** e.g. http://10.0.0.5:8080 */
  origin: string
  /** e.g. /api/v1/ocr */
  path: string
  fileName: string
  fields: [string, string][]
  apiKey: boolean
  /** Member of the JSON response worth printing; null for a binary response. */
  print: string | null
}

/** What each endpoint's sample prints. */
export const PRINT: Record<string, string | null> = {
  ocr: 'text', document: 'markdown', layout: 'regions', table: 'html', seal: 'text', unwarp: null,
  orientation: 'degrees', detect: 'boxes', classify: 'angle', recognize: 'text',
}

const q = (s: string) => JSON.stringify(s)
const sh = (s: string) => (/^[\w@%+=:,./-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`)

function curl(r: Request): string {
  const lines = [`curl -X POST ${sh(r.origin + r.path)}`]
  if (r.apiKey) lines.push(`-H "X-API-Key: $OCR_API_KEY"`)
  lines.push(`-F ${sh(`file=@${r.fileName}`)}`)
  for (const [k, v] of r.fields) lines.push(`--form-string ${sh(`${k}=${v}`)}`)
  if (r.print === null) lines.push(`-o unwarped.png`)
  return lines.join(' \\\n  ')
}

function python(r: Request): string {
  const out = ['import requests']
  if (r.apiKey) out.unshift('import os')
  out.push('', `with open(${q(r.fileName)}, "rb") as f:`, '    response = requests.post(', `        ${q(r.origin + r.path)},`, '        files={"file": f},')
  if (r.fields.length) out.push(`        data={${r.fields.map(([k, v]) => `${q(k)}: ${q(v)}`).join(', ')}},`)
  if (r.apiKey) out.push('        headers={"X-API-Key": os.environ["OCR_API_KEY"]},')
  out.push('    )', 'response.raise_for_status()')
  if (r.print === null) out.push('', 'with open("unwarped.png", "wb") as f:', '    f.write(response.content)')
  else out.push(`print(response.json()[${q(r.print)}])`)
  return out.join('\n')
}

function csharp(r: Request): string {
  const out: string[] = []
  if (r.print !== null) out.push('using System.Text.Json;', '')
  out.push(`using HttpClient http = new() { BaseAddress = new Uri(${q(r.origin)}) };`)
  if (r.apiKey) out.push('http.DefaultRequestHeaders.Add("X-API-Key", Environment.GetEnvironmentVariable("OCR_API_KEY"));')
  out.push('using MultipartFormDataContent form = new()', '{', `    { new StreamContent(File.OpenRead(${q(r.fileName)})), "file", ${q(r.fileName)} },`)
  for (const [k, v] of r.fields) out.push(`    { new StringContent(${q(v)}), ${q(k)} },`)
  out.push('};', `using HttpResponseMessage response = await http.PostAsync(${q(r.path)}, form);`, 'response.EnsureSuccessStatusCode();')
  if (r.print === null) out.push('await File.WriteAllBytesAsync("unwarped.png", await response.Content.ReadAsByteArrayAsync());')
  else {
    out.push('using JsonDocument result = JsonDocument.Parse(await response.Content.ReadAsStreamAsync());')
    out.push(`Console.WriteLine(result.RootElement.GetProperty(${q(r.print)}));`)
  }
  return out.join('\n')
}

const js = (s: string) => `'${s.replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/\n/g, '\\n')}'`

function javascript(r: Request): string {
  const out = ['const form = new FormData()', `form.append('file', file) // a File or Blob, e.g. input.files[0]`]
  for (const [k, v] of r.fields) out.push(`form.append(${js(k)}, ${js(v)})`)
  out.push('', `const response = await fetch(${js(r.origin + r.path)}, {`, `  method: 'POST',`, '  body: form,')
  if (r.apiKey) out.push(`  headers: { 'X-API-Key': apiKey },`)
  out.push('})', 'if (!response.ok) throw new Error((await response.json()).detail)')
  if (r.print === null) out.push('const unwarped = await response.blob() // image/png')
  else out.push('const result = await response.json()', `console.log(result.${r.print})`)
  return out.join('\n')
}

export function generate(language: Language, r: Request): string {
  switch (language) {
    case 'curl': return curl(r)
    case 'python': return python(r)
    case 'csharp': return csharp(r)
    case 'javascript': return javascript(r)
  }
}
