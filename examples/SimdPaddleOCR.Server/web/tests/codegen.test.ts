import { describe, expect, it } from 'vitest'
import { generate, type Request } from '@/lib/codegen'

const base: Request = {
  origin: 'http://10.0.0.5:8080', path: '/api/v1/ocr', fileName: 'scan.jpg',
  fields: [['model', 'small'], ['allowedCharacters', "0-9 it's"]], apiKey: true, print: 'text',
}

describe('codegen', () => {
  it('curl sends fields as literal strings and quotes for the shell', () => {
    const s = generate('curl', base)
    expect(s).toContain('curl -X POST http://10.0.0.5:8080/api/v1/ocr')
    expect(s).toContain('-H "X-API-Key: $OCR_API_KEY"')
    expect(s).toContain('-F file=@scan.jpg')
    expect(s).toContain('--form-string model=small')
    expect(s).toContain(`--form-string 'allowedCharacters=0-9 it'\\''s'`)
    expect(generate('curl', { ...base, print: null, apiKey: false })).toMatch(/-o unwarped\.png$/)
  })

  it('python posts the file and prints the member', () => {
    const s = generate('python', base)
    expect(s.startsWith('import os\nimport requests')).toBe(true)
    expect(s).toContain('data={"model": "small", "allowedCharacters": "0-9 it\'s"}')
    expect(s).toContain('print(response.json()["text"])')
  })

  it('C# builds a multipart form', () => {
    const s = generate('csharp', { ...base, apiKey: false })
    expect(s).toContain('BaseAddress = new Uri("http://10.0.0.5:8080")')
    expect(s).toContain('{ new StringContent("small"), "model" },')
    expect(s).toContain('PostAsync("/api/v1/ocr", form)')
    expect(s).not.toContain('X-API-Key')
  })

  it('JavaScript escapes quotes', () => {
    const s = generate('javascript', base)
    expect(s).toContain("form.append('allowedCharacters', '0-9 it\\'s')")
    expect(s).toContain('console.log(result.text)')
    expect(generate('javascript', { ...base, print: null })).toContain('await response.blob()')
  })
})
