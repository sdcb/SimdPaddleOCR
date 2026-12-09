// Same rules as DocumentMarkdown.JoinLines on the server.
const isCjk = (c: string) => {
  const n = c.charCodeAt(0)
  return (n >= 0x2e80 && n <= 0x9fff) || (n >= 0xac00 && n <= 0xd7af) || (n >= 0xf900 && n <= 0xfaff) || (n >= 0xff00 && n <= 0xffef) || (n >= 0x3000 && n <= 0x303f)
}
const isLetter = (c: string) => /\p{L}/u.test(c)
const isLower = (c: string) => /\p{Ll}/u.test(c)

/** Joins the OCR lines of one block: no space between CJK characters, a space otherwise; "per-" + "formed" → "performed". */
export function joinLines(text: string): string {
  let out = ''
  for (const line of text.split('\n').map((l) => l.trim()).filter(Boolean)) {
    if (out.length > 1 && out.endsWith('-') && isLetter(out[out.length - 2]!) && isLower(line[0]!)) out = out.slice(0, -1)
    else if (out.length > 0 && !(isCjk(out[out.length - 1]!) && isCjk(line[0]!))) out += ' '
    out += line
  }
  return out
}
