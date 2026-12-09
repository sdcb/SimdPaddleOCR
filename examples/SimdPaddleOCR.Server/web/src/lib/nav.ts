import { Activity, Code2, FileText, History, House, Images, ScanLine, ScanText, Stamp, Table2 } from '@lucide/vue'
import type { Component } from 'vue'

export interface NavItem {
  to: string
  key: string
  icon: Component
}

export const NAV: { key: string; items: NavItem[] }[] = [
  { key: '', items: [{ to: '/', key: 'home', icon: House }] },
  { key: 'capabilities', items: [
    { to: '/ocr', key: 'ocr', icon: ScanText },
    { to: '/document', key: 'document', icon: FileText },
    { to: '/table', key: 'table', icon: Table2 },
    { to: '/seal', key: 'seal', icon: Stamp },
    { to: '/unwarp', key: 'unwarp', icon: ScanLine },
  ] },
  { key: 'workspace', items: [
    { to: '/batch', key: 'batch', icon: Images },
    { to: '/history', key: 'history', icon: History },
  ] },
  { key: 'server', items: [
    { to: '/system', key: 'system', icon: Activity },
    { to: '/developers', key: 'developers', icon: Code2 },
  ] },
]
