import { createRouter, createWebHistory } from 'vue-router'
import HomePage from './pages/HomePage.vue'

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'home', component: HomePage, meta: { title: 'home' } },
    { path: '/ocr', name: 'ocr', component: () => import('./pages/OcrPage.vue'), meta: { title: 'ocr' } },
    { path: '/document', name: 'document', component: () => import('./pages/DocumentPage.vue'), meta: { title: 'document' } },
    { path: '/table', name: 'table', component: () => import('./pages/TablePage.vue'), meta: { title: 'table' } },
    { path: '/seal', name: 'seal', component: () => import('./pages/SealPage.vue'), meta: { title: 'seal' } },
    { path: '/unwarp', name: 'unwarp', component: () => import('./pages/UnwarpPage.vue'), meta: { title: 'unwarp' } },
    { path: '/batch', name: 'batch', component: () => import('./pages/BatchPage.vue'), meta: { title: 'batch' } },
    { path: '/history', name: 'history', component: () => import('./pages/HistoryPage.vue'), meta: { title: 'history' } },
    { path: '/system', name: 'system', component: () => import('./pages/SystemPage.vue'), meta: { title: 'system' } },
    { path: '/developers', name: 'developers', component: () => import('./pages/DevelopersPage.vue'), meta: { title: 'developers' } },
    { path: '/:pathMatch(.*)*', name: 'not-found', component: () => import('./pages/NotFoundPage.vue'), meta: { title: 'notFound' } },
  ],
})

// After the server is upgraded, an open tab still asks for the old hashed chunks; load the page afresh instead.
router.onError((error, to) => {
  if (/dynamically imported module|Importing a module script failed|error loading dynamically imported module/i.test(String(error?.message))) {
    const key = 'spo.chunkReload'
    try {
      if (sessionStorage.getItem(key) === to.fullPath) return
      sessionStorage.setItem(key, to.fullPath)
    } catch { /* storage blocked: reload anyway, once per navigation */ }
    window.location.assign(to.fullPath)
  }
})
router.afterEach((_to, _from, failure) => {
  if (failure) return
  try { sessionStorage.removeItem('spo.chunkReload') } catch { /* ignore */ }
})

declare module 'vue-router' {
  interface RouteMeta {
    title: string
  }
}
