import { createRouter, createWebHistory } from 'vue-router'
import HomeView from '../views/HomeView.vue'
import AnalyzeView from '../views/AnalyzeView.vue'

const routes = [
  { path: '/', name: 'Home', component: HomeView },
  { path: '/analyze', name: 'Analyze', component: AnalyzeView },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
})

export default router
