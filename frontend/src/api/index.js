import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 120000,
})

// 健康检查
export function healthCheck() {
  return api.get('/health')
}

// 分析股票（流式）
export function analyzeStock(query, tickers, onEvent) {
  const eventSource = new EventSource(
    `/api/analyze/stream?query=${encodeURIComponent(query)}&tickers=${tickers.join(',')}`
  )

  eventSource.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data)
      onEvent(data)
    } catch (e) {
      console.error('Parse error:', e)
    }
  }

  eventSource.onerror = (err) => {
    console.error('SSE error:', err)
    eventSource.close()
  }

  return () => eventSource.close()
}

// 普通分析（非流式）
export function analyze(query, tickers) {
  return api.post('/analyze', { query, tickers })
}

export default api
