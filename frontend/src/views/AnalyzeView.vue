<template>
  <div class="analyze-page">
    <h2>🤖 智能投资分析</h2>

    <el-alert
      title="⚠️ 本平台分析结果由 AI 生成，仅供参考，不构成任何投资建议。投资有风险，入市需谨慎。"
      type="warning"
      :closable="false"
      show-icon
      style="margin-bottom: 16px"
    />

    <!-- 输入区域 -->
    <el-card class="input-card">
      <div class="input-row">
        <el-input
          v-model="query"
          placeholder="输入您的问题，例如：AAPL的市盈率是多少？苹果和微软哪个更值得投资？"
          size="large"
          :disabled="loading"
          @keyup.enter="startAnalysis"
        />
        <el-button
          type="primary"
          size="large"
          :loading="loading"
          :disabled="!query.trim()"
          @click="startAnalysis"
        >
          开始分析
        </el-button>
      </div>

      <div class="ticker-tags">
        <span class="label">检测到的股票代码：</span>
        <el-tag
          v-for="t in detectedTickers"
          :key="t"
          type="primary"
          effect="dark"
        >
          {{ t }}
        </el-tag>
        <span v-if="detectedTickers.length === 0" class="no-ticker">
          未检测到，将由 AI 自动解析
        </span>
        <el-input
          v-if="showTickerInput"
          v-model="manualTicker"
          size="small"
          placeholder="输入代码"
          style="width: 100px"
          @keyup.enter="addTicker"
          @blur="addTicker"
        />
        <el-button v-else size="small" @click="showTickerInput = true">
          + 手动添加
        </el-button>
      </div>
    </el-card>

    <!-- 智能体状态 -->
    <div v-if="loading || showAgents" class="agent-section">
      <h3>智能体工作状态</h3>
      <div class="agent-cards">
        <el-card
          v-for="agent in agents"
          :key="agent.key"
          :class="['agent-card', agent.status]"
        >
          <div class="agent-icon">{{ agent.icon }}</div>
          <div class="agent-name">{{ agent.name }}</div>
          <el-tag :type="statusType(agent.status)" size="small">
            {{ statusText(agent.status) }}
          </el-tag>
          <div v-if="agent.status === 'working' && agent.message" class="agent-message">
            {{ agent.message }}
          </div>
        </el-card>
      </div>
    </div>

    <!-- 分析过程日志 -->
    <div v-if="logs.length > 0" class="logs-section">
      <h3>分析过程</h3>
      <div class="logs-container">
        <div
          v-for="(log, i) in logs"
          :key="i"
          :class="['log-item', log.type]"
        >
          <span class="log-time">{{ log.time }}</span>
          <el-tag :type="logTagType(log.type)" size="small">
            {{ logTagText(log.type) }}
          </el-tag>
          <span class="log-message">{{ log.message }}</span>
        </div>
      </div>
    </div>

    <!-- 分析报告 -->
    <div v-if="report" class="report-section">
      <h3>📋 分析报告</h3>
      <el-card class="report-card">
        <div class="report-header">
          <h2>{{ report.report_title || '投资分析报告' }}</h2>
          <el-tag :type="confidenceType(report.confidence_level)">
            置信度: {{ report.confidence_level || 'medium' }}
          </el-tag>
        </div>

        <div class="report-content" v-html="renderReport(report)" />
      </el-card>
    </div>

    <!-- 错误提示 -->
    <el-alert
      v-if="error"
      :title="error"
      type="error"
      show-icon
      closable
      @close="error = ''"
      style="margin-top: 16px"
    />
  </div>
</template>

<script setup>
import { ref, computed, watch } from 'vue'
import { ElMessage } from 'element-plus'
import { marked } from 'marked'
import { analyze } from '../api'

const query = ref('')
const loading = ref(false)
const error = ref('')
const report = ref(null)
const logs = ref([])
const showAgents = ref(false)
const showTickerInput = ref(false)
const manualTicker = ref('')
const customTickers = ref([])

const agents = ref([
  { key: 'planner', name: '任务规划器', icon: '📋', status: 'idle', message: '' },
  { key: 'financial', name: '财务分析师', icon: '📊', status: 'idle', message: '' },
  { key: 'research', name: '研究分析师', icon: '🔍', status: 'idle', message: '' },
  { key: 'advisor', name: '投资顾问', icon: '💼', status: 'idle', message: '' },
])

// 从问题中检测股票代码
const detectedTickers = computed(() => {
  const text = query.value.toUpperCase()
  const matches = text.match(/\b[A-Z]{1,5}\b/g) || []
  const commonWords = ['A', 'I', 'OK', 'HI', 'THE', 'AND', 'FOR']
  const tickers = matches.filter(t => !commonWords.includes(t))
  return [...new Set([...tickers, ...customTickers.value])]
})

function addTicker() {
  const t = manualTicker.value.trim().toUpperCase()
  if (t && !customTickers.value.includes(t)) {
    customTickers.value.push(t)
  }
  manualTicker.value = ''
  showTickerInput.value = false
}

function statusType(status) {
  return { idle: 'info', working: 'warning', done: 'success', error: 'danger' }[status] || 'info'
}

function statusText(status) {
  return { idle: '等待中', working: '工作中...', done: '已完成', error: '出错' }[status] || '等待中'
}

function logTagType(type) {
  const map = { plan: 'primary', tool: 'warning', data: 'success', think: 'info', error: 'danger' }
  return map[type] || 'info'
}

function logTagText(type) {
  const map = { plan: '规划', tool: '工具', data: '数据', think: '思考', error: '错误' }
  return map[type] || type
}

function confidenceType(level) {
  return { high: 'success', medium: 'warning', low: 'danger' }[level] || 'info'
}

function renderReport(r) {
  let html = ''
  if (r.executive_summary) {
    html += `<div class="report-section-content"><h4>执行摘要</h4><p>${r.executive_summary}</p></div>`
  }
  if (r.financial_analysis) {
    html += `<div class="report-section-content"><h4>财务分析</h4><p>${r.financial_analysis}</p></div>`
  }
  if (r.sentiment_analysis) {
    html += `<div class="report-section-content"><h4>情绪分析</h4><p>${r.sentiment_analysis}</p></div>`
  }
  if (r.risk_assessment) {
    html += `<div class="report-section-content"><h4>风险评估</h4><p>${r.risk_assessment}</p></div>`
  }
  if (r.investment_thesis) {
    html += `<div class="report-section-content"><h4>投资论点</h4><p>${r.investment_thesis}</p></div>`
  }
  if (r.conclusion) {
    html += `<div class="report-section-content"><h4>结论</h4><p>${r.conclusion}</p></div>`
  }
  return html || marked.parse(JSON.stringify(r, null, 2))
}

function addLog(type, message) {
  const now = new Date()
  const time = `${now.getHours().toString().padStart(2, '0')}:${now.getMinutes().toString().padStart(2, '0')}:${now.getSeconds().toString().padStart(2, '0')}`
  logs.value.push({ type, message, time })
}

function resetAgents() {
  agents.value.forEach(a => { a.status = 'idle'; a.message = '' })
}

function updateAgent(key, status, message = '') {
  const agent = agents.value.find(a => a.key === key)
  if (agent) {
    agent.status = status
    agent.message = message
  }
}

async function startAnalysis() {
  if (!query.value.trim()) return

  const tickers = detectedTickers.value
  // 如果没有检测到 ticker，让 LLM 自己解析
  if (tickers.length === 0) {
    console.log('No tickers detected, letting LLM parse from query')
  }

  loading.value = true
  error.value = ''
  report.value = null
  logs.value = []
  showAgents.value = true
  resetAgents()

  addLog('plan', `开始分析: ${query.value}`)
  addLog('plan', `检测到的股票代码: ${tickers.join(', ')}`)

  try {
    updateAgent('planner', 'working', '制定分析计划...')
    addLog('think', '任务规划器正在制定分析计划...')

    const { data } = await analyze(query.value, tickers)

    if (data.success) {
      updateAgent('planner', 'done')
      updateAgent('financial', 'done')
      updateAgent('research', 'done')
      updateAgent('advisor', 'done')

      addLog('data', `分析完成，耗时 ${data.execution_time_seconds?.toFixed(2)}s`)
      report.value = data.report
      ElMessage.success('分析完成！')
    } else {
      throw new Error(data.error_message || '分析失败')
    }
  } catch (e) {
    error.value = e.response?.data?.detail || e.message || '请求失败'
    addLog('error', error.value)
    agents.value.forEach(a => { if (a.status === 'working') a.status = 'error' })
    ElMessage.error(error.value)
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
.analyze-page {
  padding: 20px 0;
}

.analyze-page h2 {
  margin-bottom: 20px;
}

.input-card {
  margin-bottom: 24px;
}

.input-row {
  display: flex;
  gap: 12px;
  margin-bottom: 16px;
}

.ticker-tags {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.ticker-tags .label {
  color: #666;
  font-size: 14px;
}

.ticker-tags .no-ticker {
  color: #909399;
  font-size: 14px;
  font-style: italic;
}

.agent-section {
  margin-bottom: 24px;
}

.agent-section h3 {
  margin-bottom: 16px;
  font-size: 18px;
}

.agent-cards {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 16px;
}

.agent-card {
  text-align: center;
  transition: all 0.3s;
}

.agent-card.working {
  border-color: #e6a23c;
  box-shadow: 0 0 12px rgba(230, 162, 60, 0.25);
}

.agent-card.done {
  border-color: #67c23a;
}

.agent-card.error {
  border-color: #f56c6c;
}

.agent-icon {
  font-size: 32px;
  margin-bottom: 8px;
}

.agent-name {
  font-weight: 600;
  margin-bottom: 8px;
}

.agent-message {
  font-size: 12px;
  color: #666;
  margin-top: 8px;
}

.logs-section {
  margin-bottom: 24px;
}

.logs-section h3 {
  margin-bottom: 16px;
  font-size: 18px;
}

.logs-container {
  background: #f5f7fa;
  border-radius: 8px;
  padding: 16px;
  max-height: 300px;
  overflow-y: auto;
}

.log-item {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 8px 0;
  border-bottom: 1px solid #e4e7ed;
  font-size: 14px;
}

.log-item:last-child {
  border-bottom: none;
}

.log-time {
  color: #909399;
  font-family: monospace;
  font-size: 12px;
}

.log-message {
  color: #333;
  flex: 1;
}

.report-section h3 {
  margin-bottom: 16px;
  font-size: 18px;
}

.report-card {
  background: #fafafa;
}

.report-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 20px;
  padding-bottom: 16px;
  border-bottom: 1px solid #e4e7ed;
}

.report-header h2 {
  margin: 0;
  font-size: 24px;
}

.report-content :deep(.report-section-content) {
  margin-bottom: 20px;
}

.report-content :deep(.report-section-content h4) {
  color: #409eff;
  margin-bottom: 8px;
  font-size: 16px;
}

.report-content :deep(.report-section-content p) {
  line-height: 1.8;
  color: #333;
}

@media (max-width: 1024px) {
  .agent-cards {
    grid-template-columns: repeat(2, 1fr);
  }
}

@media (max-width: 640px) {
  .agent-cards {
    grid-template-columns: 1fr;
  }

  .input-row {
    flex-direction: column;
  }
}
</style>
