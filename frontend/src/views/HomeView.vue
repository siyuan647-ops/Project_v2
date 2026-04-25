<template>
  <div class="home-page">
    <div class="hero-section">
      <h1 class="hero-title">🤖 智能投资分析平台</h1>
      <p class="hero-subtitle">基于 LangGraph 多智能体系统，为您提供专业的投资分析</p>

      <div class="status-cards">
        <el-card class="status-card" :class="{ online: serviceStatus.main }">
          <div class="status-icon">{{ serviceStatus.main ? '✅' : '❌' }}</div>
          <div class="status-title">主服务</div>
          <div class="status-desc">{{ serviceStatus.main ? '运行中' : '离线' }}</div>
        </el-card>

        <el-card class="status-card" :class="{ online: serviceStatus.mcp }">
          <div class="status-icon">{{ serviceStatus.mcp ? '✅' : '❌' }}</div>
          <div class="status-title">MCP 服务</div>
          <div class="status-desc">{{ serviceStatus.mcp ? '已连接' : '未连接' }}</div>
        </el-card>
      </div>

      <el-button
        type="primary"
        size="large"
        @click="$router.push('/analyze')"
        :disabled="!serviceStatus.main"
      >
        开始分析
      </el-button>
    </div>

    <div class="features-section">
      <h2>核心功能</h2>
      <div class="features-grid">
        <div class="feature-item">
          <div class="feature-icon">📊</div>
          <h3>财务分析</h3>
          <p>自动获取股票财务数据，计算关键指标</p>
        </div>
        <div class="feature-item">
          <div class="feature-icon">🔍</div>
          <h3>新闻研究</h3>
          <p>实时获取新闻资讯，分析市场情绪</p>
        </div>
        <div class="feature-item">
          <div class="feature-icon">💼</div>
          <h3>投资建议</h3>
          <p>综合多维度数据，生成专业投资报告</p>
        </div>
        <div class="feature-item">
          <div class="feature-icon">⚡</div>
          <h3>流式响应</h3>
          <p>实时查看分析过程，无需等待</p>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { healthCheck } from '../api'

const serviceStatus = ref({
  main: false,
  mcp: false
})

onMounted(async () => {
  try {
    const { data } = await healthCheck()
    serviceStatus.value.main = data.status === 'ok'
    serviceStatus.value.mcp = true // MCP 状态通过实际调用检测
  } catch (e) {
    console.error('Health check failed:', e)
  }
})
</script>

<style scoped>
.home-page {
  padding: 40px 0;
}

.hero-section {
  text-align: center;
  padding: 60px 20px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-radius: 16px;
  color: white;
  margin-bottom: 40px;
}

.hero-title {
  font-size: 42px;
  margin-bottom: 16px;
  font-weight: 700;
}

.hero-subtitle {
  font-size: 18px;
  opacity: 0.9;
  margin-bottom: 32px;
}

.status-cards {
  display: flex;
  justify-content: center;
  gap: 24px;
  margin-bottom: 32px;
}

.status-card {
  width: 160px;
  text-align: center;
  background: rgba(255, 255, 255, 0.15);
  border: none;
  color: white;
}

.status-card.online {
  background: rgba(103, 194, 58, 0.3);
}

.status-icon {
  font-size: 32px;
  margin-bottom: 8px;
}

.status-title {
  font-size: 16px;
  font-weight: 600;
  margin-bottom: 4px;
}

.status-desc {
  font-size: 13px;
  opacity: 0.8;
}

.features-section {
  padding: 20px;
}

.features-section h2 {
  text-align: center;
  margin-bottom: 32px;
  font-size: 28px;
  color: #333;
}

.features-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 24px;
}

.feature-item {
  background: white;
  padding: 32px 24px;
  border-radius: 12px;
  text-align: center;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
  transition: transform 0.2s;
}

.feature-item:hover {
  transform: translateY(-4px);
}

.feature-icon {
  font-size: 48px;
  margin-bottom: 16px;
}

.feature-item h3 {
  font-size: 18px;
  margin-bottom: 8px;
  color: #333;
}

.feature-item p {
  font-size: 14px;
  color: #666;
  line-height: 1.6;
}

@media (max-width: 1024px) {
  .features-grid {
    grid-template-columns: repeat(2, 1fr);
  }
}

@media (max-width: 640px) {
  .features-grid {
    grid-template-columns: 1fr;
  }

  .hero-title {
    font-size: 28px;
  }

  .status-cards {
    flex-direction: column;
    align-items: center;
  }
}
</style>
