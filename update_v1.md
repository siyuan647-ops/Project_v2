🤖 项目架构说明书：基于 LangGraph 与 MCP 的多智能体金融投研系统
1. 项目概述 (Overview)
本项目是一个基于 FastAPI 和 LangGraph 构建的异步多智能体 (Multi-Agent) 投研后端。
系统采用基于 DAG（有向无环图）的动态规划与执行架构，通过 MCP (Model Context Protocol) 接入 Polygon.io 作为金融数据底座，最终输出带有数据支撑的结构化投资建议。

2. 核心技术栈 (Tech Stack)
后端框架: FastAPI, Uvicorn

多智能体编排: langgraph, langchain-openai

数据验证: Pydantic (v2)

工具调用: mcp (Python SDK) 或 LangChain 的 MCP 适配器

3. 系统架构与工作流 (System Architecture)
系统由一个全局状态 (State) 和四种角色的 Node 组成，流转逻辑如下：

Planner Node (规划师)：接收用户请求（如“对比TSLA与同行的市盈率并看近期新闻”），通过 LLM 输出一个基于 DAG 的任务计划（包含并行的 depends_on 逻辑）。

Supervisor (动态调度边)：扫描全局状态，发现前置依赖（depends_on）已完成的任务，通过 LangGraph 的 Send API 并发派发给下游 Worker。

Financial Worker Node (财务分析)：作为 MCP Client，调用 Polygon MCP Server 获取行情和财报数据，清洗后输出纯 JSON。

Research Worker Node (舆情分析)：作为 MCP Client，调用 Polygon MCP Server 获取新闻流，输出情绪得分和主题词。

Investment advisor Node (投资顾问)：当所有前置数据提取任务完成后触发，汇总所有结构化 Context，生成最终 Markdown 研报。

4. 核心数据契约 (Pydantic Models)
致 AI 助手 (Claude Code)：在实现时，请严格遵守以下 Pydantic 模型，它们是 Agent 之间传递数据的唯一凭证，严禁传递非结构化的自然语言。

Python
from pydantic import BaseModel, Field
from typing import List, Dict, Any

# --- 规划与路由契约 ---
class Task(BaseModel):
    task_id: str
    agent_role: str = Field(description="Must be 'financial', 'research', or 'advisor'")
    instruction: str
    depends_on: List[str] = Field(default_factory=list)

class Plan(BaseModel):
    tasks: List[Task]

# --- 业务数据契约 ---
class FinancialMetrics(BaseModel):
    ticker: str
    current_price: float | None
    pe_ratio: float | None
    revenue_growth: float | None
    financial_health_score: int | None

class NewsSentiment(BaseModel):
    ticker: str
    sentiment_score: float
    key_themes: List[str]

class AdvisorContextPacket(BaseModel):
    financial_data: Dict[str, FinancialMetrics]
    news_data: Dict[str, NewsSentiment]
5. LangGraph 状态定义 (Graph State)
全局状态必须支持字典合并和列表追加操作，以支持高并发写入：

Python
import operator
from typing import Annotated, TypedDict

class AgentState(TypedDict):
    plan: Plan
    task_results: Annotated[Dict[str, Any], operator.ior]  # 合并字典
    completed_tasks: Annotated[List[str], operator.iadd]   # 追加列表
6. MCP 接入规范 (Crucial Rule)
绝对禁止使用 requests 直接调用 Polygon REST API。

绝对禁止使用 LangChain 社区版旧的 Polygon API Wrapper。

Financial Node 和 Research Node 必须实现为 MCP Client，通过标准 MCP 协议连接到本地/远程的 Polygon MCP Server 获取工具列表（tools/list）并执行工具（tools/call）。

在调用 MCP 工具获取原始 JSON 后，必须使用 llm.with_structured_output() 进行二次清洗，才能存入 task_results。

7. 实施路径要求 (Implementation Steps for Claude Code)
请按以下顺序分阶段为我编写代码：

Step 1: 搭建 FastAPI 骨架与 Pydantic 模型。(已经基本完成，在schemas/models.py,检查是否缺少)

Step 2: 编写连接 MCP Server 的 Client 异步工具函数。（未完成）

Step 3: 实现 Planner、Financial、Research、Advisor 四个 Node 逻辑，并在 Prompt 中加入 Few-shot 示例。（已经初步完成，但需要修改部分代码和prompt）

Step 4: 使用 StateGraph 和 Send API 编译完整的图，并暴露给 FastAPI 的 /analyze 接口。(未完成)