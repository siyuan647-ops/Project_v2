"""Semantic memory management - Shared knowledge base.

Financial encyclopedia and real-time policy library.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.storage import store
from app.memory.embeddings import get_embedding_service

logger = logging.getLogger(__name__)


@dataclass
class SemanticMemoryEntry:
    """A single semantic memory entry."""
    id: uuid.UUID
    memory_type: str  # 'concept', 'market_fact', 'industry_knowledge', 'policy'
    content: str
    category: str  # 'market', 'industry', 'concept', 'policy', 'regulation'
    importance: float
    created_at: datetime
    verified: bool
    source_count: int
    source_references: list[str]
    last_updated: datetime


class SemanticMemoryManager:
    """Manages shared semantic knowledge base."""

    # Pre-populated financial encyclopedia content
    FINANCIAL_ENCYCLOPEDIA = [
        {
            "content": "市盈率(P/E) = 股票价格 / 每股收益。衡量股票估值水平，数值越高表示估值越贵。行业差异大，成长股通常P/E较高。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.9,
        },
        {
            "content": "市净率(P/B) = 股票价格 / 每股净资产。衡量股价相对于账面价值的倍数，低于1可能表示被低估。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.85,
        },
        {
            "content": "ROE(净资产收益率) = 净利润 / 净资产。衡量公司运用自有资本的效率，巴菲特最看重的指标之一，长期>15%为优秀。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.9,
        },
        {
            "content": "股息率 = 年度股息 / 股票价格。衡量现金分红回报率，价值投资者关注的重要指标。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.8,
        },
        {
            "content": "贝塔系数(Beta)衡量个股相对于市场的波动性。Beta=1表示与市场同步，>1波动大于市场，<1波动小于市场。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.85,
        },
        {
            "content": "夏普比率 = (投资组合收益率 - 无风险利率) / 标准差。衡量风险调整后的收益，数值越高越好。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.85,
        },
        {
            "content": "价值投资：以低于内在价值的价格买入股票，长期持有等待价值回归。核心关注企业基本面和安全边际。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.8,
        },
        {
            "content": "成长投资：投资于高增长潜力的公司，容忍较高估值以换取未来收益。关注营收增长、市场份额扩张。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.8,
        },
        {
            "content": "分散投资原则：不要把所有鸡蛋放在一个篮子里。建议单一个股不超过总资产的10%，单一行业不超过30%。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.9,
        },
        {
            "content": " dollar-cost averaging(定投)：定期定额投资，平摊成本，降低择时风险。适合长期投资和波动较大的资产。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.85,
        },
        {
            "content": "止损策略：设定亏损阈值(如-8%或-10%)，触及即卖出以控制损失。纪律性是成功投资的关键。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.85,
        },
        {
            "content": "资产配置：根据风险承受能力分配股票、债券、现金等资产比例。常用'年龄法则'：债券比例=年龄%。",
            "memory_type": "concept",
            "category": "concept",
            "importance": 0.9,
        },
        {
            "content": "新能源行业包括：太阳能、风能、储能、电动汽车、氢能等。受政策支持力度大，但技术迭代快，竞争激烈。",
            "memory_type": "industry_knowledge",
            "category": "industry",
            "importance": 0.75,
        },
        {
            "content": "消费行业具有品牌护城河，现金流稳定，长期跑赢大盘。关注：高端白酒、调味品、乳制品等细分赛道。",
            "memory_type": "industry_knowledge",
            "category": "industry",
            "importance": 0.75,
        },
        {
            "content": "银行业分析要点：净息差、不良贷款率、拨备覆盖率。利率市场化对净息差形成长期压力。",
            "memory_type": "industry_knowledge",
            "category": "industry",
            "importance": 0.75,
        },
        {
            "content": "科技股投资要点：关注研发投入占比、专利数量、技术壁垒。估值通常较高，业绩波动大。",
            "memory_type": "industry_knowledge",
            "category": "industry",
            "importance": 0.75,
        },
        {
            "content": "美联储加息通常导致：美元走强、新兴市场资本外流、成长股估值承压、债券收益率上升。",
            "memory_type": "market_fact",
            "category": "market",
            "importance": 0.8,
        },
        {
            "content": "通胀环境下的投资策略：实物资产(商品、房地产)、抗通胀债券(TIPS)、定价权强的消费品公司。",
            "memory_type": "market_fact",
            "category": "market",
            "importance": 0.8,
        },
        {
            "content": "熊市底部特征：成交量极度萎缩、估值处于历史低位、恐慌情绪蔓延、优质资产被错杀。",
            "memory_type": "market_fact",
            "category": "market",
            "importance": 0.8,
        },
        {
            "content": "牛市顶部特征：成交量异常放大、估值处于历史高位、新手大量入场、乐观情绪极度膨胀。",
            "memory_type": "market_fact",
            "category": "market",
            "importance": 0.8,
        },
    ]

    # Pre-populated policy library
    POLICY_LIBRARY = [
        {
            "content": "A股市场交易时间：周一至周五 9:30-11:30, 13:00-15:00。法定节假日休市。",
            "memory_type": "policy",
            "category": "policy",
            "importance": 0.9,
        },
        {
            "content": "A股涨跌幅限制：主板±10%，创业板/科创板±20%，ST股票±5%。新股上市首日另有规定。",
            "memory_type": "policy",
            "category": "policy",
            "importance": 0.9,
        },
        {
            "content": "T+1交易制度：A股当日买入的股票，下一个交易日才能卖出。港股美股多为T+0。",
            "memory_type": "policy",
            "category": "policy",
            "importance": 0.9,
        },
        {
            "content": "印花税：A股卖出时征收成交金额的0.05%(万分之五)，买入不收。由券商代扣代缴。",
            "memory_type": "policy",
            "category": "policy",
            "importance": 0.85,
        },
        {
            "content": "合格境外机构投资者(QFII)：经中国证监会批准，从国外筹集资金投资中国A股市场的制度。",
            "memory_type": "policy",
            "category": "regulation",
            "importance": 0.7,
        },
        {
            "content": "沪港通/深港通：允许内地和香港投资者通过当地券商买卖对方交易所上市股票的机制。",
            "memory_type": "policy",
            "category": "policy",
            "importance": 0.8,
        },
        {
            "content": "北向资金：通过沪深港通从香港流入A股的资金，常被视为外资对A股态度的指标。",
            "memory_type": "policy",
            "category": "market",
            "importance": 0.75,
        },
        {
            "content": "科创板开通条件：50万资产+24个月交易经验。注册制试点，涨跌幅限制±20%。",
            "memory_type": "policy",
            "category": "policy",
            "importance": 0.8,
        },
        {
            "content": "创业板开通条件：10万资产+24个月交易经验(2020年新规后)。",
            "memory_type": "policy",
            "category": "policy",
            "importance": 0.8,
        },
        {
            "content": "融资融券：投资者向券商借入资金买入证券(融资)或借入证券卖出(融券)的交易方式，有杠杆风险。",
            "memory_type": "policy",
            "category": "policy",
            "importance": 0.85,
        },
    ]

    async def initialize(self) -> None:
        """Initialize semantic memory with pre-populated knowledge."""
        logger.info("[SemanticMemory] Initializing with financial encyclopedia and policy library...")

        # Check if already initialized
        async with store.pool.acquire() as conn:
            count = await conn.fetchval("SELECT COUNT(*) FROM semantic_memories")
            if count > 0:
                logger.info(f"[SemanticMemory] Already initialized with {count} entries")
                return

        # Insert financial encyclopedia
        for entry in self.FINANCIAL_ENCYCLOPEDIA:
            await self.write_memory(
                content=entry["content"],
                memory_type=entry["memory_type"],
                category=entry["category"],
                importance=entry["importance"],
                verified=True,
                source_references=["financial_encyclopedia_v1"],
            )

        # Insert policy library
        for entry in self.POLICY_LIBRARY:
            await self.write_memory(
                content=entry["content"],
                memory_type=entry["memory_type"],
                category=entry["category"],
                importance=entry["importance"],
                verified=True,
                source_references=["policy_library_v1"],
            )

        logger.info("[SemanticMemory] Initialization complete")

    async def write_memory(
        self,
        content: str,
        memory_type: str,
        category: str,
        importance: float = 0.5,
        verified: bool = False,
        source_references: list[str] | None = None,
    ) -> uuid.UUID:
        """Write a new semantic memory."""

        # Generate embedding
        emb_service = get_embedding_service()
        embedding = await emb_service.encode(content)

        memory_id = uuid.uuid4()

        async with store.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO semantic_memories (
                    id, memory_type, content, embedding, importance,
                    verified, source_count, source_references, category
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT (content) DO NOTHING
                """,
                memory_id, memory_type, content, embedding, importance,
                verified, len(source_references or []), source_references or [], category
            )

        logger.info(f"[SemanticMemory] Created: {memory_id} ({memory_type})")
        return memory_id

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        category: str | None = None,
        min_importance: float = 0.0,
    ) -> list[SemanticMemoryEntry]:
        """Search semantic memories by vector similarity."""

        async with store.pool.acquire() as conn:
            if category:
                rows = await conn.fetch(
                    """
                    SELECT id, memory_type, content, category, importance,
                           created_at, verified, source_count, source_references, last_updated
                    FROM semantic_memories
                    WHERE category = $3 AND importance >= $4
                    ORDER BY embedding <-> $1
                    LIMIT $2
                    """,
                    query_embedding, top_k, category, min_importance
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT id, memory_type, content, category, importance,
                           created_at, verified, source_count, source_references, last_updated
                    FROM semantic_memories
                    WHERE importance >= $3
                    ORDER BY embedding <-> $1
                    LIMIT $2
                    """,
                    query_embedding, top_k, min_importance
                )

        return [
            SemanticMemoryEntry(
                id=row["id"],
                memory_type=row["memory_type"],
                content=row["content"],
                category=row["category"],
                importance=row["importance"],
                created_at=row["created_at"],
                verified=row["verified"],
                source_count=row["source_count"],
                source_references=row["source_references"] or [],
                last_updated=row["last_updated"],
            )
            for row in rows
        ]

    async def update_from_sources(
        self,
        new_facts: list[dict[str, Any]],
        verification_threshold: int = 2,
    ) -> list[uuid.UUID]:
        """Update semantic memory from multiple sources.

        Args:
            new_facts: List of facts from various sources
            verification_threshold: Number of sources needed to mark as verified

        Returns:
            List of created/updated memory IDs
        """
        created_ids = []

        for fact in new_facts:
            # Check for similar existing memory
            emb_service = get_embedding_service()
            embedding = await emb_service.encode(fact["content"])

            async with store.pool.acquire() as conn:
                existing = await conn.fetchrow(
                    """
                    SELECT id, source_count, source_references
                    FROM semantic_memories
                    WHERE 1 - (embedding <=> $1) > 0.9
                    LIMIT 1
                    """,
                    embedding
                )

                if existing:
                    # Update existing with new source
                    new_sources = list(set(existing["source_references"] + [fact.get("source", "unknown")]))
                    verified = len(new_sources) >= verification_threshold

                    await conn.execute(
                        """
                        UPDATE semantic_memories
                        SET source_count = $1,
                            source_references = $2,
                            verified = $3,
                            last_updated = now()
                        WHERE id = $4
                        """,
                        len(new_sources), new_sources, verified, existing["id"]
                    )
                    created_ids.append(existing["id"])
                else:
                    # Create new memory
                    memory_id = await self.write_memory(
                        content=fact["content"],
                        memory_type=fact.get("memory_type", "market_fact"),
                        category=fact.get("category", "market"),
                        importance=fact.get("importance", 0.5),
                        verified=False,
                        source_references=[fact.get("source", "unknown")],
                    )
                    created_ids.append(memory_id)

        return created_ids

    async def get_by_category(self, category: str, limit: int = 50) -> list[SemanticMemoryEntry]:
        """Get all memories in a category."""
        async with store.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, memory_type, content, category, importance,
                       created_at, verified, source_count, source_references, last_updated
                FROM semantic_memories
                WHERE category = $1
                ORDER BY importance DESC, created_at DESC
                LIMIT $2
                """,
                category, limit
            )

        return [
            SemanticMemoryEntry(
                id=row["id"],
                memory_type=row["memory_type"],
                content=row["content"],
                category=row["category"],
                importance=row["importance"],
                created_at=row["created_at"],
                verified=row["verified"],
                source_count=row["source_count"],
                source_references=row["source_references"] or [],
                last_updated=row["last_updated"],
            )
            for row in rows
        ]


# Global instance
semantic_memory = SemanticMemoryManager()
