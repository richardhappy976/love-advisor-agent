"""Research Agent - 知识检索系统（RAG）

核心能力：
1. Hybrid Search: BM25 + Vector + Rerank
2. Query Rewriting: 查询改写提升检索效果
3. Multi-source: RAG + Web Search + Historical Cases

优化：批量检索、检索结果多级缓存、RAG 与网络搜索真并行、预热
"""

import asyncio
import hashlib
import threading
from typing import List, Dict, Any, Optional
from pathlib import Path
import pickle
import logging

from ..models.agent_io import ResearchAgentInput, ResearchAgentOutput
from ..retrieval.hybrid_retriever import HybridRetriever
from ..retrieval.query_rewriter import QueryRewriter
from ..utils.cache import get_cache
from ..utils.opt_config import get_opt_config

logger = logging.getLogger(__name__)


class ResearchAgent:
    """知识研究 Agent

    实现高级 RAG 检索策略：
    - Hybrid Search（混合检索）
    - Query Rewriting（查询改写）
    - Web Search（网络搜索）
    """

    def __init__(
        self,
        vectorstore_path: str = "data/vectorstore",
        use_reranker: bool = True
    ):
        self.vectorstore_path = Path(vectorstore_path)
        self.use_reranker = use_reranker

        cfg = get_opt_config()
        self.retrieval_cfg = cfg.get("retrieval", {})
        self.web_search_enabled = cfg.get("agent", {}).get("web_search_enabled", False)

        # 延迟加载（避免启动时加载大模型）
        self.retriever: Optional[HybridRetriever] = None
        self.query_rewriter = QueryRewriter()
        self._initialized = False
        self._init_lock = threading.Lock()  # 后台预热与首个请求可能同时初始化
        self._index_version = ""

    def _initialize(self):
        """延迟初始化检索器"""
        with self._init_lock:
            if self._initialized:
                return

            try:
                # 加载 BM25 索引和 chunks
                bm25_file = self.vectorstore_path / "bm25_index.pkl"
                if bm25_file.exists():
                    logger.info("加载 BM25 索引...")
                    with open(bm25_file, "rb") as f:
                        data = pickle.load(f)

                    # 初始化检索器
                    self.retriever = HybridRetriever(
                        vectorstore_path=self.vectorstore_path,
                        use_reranker=self.use_reranker,
                        use_faiss=self.retrieval_cfg.get("use_faiss", True),
                        smart_rerank=self.retrieval_cfg.get("smart_rerank", True),
                        rerank_candidates=self.retrieval_cfg.get("rerank_candidates", 20),
                    )

                    # 加载索引
                    self.retriever.bm25_index = data["bm25_index"]
                    self.retriever.chunks = data["chunks"]
                    # 稠密索引：从 Chroma 读取向量构建 Faiss，失败则检索时回退 Chroma
                    self.retriever.load_dense_index()

                    # 索引文件变化时检索缓存自动失效
                    self._index_version = str(int(bm25_file.stat().st_mtime))

                    logger.info(f"检索器初始化成功，文档数：{len(self.retriever.chunks)}")
                    self._initialized = True
                else:
                    logger.warning(f"BM25 索引不存在: {bm25_file}，请先运行 build_vectorstore.py")

            except Exception as e:
                logger.error(f"检索器初始化失败: {e}")

    def warmup(self):
        """预热：加载索引与模型并跑一次完整检索（含 rerank）"""
        self._initialize()
        if self.retriever:
            smart = self.retriever.smart_rerank
            self.retriever.smart_rerank = False  # 确保 cross-encoder 也被预热
            try:
                self.retriever.retrieve_batch(["预热查询"], top_k=1)
            finally:
                self.retriever.smart_rerank = smart
            logger.info("Research Agent 预热完成")

    async def execute(self, input_data: ResearchAgentInput) -> ResearchAgentOutput:
        """执行知识检索

        流程：
        1. Query Rewriting - 生成多个查询变体
        2. Hybrid Search - BM25 + 向量检索 + RRF + Rerank
        3. Web Search - 补充网络信息
        4. Case Matching - 匹配历史案例
        """

        # 初始化检索器（放到线程池，避免首次加载模型阻塞事件循环）
        if not self._initialized:
            await asyncio.get_running_loop().run_in_executor(None, self._initialize)

        # 并行执行多个检索任务（同步 IO/计算均在线程池中执行，才能真正并行）
        tasks = [self._rag_search(input_data.query, input_data.max_results)]
        if self.web_search_enabled:
            tasks.append(self._web_search(input_data.query, max_results=5))
        else:
            tasks.append(self._empty())

        # 如果有分析上下文，搜索相似案例
        if input_data.analysis_context:
            tasks.append(self._find_similar_cases(input_data.analysis_context))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果
        rag_results = results[0] if not isinstance(results[0], Exception) else []
        web_results = results[1] if not isinstance(results[1], Exception) else []
        cases = results[2] if len(results) > 2 and not isinstance(results[2], Exception) else []

        return ResearchAgentOutput(
            rag_results=rag_results,
            web_results=web_results,
            relevant_cases=cases,
            metadata={
                "query": input_data.query,
                "total_rag_results": len(rag_results),
                "total_web_results": len(web_results),
                "total_cases": len(cases),
            }
        )

    @staticmethod
    async def _empty() -> List[Dict[str, Any]]:
        return []

    def _rag_cache_key(self, queries: List[str], max_results: int) -> str:
        r = self.retriever
        sig = "|".join([
            self._index_version, str(max_results), str(bool(r.reranker_model)),
            str(r.smart_rerank), str(r.rerank_candidates), "\x1f".join(queries),
        ])
        return f"rag:{hashlib.sha256(sig.encode('utf-8')).hexdigest()}"

    async def _rag_search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """RAG 混合检索

        实现 Hybrid Search:
        1. Query Rewriting（查询改写）
        2. 批量编码 + BM25 / BGE-M3 双路召回
        3. RRF 融合
        4. Cross-encoder 批量 Rerank（条件触发）
        5. 结果多级缓存
        """

        if not self.retriever:
            logger.warning("检索器未初始化，返回空结果")
            return []

        try:
            # 查询改写
            queries = self.query_rewriter.rewrite(query)
            queries = queries[:self.retrieval_cfg.get("max_query_variants", 3)]
            logger.info(f"查询改写: {query} → {queries}")

            cache = get_cache()
            cache_key = self._rag_cache_key(queries, max_results)
            cached = cache.get(cache_key)
            if cached is not None:
                logger.info("RAG 缓存命中")
                return cached

            # 所有查询变体一次批量检索（同步计算放线程池，不阻塞事件循环）
            all_results = await asyncio.get_running_loop().run_in_executor(
                None, self.retriever.retrieve_batch, queries, max_results
            )
            merged_results = [r for results in all_results for r in results]

            # 去重并重新排序（按分数）
            seen = set()
            unique_results = []
            for r in sorted(merged_results, key=lambda x: x["score"], reverse=True):
                if r["chunk_id"] not in seen:
                    seen.add(r["chunk_id"])
                    unique_results.append(r)
                    if len(unique_results) >= max_results:
                        break

            # 转换为输出格式
            formatted_results = []
            for r in unique_results:
                formatted_results.append({
                    "source": f"{r['metadata']['lesson_id']} - {r['metadata']['lesson_topic']}",
                    "content": r["content"],
                    "relevance_score": float(r["score"]),
                    "chunk_id": r["chunk_id"],
                    "metadata": r["metadata"]
                })

            cache.set(cache_key, formatted_results, ttl=self.retrieval_cfg.get("cache_ttl", 3600))
            return formatted_results

        except Exception as e:
            logger.error(f"RAG 检索失败: {e}")
            return []

    async def _web_search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """网络搜索（DuckDuckGo）

        DDGS 是同步阻塞调用，放到线程池执行，才能与 RAG 检索真正并行
        """

        def search():
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results))

        try:
            results = await asyncio.get_running_loop().run_in_executor(None, search)

            formatted_results = []
            for r in results:
                formatted_results.append({
                    "title": r.get("title", ""),
                    "snippet": r.get("body", ""),
                    "url": r.get("href", ""),
                    "source": "网络搜索"
                })

            return formatted_results

        except Exception as e:
            logger.warning(f"网络搜索失败: {e}")
            return []

    async def _find_similar_cases(self, analysis_context: Any) -> List[Dict[str, Any]]:
        """查找相似历史案例"""

        # TODO: 从 Memory Agent 的历史数据中查找

        return [
            {
                "case_title": "初识期窗口关闭成功案例",
                "strategy_used": "48小时静默 + 价值展示",
                "outcome": "成功",
                "key_learnings": "降低需求感是关键"
            }
        ]
