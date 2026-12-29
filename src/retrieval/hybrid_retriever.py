"""混合检索器

BM25 + BGE-M3 (bi-encoder) + RRF + bge-reranker-v2-m3 (cross-encoder)
优化：批量编码、批量精排、Faiss 内积索引、基于 RRF 的条件 Rerank
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json
import logging

# BM25
from rank_bm25 import BM25Okapi
import jieba
import jieba.posseg as pseg

# 向量检索
try:
    import sentence_transformers  # noqa: F401
    EMBEDDING_AVAILABLE = True
except ImportError:
    EMBEDDING_AVAILABLE = False
    logging.warning("sentence-transformers 未安装，稠密检索将不可用")

# Chroma
try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    logging.warning("chromadb 未安装，向量库将不可用")

# Faiss（CPU 版即可：312 个 chunk 的精确内积检索为亚毫秒级）
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logging.warning("faiss 未安装，稠密检索使用 Chroma")

from .chunker import Chunk
from ..utils.model_loader import get_embedding_model, get_reranker_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRetriever:
    """混合检索器

    检索链路：
    queries → 批量编码 → ┬→ BM25 召回(top20) ─┐
                         └→ BGE-M3 召回(top20)┴→ RRF 融合 → (条件)批量 Rerank → top5

    优化特性：
    1. 多个查询变体一次 encode、一次 CrossEncoder.predict
    2. Faiss 内积索引（向量已归一化，等价于余弦相似度），向量直接从 Chroma 读取
    3. 两路召回 top_k 一致时跳过 cross-encoder
    """

    def __init__(
        self,
        vectorstore_path: Path,
        embedding_model_name: str = "BAAI/bge-m3",
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3",
        use_reranker: bool = True,
        use_faiss: bool = True,
        smart_rerank: bool = True,
        rerank_candidates: int = 20,
    ):
        self.vectorstore_path = vectorstore_path
        self.use_reranker = use_reranker
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.smart_rerank = smart_rerank
        self.rerank_candidates = rerank_candidates

        # 加载自定义词典（恋爱术语）
        self._load_custom_dict()

        # Embedding 模型（bi-encoder，进程内共享）
        self.embedding_model = None
        if EMBEDDING_AVAILABLE:
            try:
                self.embedding_model = get_embedding_model(embedding_model_name)
                logger.info("Embedding 模型加载成功")
            except Exception as e:
                logger.error(f"Embedding 模型加载失败: {e}")

        # Reranker（cross-encoder，进程内共享）
        self.reranker_model = None
        if use_reranker and EMBEDDING_AVAILABLE:
            try:
                self.reranker_model = get_reranker_model(reranker_model_name)
                logger.info("Reranker 模型加载成功")
            except Exception as e:
                logger.warning(f"Reranker 加载失败，将降级为 RRF 排序: {e}")
                self.reranker_model = None

        # Chroma：向量持久化存储（Faiss 索引从这里加载）
        self.chroma_client = None
        self.collection = None
        if CHROMA_AVAILABLE:
            try:
                self.chroma_client = chromadb.PersistentClient(
                    path=str(vectorstore_path)
                )
                self.collection = self.chroma_client.get_or_create_collection(
                    name="love_knowledge",
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info(f"Chroma 向量库已连接: {vectorstore_path}")
            except Exception as e:
                logger.error(f"Chroma 初始化失败: {e}")

        # Faiss 内存索引（行号即 chunk_idx）
        self.faiss_index = None

        # BM25 索引
        self.bm25_index = None
        self.chunks = []
        self._chunk_id_to_idx: Optional[Dict[str, int]] = None

        # 统计信息
        self.stats = {"total_queries": 0, "rerank_executed": 0, "rerank_skipped": 0}

    def _load_custom_dict(self):
        """加载恋爱术语词典（提升 jieba 分词准确度）"""
        custom_terms = [
            "窗口识别", "好感窗口", "反感窗口", "中性窗口",
            "废物测试", "服从性测试", "需求感", "高价值展示",
            "关系推进", "暧昧期", "冷战期", "邀约技巧",
            "话题延展", "潜台词", "情绪管理", "挽回策略",
        ]

        for term in custom_terms:
            jieba.add_word(term, freq=1000)

    @property
    def chunk_id_to_idx(self) -> Dict[str, int]:
        if self._chunk_id_to_idx is None or len(self._chunk_id_to_idx) != len(self.chunks):
            self._chunk_id_to_idx = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        return self._chunk_id_to_idx

    def build_index(self, chunks: List[Chunk]):
        """构建 BM25 + 向量索引"""
        self.chunks = chunks

        # 1. 构建 BM25 索引
        logger.info("构建 BM25 索引...")
        tokenized_corpus = [self._tokenize(chunk.content) for chunk in chunks]
        self.bm25_index = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 索引构建完成，文档数：{len(chunks)}")

        # 2. 构建向量索引（Chroma 持久化），再加载为 Faiss 内存索引
        if self.embedding_model and self.collection:
            self._build_chroma_index(chunks)
            self.load_dense_index()

    def _build_chroma_index(self, chunks: List[Chunk]):
        """编码全部 chunk 并写入 Chroma"""
        logger.info("构建向量索引...")

        # 分批编码（避免内存溢出）
        batch_size = 32
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            texts = [c.content for c in batch_chunks]

            embeddings = self.embedding_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=True
            )

            # 添加到 Chroma
            ids = [c.chunk_id for c in batch_chunks]
            # 清理 metadata（Chroma 只支持 str, int, float, bool）
            metadatas = []
            for c in batch_chunks:
                clean_meta = {}
                for k, v in c.metadata.items():
                    if isinstance(v, (str, int, float, bool)):
                        clean_meta[k] = v
                    else:
                        clean_meta[k] = str(v)
                metadatas.append(clean_meta)

            self.collection.add(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=metadatas
            )

        logger.info(f"向量索引构建完成，文档数：{len(chunks)}")

    def load_dense_index(self) -> bool:
        """从 Chroma 读取已存储的向量，构建 Faiss 内积索引（不重新编码）

        需在 self.chunks 加载后调用。失败时保持 faiss_index=None，检索回退 Chroma。
        """
        if not self.use_faiss or self.collection is None or not self.chunks:
            return False

        try:
            data = self.collection.get(include=["embeddings"])
            ids, embeddings = data["ids"], data["embeddings"]
            if len(ids) == 0:
                logger.warning("Chroma 中没有向量，Faiss 索引未构建")
                return False

            matrix = np.zeros((len(self.chunks), len(embeddings[0])), dtype="float32")
            filled = 0
            for chunk_id, emb in zip(ids, embeddings):
                idx = self.chunk_id_to_idx.get(chunk_id)
                if idx is not None:
                    matrix[idx] = emb
                    filled += 1

            if filled != len(self.chunks):
                logger.warning(f"Chroma 向量数({filled})与 chunk 数({len(self.chunks)})不一致，回退 Chroma 检索")
                return False

            # 向量已归一化，内积 = 余弦相似度；精确检索，与 Chroma 结果一致
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            self.faiss_index = index
            logger.info(f"Faiss 索引已加载: {index.ntotal} 条, 维度 {matrix.shape[1]}")
            return True

        except Exception as e:
            logger.error(f"Faiss 索引构建失败，回退 Chroma 检索: {e}")
            self.faiss_index = None
            return False

    def _tokenize(self, text: str) -> List[str]:
        """jieba 分词"""
        return list(jieba.cut_for_search(text))

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """单查询混合检索（retrieve_batch 的便捷封装）

        Returns:
            检索结果列表，每项包含：chunk_id, content, metadata, score, retrieval_method
        """
        return self.retrieve_batch([query], top_k, bm25_top_k, dense_top_k)[0]

    def retrieve_batch(
        self,
        queries: List[str],
        top_k: int = 5,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
    ) -> List[List[Dict[str, Any]]]:
        """多查询混合检索

        与逐条调用 retrieve 结果一致，但所有查询共用一次 Embedding 编码和一次 Reranker 前向。

        Returns:
            与 queries 一一对应的结果列表
        """
        if not self.chunks:
            logger.warning("索引未构建，请先调用 build_index()")
            return [[] for _ in queries]

        self.stats["total_queries"] += len(queries)

        # 1. 批量编码查询
        query_embeddings = self._encode_queries(queries)

        rerank_jobs = []  # [(query_idx, candidates)]
        results: List[List[Dict[str, Any]]] = [[] for _ in queries]

        for qi, query in enumerate(queries):
            # 2. BM25 召回
            bm25_results = self._bm25_retrieve(query, top_k=bm25_top_k)

            # 3. 稠密向量召回
            dense_results = []
            if query_embeddings is not None:
                dense_results = self._dense_search(query_embeddings[qi], top_k=dense_top_k)

            # 4. RRF 融合
            fused = self._rrf_fusion(bm25_results, dense_results, k=60)

            # 5. 判断是否需要 cross-encoder 精排
            if self.reranker_model and fused and not (
                self.smart_rerank and self.rrf_ranking_is_stable(bm25_results, dense_results, top_k)
            ):
                rerank_jobs.append((qi, fused[:self.rerank_candidates]))
                self.stats["rerank_executed"] += 1
            else:
                results[qi] = fused[:top_k]
                if self.reranker_model and fused:
                    self.stats["rerank_skipped"] += 1

        # 6. 所有需要精排的查询合并成一次前向
        if rerank_jobs:
            reranked = self._rerank_batch(
                [(queries[qi], cands) for qi, cands in rerank_jobs], top_k=top_k
            )
            for (qi, _), res in zip(rerank_jobs, reranked):
                results[qi] = res

        return results

    @staticmethod
    def rrf_ranking_is_stable(
        bm25_results: List[Tuple[int, float]],
        dense_results: List[Tuple[int, float]],
        top_k: int,
    ) -> bool:
        """根据 RRF 分数结构判断融合排序是否已稳定，可跳过 Rerank

        当 BM25 与稠密检索的 top_k 集合完全相同时：集合内任一文档的 RRF 分数
        ≥ 2/(k+top_k)，集合外文档 ≤ 2/(k+top_k+1)，两者之间存在确定的分数断层，
        融合后的 top_k 即两路共识集合。代价是跳过了 cross-encoder 对集合内顺序的调整。
        条件完全由 RRF 公式推出，不依赖人为设定的分数阈值。
        """
        if len(bm25_results) < top_k or len(dense_results) < top_k:
            return False
        bm25_top = {idx for idx, _ in bm25_results[:top_k]}
        dense_top = {idx for idx, _ in dense_results[:top_k]}
        return bm25_top == dense_top

    def _bm25_retrieve(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """BM25 召回

        Returns:
            [(chunk_idx, score), ...]
        """
        if not self.bm25_index:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25_index.get_scores(tokenized_query)

        # 排序并取 top_k
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

        logger.debug(f"BM25 召回 {len(results)} 条结果")
        return results

    def _encode_queries(self, queries: List[str]) -> Optional[np.ndarray]:
        """批量编码查询（一次前向）"""
        if not self.embedding_model or (self.faiss_index is None and self.collection is None):
            logger.debug("稠密检索不可用，跳过")
            return None
        try:
            return self.embedding_model.encode(
                queries,
                normalize_embeddings=True,
                batch_size=len(queries),
                show_progress_bar=False,
            )
        except Exception as e:
            logger.error(f"查询编码失败: {e}")
            return None

    def _dense_search(self, query_embedding: np.ndarray, top_k: int = 20) -> List[Tuple[int, float]]:
        """稠密向量召回：优先 Faiss，回退 Chroma

        Returns:
            [(chunk_idx, score), ...]
        """
        try:
            if self.faiss_index is not None:
                return self._faiss_search(query_embedding, top_k)
            if self.collection is not None:
                return self._chroma_search(query_embedding, top_k)
        except Exception as e:
            logger.error(f"稠密检索失败: {e}")
        return []

    def _faiss_search(self, query_embedding: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        """Faiss 内积检索"""
        query = np.asarray(query_embedding, dtype="float32").reshape(1, -1)
        scores, indices = self.faiss_index.search(query, min(top_k, self.faiss_index.ntotal))
        results = [(int(idx), float(s)) for idx, s in zip(indices[0], scores[0]) if idx != -1]
        logger.debug(f"Faiss 检索召回 {len(results)} 条结果")
        return results

    def _chroma_search(self, query_embedding: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        """Chroma 检索（回退方案）"""
        results = self.collection.query(
            query_embeddings=[np.asarray(query_embedding).tolist()],
            n_results=top_k
        )

        dense_results = []
        for chunk_id, distance in zip(results['ids'][0], results['distances'][0]):
            idx = self.chunk_id_to_idx.get(chunk_id)
            if idx is not None:
                # Cosine distance → similarity
                dense_results.append((idx, float(1 - distance)))

        logger.debug(f"Chroma 检索召回 {len(dense_results)} 条结果")
        return dense_results

    def _rrf_fusion(
        self,
        bm25_results: List[Tuple[int, float]],
        dense_results: List[Tuple[int, float]],
        k: int = 60
    ) -> List[Dict[str, Any]]:
        """RRF（Reciprocal Rank Fusion）融合

        RRF(d) = Σ 1 / (k + rank_i(d))

        Args:
            k: RRF 超参数（论文推荐 60）

        Returns:
            融合后的结果列表
        """
        # 计算每个文档的 RRF 分数
        rrf_scores = {}

        # BM25 排名
        for rank, (chunk_idx, _) in enumerate(bm25_results, start=1):
            if chunk_idx not in rrf_scores:
                rrf_scores[chunk_idx] = 0.0
            rrf_scores[chunk_idx] += 1.0 / (k + rank)

        # Dense 排名
        for rank, (chunk_idx, _) in enumerate(dense_results, start=1):
            if chunk_idx not in rrf_scores:
                rrf_scores[chunk_idx] = 0.0
            rrf_scores[chunk_idx] += 1.0 / (k + rank)

        # 排序
        sorted_chunks = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        # 转换为结果格式
        fused_results = []
        for chunk_idx, rrf_score in sorted_chunks:
            chunk = self.chunks[chunk_idx]
            fused_results.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "metadata": chunk.metadata,
                "score": rrf_score,
                "retrieval_method": "rrf_fusion"
            })

        logger.debug(f"RRF 融合后剩余 {len(fused_results)} 条结果")
        return fused_results

    def _rerank_batch(
        self,
        jobs: List[Tuple[str, List[Dict[str, Any]]]],
        top_k: int = 5
    ) -> List[List[Dict[str, Any]]]:
        """Cross-encoder 批量重排：所有 (query, doc) 对一次 predict

        Args:
            jobs: [(query, candidates), ...]
        """
        try:
            pairs = [(q, c["content"]) for q, cands in jobs for c in cands]
            scores = np.asarray(self.reranker_model.predict(pairs, show_progress_bar=False))

            outputs, offset = [], 0
            for _, cands in jobs:
                cand_scores = scores[offset:offset + len(cands)]
                offset += len(cands)
                ranked = []
                for idx in np.argsort(cand_scores)[::-1][:top_k]:
                    result = cands[idx].copy()
                    result["score"] = float(cand_scores[idx])
                    result["retrieval_method"] = "reranked"
                    ranked.append(result)
                outputs.append(ranked)

            logger.debug(f"Rerank {len(pairs)} 对，返回 {len(outputs)} 组结果")
            return outputs

        except Exception as e:
            logger.error(f"Rerank 失败，降级为 RRF 排序: {e}")
            return [cands[:top_k] for _, cands in jobs]
