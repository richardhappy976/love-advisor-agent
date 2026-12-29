"""模型加载优化

1. 进程内共享：Embedding（bi-encoder）与 Reranker（cross-encoder）全进程只加载一份，
   server / UI / Orchestrator 中各自创建的 ResearchAgent 复用同一实例，避免重复占用内存
2. 预热加载：服务启动后在后台线程加载模型并跑一次推理，首个请求不再承担冷启动
3. 多进程共享：多 worker 部署时，Linux 下用 gunicorn --preload 在 fork 前加载模型，
   子进程通过 copy-on-write 共享只读权重页；macOS + MPS 下 fork 不安全且显存位于
   统一内存，无法跨进程共享，因此本地部署保持单进程
"""

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

_lock = threading.Lock()
_models = {}


def get_embedding_model(name: str = EMBEDDING_MODEL_NAME):
    """获取共享的 bi-encoder（SentenceTransformer），首次调用时加载"""
    with _lock:
        key = ("embedding", name)
        if key not in _models:
            from sentence_transformers import SentenceTransformer
            logger.info(f"加载 Embedding 模型: {name}")
            _models[key] = SentenceTransformer(name)
        return _models[key]


def get_reranker_model(name: str = RERANKER_MODEL_NAME):
    """获取共享的 cross-encoder（CrossEncoder），首次调用时加载

    bge-reranker-v2-m3 是带分类头的 cross-encoder，必须用 CrossEncoder.predict
    对 (query, doc) 对打分；用 SentenceTransformer.encode 只会得到池化向量，不是相关性分数
    """
    with _lock:
        key = ("reranker", name)
        if key not in _models:
            from sentence_transformers import CrossEncoder
            logger.info(f"加载 Reranker 模型: {name}")
            _models[key] = CrossEncoder(name, max_length=512)
        return _models[key]


def warmup_models(embedding_name: str = EMBEDDING_MODEL_NAME,
                  reranker_name: Optional[str] = RERANKER_MODEL_NAME):
    """预热：加载模型并各跑一次推理（触发 MPS/CPU kernel 初始化）"""
    try:
        get_embedding_model(embedding_name).encode(["预热"], normalize_embeddings=True)
        if reranker_name:
            get_reranker_model(reranker_name).predict([("预热", "预热")])
        logger.info("Embedding / Reranker 预热完成")
    except Exception as e:
        logger.error(f"模型预热失败: {e}")


def start_background_warmup(*callables):
    """在后台守护线程中依次执行预热函数，不阻塞服务启动"""
    def run():
        for fn in callables:
            try:
                fn()
            except Exception as e:
                logger.error(f"后台预热失败 {getattr(fn, '__name__', fn)}: {e}")

    t = threading.Thread(target=run, name="model-warmup", daemon=True)
    t.start()
    return t
