"""RAG 检索系统

惰性导入（PEP 562）：`from src.retrieval import LoveKnowledgeChunker` 保持可用，
但不会因为导入轻量 chunker / query_rewriter 而连带加载 hybrid_retriever 里的
sentence-transformers / chromadb / faiss 等重依赖，便于纯函数单元测试零重依赖运行。
"""

from typing import TYPE_CHECKING

__all__ = [
    "LoveKnowledgeChunker",
    "HybridRetriever",
    "QueryRewriter",
]

_LAZY = {
    "LoveKnowledgeChunker": (".chunker", "LoveKnowledgeChunker"),
    "HybridRetriever": (".hybrid_retriever", "HybridRetriever"),
    "QueryRewriter": (".query_rewriter", "QueryRewriter"),
}

if TYPE_CHECKING:
    from .chunker import LoveKnowledgeChunker
    from .hybrid_retriever import HybridRetriever
    from .query_rewriter import QueryRewriter


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr = target
    value = getattr(import_module(module_name, __name__), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)
