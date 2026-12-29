"""构建向量库和 BM25 索引"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.chunker import LoveKnowledgeChunker
from src.retrieval.hybrid_retriever import HybridRetriever
from src.data_validation import (
    validate_parsed_dir,
    format_report,
)
import pickle
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main(strict: bool = False, skip_validation: bool = False, parsed_dir: Path = None):
    # 路径配置
    if parsed_dir is None:
        parsed_dir = project_root / "data" / "parsed"
    else:
        parsed_dir = Path(parsed_dir)
    chunks_dir = project_root / "data" / "chunks"
    vectorstore_dir = project_root / "data" / "vectorstore"

    chunks_dir.mkdir(exist_ok=True)
    vectorstore_dir.mkdir(exist_ok=True)

    # Step 0: 数据完整性前置校验（fail-fast，避免静默产出溯源残缺索引）
    if skip_validation:
        logger.warning("已跳过数据完整性校验（--skip-validation）；溯源残缺风险自负")
    else:
        logger.info("=" * 50)
        logger.info("Step 0: 数据完整性校验")
        logger.info("=" * 50)
        report = validate_parsed_dir(parsed_dir, strict=strict)
        logger.info("\n" + format_report(report))
        if report.has_fatal:
            logger.error("数据校验发现致命问题，构建中止。")
            logger.error("请修复上述文档后重试；如确认可忽略，用 --skip-validation 强制构建。")
            sys.exit(1)

    # Step 1: 分块
    logger.info("=" * 50)
    logger.info("Step 1: 文档分块")
    logger.info("=" * 50)

    chunker = LoveKnowledgeChunker(
        max_chunk_size=512,
        overlap=50,
        min_chunk_size=100
    )

    chunks = chunker.chunk_all_documents(parsed_dir)
    logger.info(f"总共生成 {len(chunks)} 个文本块")

    # 保存 chunks
    chunks_file = chunks_dir / "all_chunks.pkl"
    with open(chunks_file, "wb") as f:
        pickle.dump(chunks, f)
    logger.info(f"Chunks 已保存到: {chunks_file}")

    # Step 2: 构建索引
    logger.info("=" * 50)
    logger.info("Step 2: 构建混合索引")
    logger.info("=" * 50)

    retriever = HybridRetriever(
        vectorstore_path=vectorstore_dir,
        use_reranker=True
    )

    retriever.build_index(chunks)

    # 保存 BM25 索引
    bm25_file = vectorstore_dir / "bm25_index.pkl"
    with open(bm25_file, "wb") as f:
        pickle.dump({
            "bm25_index": retriever.bm25_index,
            "chunks": retriever.chunks
        }, f)
    logger.info(f"BM25 索引已保存到: {bm25_file}")

    logger.info("=" * 50)
    logger.info("索引构建完成！")
    logger.info("=" * 50)

    # Step 3: 测试检索
    logger.info("\n" + "=" * 50)
    logger.info("Step 3: 测试检索")
    logger.info("=" * 50)

    test_queries = [
        "女生回复很慢，消息也变短了，怎么办？",
        "约她出来玩被拒绝了",
        "聊天总是被当成好人",
    ]

    for query in test_queries:
        logger.info(f"\n查询: {query}")
        results = retriever.retrieve(query, top_k=3)

        for i, result in enumerate(results, 1):
            logger.info(f"\n[{i}] 得分: {result['score']:.4f}")
            logger.info(f"来源: {result['metadata']['lesson_id']} - {result['metadata']['lesson_topic']}")
            logger.info(f"内容预览: {result['content'][:100]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建向量库")
    parser.add_argument("--strict", action="store_true",
                        help="lesson_id/lesson_topic 为空也视为致命错误")
    parser.add_argument("--skip-validation", action="store_true",
                        help="跳过数据完整性校验（不推荐）")
    parser.add_argument("--parsed-dir", type=Path, default=None,
                        help="解析文档目录（默认 data/parsed）")
    args = parser.parse_args()
    main(strict=args.strict, skip_validation=args.skip_validation,
         parsed_dir=args.parsed_dir)
