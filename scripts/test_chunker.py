"""测试分块功能（不依赖模型下载）"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.chunker import LoveKnowledgeChunker
import json


def main():
    parsed_dir = project_root / "data" / "parsed"

    if not parsed_dir.exists():
        print(f"错误：{parsed_dir} 不存在")
        return

    # 初始化分块器
    chunker = LoveKnowledgeChunker(
        max_chunk_size=512,
        overlap=50,
        min_chunk_size=100
    )

    # 加载一个文档测试
    test_file = parsed_dir / "2-2_聊天中的窗口识别_lovechat_29cb4f09ee5f4557.json"

    if not test_file.exists():
        print(f"测试文件不存在: {test_file}")
        return

    with open(test_file, "r", encoding="utf-8") as f:
        doc = json.load(f)

    print("=" * 60)
    print(f"测试文档: {doc['meta']['lesson_id']} - {doc['meta']['lesson_topic']}")
    print(f"总页数: {doc['meta']['page_count']}")
    print(f"总块数: {len(doc['blocks'])}")
    print("=" * 60)

    # 分块
    chunks = chunker.chunk_document(doc)

    print(f"\n生成 {len(chunks)} 个文本块\n")

    # 显示前 3 个块
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n{'='*60}")
        print(f"块 #{i}")
        print(f"ID: {chunk.chunk_id}")
        print(f"Section: {chunk.metadata['section_path']}")
        print(f"长度: {len(chunk.content)} 字符")
        print(f"\n内容预览:")
        print(chunk.content[:200])
        if len(chunk.content) > 200:
            print("...")

    # 测试所有文档
    print("\n" + "=" * 60)
    print("处理所有文档...")
    print("=" * 60)

    all_chunks = chunker.chunk_all_documents(parsed_dir)

    print(f"\n总共生成 {len(all_chunks)} 个文本块")

    # 统计信息
    chunk_sizes = [len(c.content) for c in all_chunks]
    print(f"平均块大小: {sum(chunk_sizes) / len(chunk_sizes):.0f} 字符")
    print(f"最小块: {min(chunk_sizes)} 字符")
    print(f"最大块: {max(chunk_sizes)} 字符")

    # 按课程统计
    lessons = {}
    for chunk in all_chunks:
        lesson_id = chunk.metadata['lesson_id']
        lessons[lesson_id] = lessons.get(lesson_id, 0) + 1

    print(f"\n按课程统计（前 10）:")
    for lesson_id, count in sorted(lessons.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {lesson_id}: {count} 块")


if __name__ == "__main__":
    main()
