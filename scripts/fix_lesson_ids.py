#!/usr/bin/env python3
"""修复 chunk 中的 lesson_id 空值"""
import pickle
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BM25_FILE = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index.pkl'
BACKUP_FILE = PROJECT_ROOT / 'data' / 'vectorstore' / 'bm25_index_backup.pkl'


def extract_lesson_id_from_path(section_path: str, source_file: str) -> str:
    """从 section_path 或 source_file 推断 lesson_id"""

    # 规则 1: 从 section_path 提取 "第X讲" 或 "X-Y"
    if section_path:
        # 匹配 "第1讲" "第2计" 等
        match = re.search(r'第(\d+)[讲计]', section_path)
        if match:
            num = match.group(1)
            return f"{num}-0"  # 默认子章节为 0

        # 匹配 "1.1" "2-3" 等
        match = re.search(r'(\d+)[.-](\d+)', section_path)
        if match:
            return f"{match.group(1)}-{match.group(2)}"

        # 匹配单独的数字
        match = re.search(r'第?(\d+)', section_path)
        if match:
            return f"{match.group(1)}-0"

    # 规则 2: 基于文件名映射
    if '36计' in source_file:
        # 36计可能包含计数
        match = re.search(r'第(\d+)计', section_path or '')
        if match:
            return f"{match.group(1)}-0"
        return "misc-36ji"  # 默认归类

    if '线上聊天手册' in source_file:
        return "misc-chat"  # 默认归类

    if '开场白' in source_file:
        return "misc-opening"  # 默认归类

    return "misc-other"  # 未知来源


def fix_lesson_ids():
    """修复所有空的 lesson_id"""

    print("加载数据...")
    with open(BM25_FILE, 'rb') as f:
        data = pickle.load(f)

    chunks = data['chunks']
    bm25_index = data['bm25_index']

    # 备份
    print(f"备份原文件到: {BACKUP_FILE}")
    with open(BACKUP_FILE, 'wb') as f:
        pickle.dump(data, f)

    # 统计
    empty_before = sum(1 for c in chunks if not c.metadata.get('lesson_id'))
    print(f"\n修复前: {empty_before} 个空 lesson_id")

    # 修复
    fixed_count = 0
    for chunk in chunks:
        if not chunk.metadata.get('lesson_id'):
            section_path = chunk.metadata.get('section_path', '')
            source_file = chunk.metadata.get('source_file', '')

            # 推断 lesson_id
            lesson_id = extract_lesson_id_from_path(section_path, source_file)
            chunk.metadata['lesson_id'] = lesson_id
            fixed_count += 1

    # 验证
    empty_after = sum(1 for c in chunks if not c.metadata.get('lesson_id'))
    print(f"修复后: {empty_after} 个空 lesson_id")
    print(f"成功修复: {fixed_count} 个")

    # 统计修复后的 lesson_id 分布
    lesson_ids = {}
    for c in chunks:
        lid = c.metadata.get('lesson_id', 'unknown')
        lesson_ids[lid] = lesson_ids.get(lid, 0) + 1

    print(f"\nlesson_id 分布 (Top 15):")
    for lid, count in sorted(lesson_ids.items(), key=lambda x: -x[1])[:15]:
        print(f"  {lid}: {count}")

    # 保存
    print(f"\n保存修复后的数据到: {BM25_FILE}")
    with open(BM25_FILE, 'wb') as f:
        pickle.dump({'bm25_index': bm25_index, 'chunks': chunks}, f)

    print("✅ 修复完成！")

    return chunks


if __name__ == '__main__':
    fix_lesson_ids()
