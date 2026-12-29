#!/usr/bin/env python3
"""
测试标注流程 - 只标注 5 条样本
"""
import asyncio
import json
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from auto_annotate_100_samples import ChunkLevelAnnotator

async def main():
    # 初始化标注器
    annotator = ChunkLevelAnnotator(bonsai_url="http://localhost:8000")

    # 加载已有样本
    base_samples = annotator.load_existing_samples()

    # 只取前 2 条
    test_samples = base_samples[:2]
    print(f"\n✓ 测试样本：{len(test_samples)} 条\n")

    # 标注
    annotations = await annotator.annotate_dataset(test_samples)

    # 保存测试结果
    output_path = project_root / "data/evaluation/test_annotation_2samples.json"
    annotator.save_annotations(annotations, output_path)

if __name__ == "__main__":
    asyncio.run(main())
