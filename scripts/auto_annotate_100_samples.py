#!/usr/bin/env python3
"""
自动标注 100 条测试样本
按 chunk 级别标注相关性，用于检索质量评估
"""
import asyncio
import json
import sys
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
import re

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.hybrid_retriever import HybridRetriever
from src.llm.bonsai_client import BonsaiClient

EXISTING_SAMPLES_PATH = project_root / "data/evaluation/auto_annotations.json"
OUTPUT_PATH = project_root / "data/evaluation/auto_annotated_100_chunks.json"
VECTORSTORE_PATH = project_root / "data/vectorstore"


class ChunkLevelAnnotator:
    def __init__(self, bonsai_url: str = "http://localhost:8000"):
        self.retriever = HybridRetriever(
            vectorstore_path=VECTORSTORE_PATH,
            use_reranker=False,  # 原始召回结果，不重排
            use_faiss=True,
        )
        self.llm_client = BonsaiClient(base_url=bonsai_url)

        # 加载索引
        print("加载检索索引...")
        import pickle
        chunks_file = project_root / "data/chunks/all_chunks.pkl"
        with open(chunks_file, 'rb') as f:
            chunks = pickle.load(f)
        self.retriever.build_index(chunks)
        print(f"✓ 索引构建完成，共 {len(chunks)} 个 chunks")

    def load_existing_samples(self) -> List[Dict]:
        """加载已有的 30 条样本"""
        with open(EXISTING_SAMPLES_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 提取唯一问题（去重）
        seen_queries = set()
        samples = []
        for anno in data['annotations']:
            query = anno['query']
            if query not in seen_queries:
                seen_queries.add(query)
                samples.append({"query": query, "source": "existing"})

        print(f"✓ 加载已有样本 {len(samples)} 条")
        return samples

    async def generate_variants(self, base_samples: List[Dict], target_count: int = 100) -> List[Dict]:
        """扩充样本到 100 条"""
        samples = base_samples.copy()
        need_count = target_count - len(samples)

        if need_count <= 0:
            return samples[:target_count]

        print(f"\n需要扩充 {need_count} 条样本...")

        # 从已有样本中随机抽取作为种子
        import random
        seed_samples = random.choices(base_samples, k=min(need_count, len(base_samples) * 3))

        for i, seed in enumerate(seed_samples):
            if len(samples) >= target_count:
                break

            try:
                variants = await self._generate_variant(seed['query'], count=1)
                for variant in variants:
                    samples.append({"query": variant, "source": "generated"})
                    print(f"  [{len(samples)}/{target_count}] ✓ 生成变体")
                    if len(samples) >= target_count:
                        break
            except Exception as e:
                print(f"  ✗ 生成失败: {e}")
                continue

        return samples[:target_count]

    async def _generate_variant(self, original_query: str, count: int = 1) -> List[str]:
        """用 LLM 生成问题变体"""
        prompt = f"""基于这个恋爱咨询问题，生成 {count} 个类似但不同场景的变体：

原问题：
{original_query}

要求：
1. 保持问题类型（冷淡/暧昧/冲突/邀约等）
2. 改变具体细节（对话内容、时间、背景）
3. 自然真实，像真人咨询
4. 每个变体一行，不加序号

只输出变体问题，不要解释："""

        response = await self.llm_client.generate(prompt)

        # 解析返回的变体（每行一个）
        variants = [line.strip() for line in response.strip().split('\n') if line.strip()]
        return variants[:count]

    async def annotate_chunk_relevance(self, query: str, chunk_content: str,
                                      lesson_topic: str, chunk_id: str) -> Tuple[int, str]:
        """用 LLM 判定 chunk 相关性"""
        prompt = f"""作为恋爱咨询专家，判断课程片段是否能回答用户问题。

用户问题：
{query}

课程片段 ID：{chunk_id}
课程主题：{lesson_topic}
课程内容：
{chunk_content[:800]}

评分标准：
- 3分：直接回答问题，包含具体方法或案例
- 2分：部分相关，提供相关思路或原则
- 1分：弱相关，仅概念性提及
- 0分：无关

输出格式（JSON）：
{{"score": 2, "reason": "简短原因"}}

只输出 JSON，不要额外文字："""

        try:
            response = await self.llm_client.generate(prompt)

            # 提取 JSON
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                score = int(result.get('score', 0))
                reason = result.get('reason', '')
                return score, reason
            else:
                return 0, "LLM 返回格式错误"
        except Exception as e:
            print(f"    ⚠ 标注失败: {e}")
            return 0, str(e)

    async def annotate_sample(self, sample: Dict, sample_id: str) -> Dict:
        """标注单个样本（chunk 级别）"""
        query = sample['query']

        # 1. 召回 top-20
        results = self.retriever.retrieve(query, top_k=20)

        # 2. 对每个 chunk 用 LLM 判定相关性
        chunk_annotations = []
        print(f"\n  标注样本 {sample_id}，召回 {len(results)} 个 chunks")

        for rank, result in enumerate(results, 1):
            chunk_id = result['chunk_id']
            chunk_content = result['content']
            chunk_metadata = result['metadata']

            score, reason = await self.annotate_chunk_relevance(
                query=query,
                chunk_content=chunk_content,
                lesson_topic=chunk_metadata.get('lesson_topic', ''),
                chunk_id=chunk_id
            )

            chunk_annotations.append({
                "chunk_id": chunk_id,
                "lesson_id": chunk_metadata.get('lesson_id', ''),
                "lesson_topic": chunk_metadata.get('lesson_topic', ''),
                "retrieval_rank": rank,
                "retrieval_score": result['score'],
                "relevance_score": score,
                "relevance_reason": reason
            })

            if score >= 2:
                print(f"    [{rank}] {chunk.chunk_id} → score={score} ✓")

        # 3. 构造标注结果
        annotation = {
            "sample_id": sample_id,
            "query": query,
            "source": sample['source'],
            "retrieved_chunks": chunk_annotations,
            "relevant_chunks": [
                c['chunk_id'] for c in chunk_annotations if c['relevance_score'] >= 2
            ],
            "annotated_at": datetime.now().isoformat()
        }

        return annotation

    async def annotate_dataset(self, samples: List[Dict]) -> List[Dict]:
        """批量标注数据集"""
        annotations = []

        for i, sample in enumerate(samples, 1):
            sample_id = f"sample_{i:03d}"
            print(f"\n[{i}/{len(samples)}] 处理样本 {sample_id}")

            try:
                annotation = await self.annotate_sample(sample, sample_id)
                annotations.append(annotation)

                # 避免过快请求 LLM
                await asyncio.sleep(0.5)

            except Exception as e:
                print(f"  ✗ 标注失败: {e}")
                continue

        return annotations

    def save_annotations(self, annotations: List[Dict], output_path: Path):
        """保存标注结果"""
        output_data = {
            "total": len(annotations),
            "method": "llm_chunk_level",
            "description": "基于混合检索 top-20 + LLM chunk 级别相关性判定",
            "created_at": datetime.now().isoformat(),
            "annotations": annotations
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"\n✅ 标注完成！")
        print(f"   保存路径: {output_path}")
        self.print_statistics(annotations)

    def print_statistics(self, annotations: List[Dict]):
        """打印统计信息"""
        if not annotations:
            print(f"\n⚠  无有效标注结果")
            return

        total_retrieved = sum(len(a['retrieved_chunks']) for a in annotations)
        total_relevant = sum(len(a['relevant_chunks']) for a in annotations)

        print(f"\n📊 标注统计：")
        print(f"   样本总数: {len(annotations)}")
        print(f"   召回 chunks: {total_retrieved}")
        print(f"   相关 chunks (score>=2): {total_relevant}")

        if total_retrieved > 0:
            print(f"   平均相关率: {total_relevant/total_retrieved*100:.1f}%")

        # 相关性分布
        score_dist = {0: 0, 1: 0, 2: 0, 3: 0}
        for anno in annotations:
            for chunk in anno['retrieved_chunks']:
                score = chunk['relevance_score']
                score_dist[score] += 1

        if total_retrieved > 0:
            print(f"\n   相关性分布：")
            for score in [3, 2, 1, 0]:
                count = score_dist[score]
                print(f"     {score}分: {count} ({count/total_retrieved*100:.1f}%)")


async def main():
    """主流程"""
    import argparse

    parser = argparse.ArgumentParser(description="自动标注 100 条测试样本")
    parser.add_argument(
        "--bonsai-url",
        type=str,
        default="http://localhost:8000",
        help="Bonsai API 地址"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_PATH),
        help="输出文件路径"
    )

    args = parser.parse_args()

    # 初始化标注器
    annotator = ChunkLevelAnnotator(bonsai_url=args.bonsai_url)

    # 1. 加载已有样本
    base_samples = annotator.load_existing_samples()

    # 2. 扩充到 100 条
    samples_100 = await annotator.generate_variants(base_samples, target_count=100)
    print(f"\n✓ 样本池构建完成：{len(samples_100)} 条")

    # 3. 标注
    annotations = await annotator.annotate_dataset(samples_100)

    # 4. 保存
    annotator.save_annotations(annotations, Path(args.output))


if __name__ == "__main__":
    asyncio.run(main())

