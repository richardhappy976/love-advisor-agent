"""查询改写模块

策略：
1. 术语映射（规则，零成本）
2. 多查询生成（一次 LLM 调用）
3. HyDE（低分时条件触发）
"""

from typing import List, Optional
import re


class QueryRewriter:
    """查询改写器"""

    # 恋爱术语词典（用户口语 → 专业术语）
    TERM_MAPPING = {
        "回复慢": ["反感窗口", "兴趣下降", "窗口识别"],
        "回复快": ["好感窗口", "兴趣提升", "窗口识别"],
        "消息短": ["反感窗口", "敷衍回复", "兴趣下降"],
        "聊不下去": ["废物测试", "需求感", "话题延展"],
        "被拒绝": ["拒绝应对", "反感窗口", "关系推进"],
        "要不要表白": ["表白时机", "关系升级", "暧昧期"],
        "怎么约": ["邀约技巧", "关系推进", "服从性测试"],
        "冷战": ["关系修复", "情绪管理", "挽回策略"],
        "需求感": ["需求感", "高价值展示", "吸引力"],
        "废物测试": ["废物测试", "测试应对", "框架"],
        "窗口": ["窗口识别", "好感窗口", "反感窗口"],
    }

    def __init__(self, llm_client=None):
        """
        Args:
            llm_client: 可选的 LLM 客户端，用于多查询生成
        """
        self.llm_client = llm_client

    def rewrite(self, query: str) -> List[str]:
        """查询改写主函数

        Returns:
            扩展后的查询列表（包含原查询）
        """
        queries = [query]  # 原始查询

        # 1. 术语映射（规则）
        mapped_terms = self._map_terms(query)
        queries.extend(mapped_terms)

        # 2. 多查询生成（LLM）
        if self.llm_client:
            generated = self._generate_multi_queries(query)
            queries.extend(generated)

        # 去重
        unique_queries = list(dict.fromkeys(queries))

        return unique_queries

    def _map_terms(self, query: str) -> List[str]:
        """术语映射：将口语映射到专业术语"""
        mapped = []

        for colloquial, formal_terms in self.TERM_MAPPING.items():
            if colloquial in query:
                # 替换为专业术语
                for term in formal_terms:
                    new_query = query.replace(colloquial, term)
                    if new_query != query:
                        mapped.append(new_query)

        return mapped

    def _generate_multi_queries(self, query: str, num_queries: int = 2) -> List[str]:
        """使用 LLM 生成多个等价查询

        TODO: 实现 LLM 调用
        """
        # 暂时返回空列表，等 LLM 客户端实现后补充
        return []

    def generate_hyde_document(self, query: str) -> Optional[str]:
        """生成假设文档（HyDE）

        仅在初次检索得分过低时调用

        TODO: 实现 LLM 调用
        """
        return None
