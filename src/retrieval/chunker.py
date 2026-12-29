"""结构感知分块器 v2 - 修复 chunk_id 重复问题

基于标题层级和段落语义的分块策略，保留完整案例
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class Chunk:
    """文本块"""
    chunk_id: str
    content: str
    metadata: Dict[str, Any]


class LoveKnowledgeChunker:
    """恋爱知识分块器

    策略：
    1. 按 section_path 分组（保持标题完整性）
    2. 段落内分块时避免截断案例（识别"案例："标记）
    3. 保留元信息（lesson_id, section_path, page_num）
    """

    def __init__(
        self,
        max_chunk_size: int = 512,
        overlap: int = 50,
        min_chunk_size: int = 100
    ):
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size

    def load_parsed_documents(self, parsed_dir: Path) -> List[Dict[str, Any]]:
        """加载所有解析后的文档"""
        documents = []
        for json_file in sorted(parsed_dir.glob("*.json")):
            with open(json_file, "r", encoding="utf-8") as f:
                doc = json.load(f)
                documents.append(doc)
        return documents

    def chunk_document(self, doc: Dict[str, Any]) -> List[Chunk]:
        """对单个文档分块"""
        chunks = []
        meta = doc["meta"]
        blocks = doc["blocks"]

        # 按 section_path 分组
        section_groups = self._group_by_section(blocks)

        # 全局 chunk counter
        chunk_counter = 0

        for section_path, section_blocks in section_groups.items():
            # 合并该节所有文本
            section_text = self._merge_section_blocks(section_blocks)

            if not section_text.strip():
                continue

            # 对长文本分块
            section_chunks = self._split_section_text(
                section_text,
                section_path,
                meta,
                section_blocks[0].get("page_num", 1),
                chunk_counter  # 传入当前 counter
            )

            # 更新 counter
            chunk_counter += len(section_chunks)
            chunks.extend(section_chunks)

        return chunks

    def _group_by_section(
        self,
        blocks: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """按 section_path 分组"""
        groups = {}
        for block in blocks:
            if block["block_type"] not in ["text", "title"]:
                continue

            path_key = " > ".join(block.get("section_path", []))
            if not path_key:
                path_key = "root"

            if path_key not in groups:
                groups[path_key] = []
            groups[path_key].append(block)

        return groups

    def _merge_section_blocks(self, blocks: List[Dict[str, Any]]) -> str:
        """合并一个 section 内的所有文本块"""
        texts = []
        for block in blocks:
            content = block.get("content", "").strip()
            if content:
                texts.append(content)
        return "\n".join(texts)

    def _split_section_text(
        self,
        text: str,
        section_path: str,
        meta: Dict[str, Any],
        page_num: int,
        start_counter: int  # 新增：起始 counter
    ) -> List[Chunk]:
        """对节文本分块（保留案例完整性）"""
        chunks = []

        # 先按段落分割
        paragraphs = text.split("\n")

        current_chunk = []
        current_length = 0
        chunk_counter = start_counter  # 从起始值开始

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_len = len(para)

            # 检查是否是案例开头（保持案例完整）
            # 注意：案例段即使超长也不按句拆散，否则会破坏上下文连贯
            is_case_start = any(
                marker in para for marker in ["案例：", "案例说明", "实战案例", "错误案例"]
            )

            # 如果当前段落超过最大块大小，强制分块
            if para_len > self.max_chunk_size:
                # 先保存当前块
                if current_chunk:
                    chunks.append(self._create_chunk(
                        current_chunk,
                        section_path,
                        meta,
                        page_num,
                        chunk_counter
                    ))
                    chunk_counter += 1
                    current_chunk = []
                    current_length = 0

                # 案例段：整段作为一个 chunk，不按句子切碎（保留上下文）
                if is_case_start:
                    if para_len >= self.min_chunk_size:
                        chunks.append(self._create_chunk(
                            [para],
                            section_path,
                            meta,
                            page_num,
                            chunk_counter
                        ))
                        chunk_counter += 1
                    continue

                # 普通超长段落按句子分割
                sentences = self._split_long_paragraph(para)
                for sent in sentences:
                    if current_length + len(sent) > self.max_chunk_size and current_chunk:
                        chunks.append(self._create_chunk(
                            current_chunk,
                            section_path,
                            meta,
                            page_num,
                            chunk_counter
                        ))
                        chunk_counter += 1
                        current_chunk = []
                        current_length = 0

                    current_chunk.append(sent)
                    current_length += len(sent)

                continue

            # 如果加入会超出大小，且不是案例开头，则分块
            if current_length + para_len > self.max_chunk_size and not is_case_start:
                if current_chunk:
                    chunks.append(self._create_chunk(
                        current_chunk,
                        section_path,
                        meta,
                        page_num,
                        chunk_counter
                    ))
                    chunk_counter += 1
                    current_chunk = []
                    current_length = 0

            current_chunk.append(para)
            current_length += para_len

        # 保存最后一个块
        if current_chunk and current_length >= self.min_chunk_size:
            chunks.append(self._create_chunk(
                current_chunk,
                section_path,
                meta,
                page_num,
                chunk_counter
            ))

        return chunks

    def _split_long_paragraph(self, para: str) -> List[str]:
        """分割超长段落"""
        # 按句号、问号、感叹号分句
        import re
        sentences = re.split(r'([。！？])', para)

        # 重新组合（保留标点）
        result = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                result.append(sentences[i] + sentences[i + 1])
            else:
                result.append(sentences[i])

        return result

    def _create_chunk(
        self,
        paragraphs: List[str],
        section_path: str,
        meta: Dict[str, Any],
        page_num: int,
        chunk_counter: int
    ) -> Chunk:
        """创建 Chunk 对象"""
        content = "\n".join(paragraphs)

        # 使用 document_id 确保唯一性
        doc_id = meta.get('document_id') or meta.get('lesson_id') or 'unknown'
        chunk_id = f"{doc_id}_chunk_{chunk_counter}"

        # lesson_id 可能为空字符串（部分文档无标准讲次编号），
        # 溯源不能断：先回退 document_id，再兜底 unknown
        lesson_id = meta.get('lesson_id') or doc_id or 'unknown'
        lesson_topic = meta.get('lesson_topic') or meta.get('title') or ''

        chunk_metadata = {
            "lesson_id": lesson_id,
            "lesson_topic": lesson_topic,
            "category": meta.get("category", ""),
            "section_path": section_path,
            "page_num": page_num,
            "source_file": meta.get("source_file", ""),
            "document_id": doc_id,
        }

        return Chunk(
            chunk_id=chunk_id,
            content=content,
            metadata=chunk_metadata
        )

    def chunk_all_documents(self, parsed_dir: Path) -> List[Chunk]:
        """处理所有文档"""
        documents = self.load_parsed_documents(parsed_dir)
        all_chunks = []

        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)

        return all_chunks
