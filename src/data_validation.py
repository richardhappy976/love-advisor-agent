"""知识库数据完整性校验

在 build_vectorstore 之前对 data/parsed/*.json 做健康检查，避免静默产出
溯源残缺的索引。

分级：
- FATAL：缺 document_id / 缺 title / 缺 blocks / block 结构损坏 -> 中止构建
- WARNING：lesson_id / lesson_topic 为空 -> 默认放行但在报告里列出；
           --strict 时升级为 FATAL

这两个级别区分「无法溯源/结构损坏」和「可降级溯源」两类问题：
document_id 是 chunk 唯一性的根基，缺了必然 id 冲突，必须中止；
lesson_id 为空虽然影响讲次溯源，但已有 document_id 兜底（chunker 已处理），
属于数据质量问题，允许观察后再决定是否修。
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class ValidationReport:
    """校验报告"""
    total: int = 0
    fatal: List[str] = field(default_factory=list)   # (文件名, 原因)
    warnings: List[str] = field(default_factory=list)
    ok: List[str] = field(default_factory=list)

    @property
    def has_fatal(self) -> bool:
        return bool(self.fatal)

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)


#: 致命字段：缺失即中止（chunk 唯一性/溯源根基）
FATAL_META_FIELDS = ("document_id", "title", "source_file")


def validate_parsed_dir(
    parsed_dir: Path,
    *,
    strict: bool = False,
    warn_on_missing_lesson: bool = True,
) -> ValidationReport:
    """校验解析后的文档目录

    Args:
        parsed_dir: data/parsed 目录
        strict: True 时，lesson_id/lesson_topic 为空也视为 fatal
        warn_on_missing_lesson: True 时，lesson 空值产生 warning

    Returns:
        ValidationReport
    """
    report = ValidationReport()
    parsed_dir = Path(parsed_dir)

    if not parsed_dir.exists():
        report.fatal.append((str(parsed_dir), "目录不存在"))
        return report

    files = sorted(parsed_dir.glob("*.json"))
    report.total = len(files)
    if not files:
        report.fatal.append((str(parsed_dir), "没有找到任何 .json 文件"))
        return report

    for f in files:
        reason = _validate_one(f, strict, warn_on_missing_lesson)
        if reason is None:
            report.ok.append(f.name)
        elif reason[0] == "fatal":
            report.fatal.append((f.name, reason[1]))
        else:
            report.warnings.append((f.name, reason[1]))

    return report


def _validate_one(path: Path, strict: bool, warn_on_missing_lesson: bool):
    """单个文档校验。返回 (级别, 原因) 或 None 表示通过"""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except json.JSONDecodeError as e:
        return ("fatal", f"JSON 解析失败: {e}")
    except Exception as e:
        return ("fatal", f"读取失败: {e}")

    meta = doc.get("meta") or {}

    # 致命字段
    for field in FATAL_META_FIELDS:
        if not _nonempty(meta.get(field)):
            return ("fatal", f"meta 缺少必填字段 {field!r}")

    # blocks 结构
    blocks = doc.get("blocks")
    if blocks is None:
        return ("fatal", "缺少 blocks")
    if not isinstance(blocks, list) or len(blocks) == 0:
        return ("fatal", "blocks 为空")

    for i, b in enumerate(blocks):
        if not isinstance(b, dict):
            return ("fatal", f"blocks[{i}] 不是对象")
        if not _nonempty(b.get("content")):
            return ("fatal", f"blocks[{i}] 缺 content")
        if b.get("block_type") not in ("text", "title"):
            return ("fatal", f"blocks[{i}] block_type 非法: {b.get('block_type')!r}")

    # 警告字段
    missing = []
    if not _nonempty(meta.get("lesson_id")):
        missing.append("lesson_id")
    if not _nonempty(meta.get("lesson_topic")):
        missing.append("lesson_topic")

    if missing:
        reason = "缺少 " + "、".join(missing)
        if strict:
            return ("fatal", reason)
        if warn_on_missing_lesson:
            return ("warning", reason)

    return None


def _nonempty(v) -> bool:
    return bool(v is not None and str(v).strip())


def format_report(report: ValidationReport) -> str:
    """生成人类可读的报告文本"""
    lines = []
    lines.append(f"校验文档数：{report.total}")
    lines.append(f"通过：{len(report.ok)}  警告：{len(report.warnings)}  致命：{len(report.fatal)}")

    if report.warnings:
        lines.append("\n警告（可降级溯源，建议修复）：")
        for name, reason in report.warnings:
            lines.append(f"  - {name}: {reason}")

    if report.fatal:
        lines.append("\n致命（必须修复才能构建）：")
        for name, reason in report.fatal:
            lines.append(f"  - {name}: {reason}")

    return "\n".join(lines)
