"""JSON 修复工具

LLM 生成的 JSON 经常不规范，需要容错处理：
- 单引号 → 双引号
- 尾随逗号
- 注释（// 或 #）
- 多余的文本说明
- Unicode 转义错误
"""

import json
import re
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def extract_json_from_text(text: str) -> Optional[str]:
    """从文本中提取 JSON 块

    处理场景：
    1. 纯 JSON
    2. Markdown 代码块包裹
    3. JSON 前后有说明文字
    """
    text = text.strip()

    # 场景 1: 移除 Markdown 代码块标记
    if text.startswith("```"):
        # 移除开头的 ```json 或 ```
        text = re.sub(r'^```(?:json|JSON)?\s*\n?', '', text)
        # 移除结尾的 ```
        text = re.sub(r'\n?```\s*$', '', text)
        text = text.strip()

    # 场景 2: 提取第一个 { } 块
    start_idx = text.find("{")
    if start_idx == -1:
        return None

    # 从 start_idx 开始匹配平衡的大括号
    brace_count = 0
    end_idx = start_idx
    for i in range(start_idx, len(text)):
        if text[i] == '{':
            brace_count += 1
        elif text[i] == '}':
            brace_count -= 1
            if brace_count == 0:
                end_idx = i + 1
                break

    if brace_count != 0:
        # 尝试查找最后一个 }
        end_idx = text.rfind("}") + 1
        if end_idx <= start_idx:
            return None

    return text[start_idx:end_idx]


def fix_json_string(json_str: str) -> str:
    """修复常见的 JSON 格式错误

    Returns:
        修复后的 JSON 字符串
    """
    original = json_str

    # 1. 移除注释（// 和 # 风格）
    json_str = re.sub(r'//.*?$', '', json_str, flags=re.MULTILINE)
    json_str = re.sub(r'#.*?$', '', json_str, flags=re.MULTILINE)

    # 2. 单引号转双引号（使用 Python 字面量解析）
    # 这是最可靠的方法：先将 Python 字典字面量转为对象，再转回 JSON
    try:
        # 尝试将单引号 JSON 当作 Python 字面量解析
        import ast
        obj = ast.literal_eval(json_str)
        return json.dumps(obj, ensure_ascii=False)
    except (ValueError, SyntaxError):
        # 如果失败，用正则替换
        pass

    # 备用方案：正则替换单引号
    # 替换所有单引号为双引号（激进策略）
    json_str = json_str.replace("'", '"')

    # 3. 移除尾随逗号（对象和数组）
    json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

    return json_str


def parse_json_robust(text: str, fallback: Optional[Dict] = None) -> Dict[str, Any]:
    """鲁棒的 JSON 解析

    Args:
        text: 可能包含 JSON 的文本
        fallback: 解析失败时的默认返回值

    Returns:
        解析后的字典，失败则返回 fallback
    """
    fallback = fallback or {}

    try:
        # 尝试 1: 直接解析
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 尝试 2: 提取 JSON 块
    json_str = extract_json_from_text(text)
    if not json_str:
        logger.warning("未找到有效的 JSON 块")
        return fallback

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    # 尝试 3: 修复后解析
    try:
        fixed_json = fix_json_string(json_str)
        return json.loads(fixed_json)
    except json.JSONDecodeError as e:
        logger.error(f"JSON 解析失败（已尝试修复）: {e}")
        logger.debug(f"原始文本: {text[:500]}...")
        logger.debug(f"提取的 JSON: {json_str[:500]}...")
        return fallback


def validate_schema(data: Dict, required_keys: list) -> bool:
    """验证 JSON 数据是否包含必需的键

    Args:
        data: 解析后的字典
        required_keys: 必需的键列表

    Returns:
        是否通过验证
    """
    return all(key in data for key in required_keys)
