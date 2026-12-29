"""推理优化配置加载（configs/optimization_config.yaml）"""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "optimization_config.yaml"


@lru_cache(maxsize=1)
def get_opt_config() -> Dict[str, Any]:
    """读取优化配置；文件缺失或解析失败时返回空 dict，各模块使用代码内默认值"""
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning(f"优化配置加载失败，使用默认值: {e}")
        return {}
