"""结构化日志配置"""

import logging
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


class StructuredFormatter(logging.Formatter):
    """结构化 JSON 日志格式化器"""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # 添加额外字段
        if hasattr(record, "user_id"):
            log_data["user_id"] = record.user_id
        if hasattr(record, "agent"):
            log_data["agent"] = record.agent
        if hasattr(record, "duration"):
            log_data["duration_ms"] = record.duration

        # 添加异常信息
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_data, ensure_ascii=False)


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """配置日志系统"""
    # 根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    # 清除现有 handlers
    root_logger.handlers.clear()

    # 控制台输出（开发模式：可读格式）
    console_handler = logging.StreamHandler(sys.stdout)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # 文件输出（生产模式：JSON 格式）
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(StructuredFormatter())
        root_logger.addHandler(file_handler)

    return root_logger


def log_agent_execution(
    agent_name: str,
    duration_ms: float,
    success: bool,
    user_id: str = "default",
    **kwargs
):
    """记录 Agent 执行日志"""
    logger = logging.getLogger(f"agent.{agent_name}")

    extra = {
        "agent": agent_name,
        "user_id": user_id,
        "duration": duration_ms,
        "success": success,
    }
    extra.update(kwargs)

    if success:
        logger.info(f"{agent_name} 执行成功", extra=extra)
    else:
        logger.error(f"{agent_name} 执行失败", extra=extra)
