"""健康检查和监控"""

import time
import logging
from typing import Dict, Any
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class HealthChecker:
    """健康检查器"""

    def __init__(self):
        self.start_time = time.time()
        self.request_count = 0
        self.error_count = 0
        self.last_request_time = None

    def record_request(self, success: bool = True):
        """记录请求"""
        self.request_count += 1
        if not success:
            self.error_count += 1
        self.last_request_time = time.time()

    def get_health_status(self) -> Dict[str, Any]:
        """获取健康状态"""
        uptime = time.time() - self.start_time

        # 检查必要的目录
        required_dirs = ["user_data", "models", "data"]
        dirs_ok = all(Path(d).exists() for d in required_dirs)

        # 计算成功率
        success_rate = (
            (self.request_count - self.error_count) / self.request_count * 100
            if self.request_count > 0
            else 100.0
        )

        status = {
            "status": "healthy" if dirs_ok and success_rate > 50 else "unhealthy",
            "timestamp": datetime.now().isoformat(),
            "uptime_seconds": round(uptime, 2),
            "requests": {
                "total": self.request_count,
                "errors": self.error_count,
                "success_rate": round(success_rate, 2),
            },
            "last_request": (
                datetime.fromtimestamp(self.last_request_time).isoformat()
                if self.last_request_time
                else None
            ),
            "checks": {"directories": dirs_ok},
        }

        return status


# 全局实例
health_checker = HealthChecker()
