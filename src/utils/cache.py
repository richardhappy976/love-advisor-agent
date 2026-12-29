"""多级缓存系统

L1: 进程内 LRU（OrderedDict，带 TTL）
L2: Redis（可选，未安装或连不上时自动跳过）
L3: 磁盘（JSON 文件，进程重启后仍可命中）

查找顺序 L1 → L2 → L3，下层命中后回填上层。
值统一用 JSON 序列化：不用 pickle，避免从 Redis/磁盘反序列化时执行任意代码。
"""

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from .opt_config import get_opt_config

logger = logging.getLogger(__name__)


class MultiLevelCache:
    """多级缓存

    使用方式：
    ```python
    cache = get_cache()
    result = cache.get(key)
    if result is None:
        result = expensive_computation()
        cache.set(key, result, ttl=3600)
    ```
    """

    def __init__(
        self,
        cache_dir: str = "data/cache",
        l1_max_size: int = 256,
        redis_url: Optional[str] = None,
        key_prefix: str = "love_advisor",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.l1_max_size = l1_max_size
        self.key_prefix = key_prefix

        self._l1: "OrderedDict[str, tuple]" = OrderedDict()  # key -> (expire_at, value)
        self._lock = threading.Lock()

        self.redis = self._connect_redis(redis_url) if redis_url else None

        self.stats = {"l1_hits": 0, "l2_hits": 0, "l3_hits": 0, "misses": 0, "sets": 0}

    @staticmethod
    def _connect_redis(redis_url: str):
        """连接 Redis；失败返回 None（降级为 L1 + L3）"""
        try:
            import redis
            client = redis.Redis.from_url(redis_url, socket_timeout=0.5, socket_connect_timeout=0.5)
            client.ping()  # Redis() 构造不会真正建连，需要 ping 确认可用
            logger.info(f"Redis 缓存已连接: {redis_url}")
            return client
        except Exception as e:
            logger.warning(f"Redis 不可用（{e}），缓存降级为 内存 + 磁盘")
            return None

    def _full_key(self, key: str) -> str:
        return f"{self.key_prefix}:{key}"

    def _disk_path(self, key: str) -> Path:
        # 用哈希做文件名，避免 key 中的特殊字符
        return self.cache_dir / f"{hashlib.md5(key.encode('utf-8')).hexdigest()}.json"

    def _l1_put(self, key: str, expire_at: float, value: Any):
        with self._lock:
            self._l1[key] = (expire_at, value)
            self._l1.move_to_end(key)
            while len(self._l1) > self.l1_max_size:
                self._l1.popitem(last=False)

    def get(self, key: str) -> Optional[Any]:
        """获取缓存，未命中或已过期返回 None"""
        now = time.time()

        # L1
        with self._lock:
            item = self._l1.get(key)
            if item is not None:
                if item[0] > now:
                    self._l1.move_to_end(key)
                    self.stats["l1_hits"] += 1
                    return item[1]
                del self._l1[key]

        # L2
        if self.redis is not None:
            try:
                raw = self.redis.get(self._full_key(key))
                if raw is not None:
                    payload = json.loads(raw)
                    self._l1_put(key, payload["expire_at"], payload["value"])
                    self.stats["l2_hits"] += 1
                    return payload["value"]
            except Exception as e:
                logger.warning(f"Redis 读取失败: {e}")

        # L3
        path = self._disk_path(key)
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload["expire_at"] > now:
                    self._l1_put(key, payload["expire_at"], payload["value"])
                    self._redis_put(key, payload)
                    self.stats["l3_hits"] += 1
                    return payload["value"]
                path.unlink(missing_ok=True)  # 过期文件惰性清理
            except Exception as e:
                logger.warning(f"磁盘缓存读取失败: {e}")

        self.stats["misses"] += 1
        return None

    def _redis_put(self, key: str, payload: dict):
        if self.redis is None:
            return
        ttl = int(payload["expire_at"] - time.time())
        if ttl <= 0:
            return
        try:
            self.redis.setex(self._full_key(key), ttl, json.dumps(payload, ensure_ascii=False))
        except Exception as e:
            logger.warning(f"Redis 写入失败: {e}")

    def set(self, key: str, value: Any, ttl: int = 3600):
        """写入三级缓存；值无法 JSON 序列化时跳过缓存（不影响主流程）"""
        expire_at = time.time() + ttl
        payload = {"expire_at": expire_at, "value": value}
        try:
            serialized = json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError) as e:
            logger.warning(f"缓存值不可 JSON 序列化，跳过缓存: {key} ({e})")
            return

        self.stats["sets"] += 1
        self._l1_put(key, expire_at, value)
        self._redis_put(key, payload)

        # 先写临时文件再原子替换，避免并发读到半个文件
        path = self._disk_path(key)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(serialized, encoding="utf-8")
            os.replace(tmp, path)
        except Exception as e:
            logger.warning(f"磁盘缓存写入失败: {e}")
            tmp.unlink(missing_ok=True)

    def get_stats(self) -> dict:
        """缓存统计（命中率按请求次数计算）"""
        hits = self.stats["l1_hits"] + self.stats["l2_hits"] + self.stats["l3_hits"]
        total = hits + self.stats["misses"]
        return {
            **self.stats,
            "hit_rate": hits / total if total else 0.0,
            "redis_available": self.redis is not None,
        }


@lru_cache(maxsize=1)
def get_cache() -> MultiLevelCache:
    """全局缓存实例（按配置构建，首次调用时初始化）"""
    cfg = get_opt_config().get("cache", {})
    return MultiLevelCache(
        cache_dir=cfg.get("disk_dir", "data/cache"),
        l1_max_size=cfg.get("l1_max_size", 256),
        redis_url=cfg.get("redis_url") if cfg.get("redis_enabled", True) else None,
        key_prefix=cfg.get("key_prefix", "love_advisor"),
    )
