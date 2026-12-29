"""Prometheus 指标收集

零额外依赖：直接输出 prometheus 文本格式，不引入 prometheus_client。
指标在进程内存中记录，按 label 聚合。
"""

import threading
from typing import Dict, List, Tuple

#: 指标名 -> label 名称顺序（渲染时用真实 label 名，便于 Grafana 查询）
LABEL_NAMES: Dict[str, Tuple[str, ...]] = {
    "love_advisor_requests_total": ("method", "status"),
    "love_advisor_request_duration_ms": ("path",),
    "love_advisor_llm_calls_total": ("agent", "result"),
    "love_advisor_llm_duration_ms": ("agent",),
    "love_advisor_stage_duration_ms": ("agent",),
    "love_advisor_cache_total": ("result",),
    "love_advisor_llm_queue_depth": (),
}


class MetricsRegistry:
    """极简指标注册表（Counter + Histogram）"""

    def __init__(self) -> None:
        self._counters: Dict[str, Dict[Tuple[str, ...], int]] = {}
        self._histograms: Dict[str, Dict[Tuple[str, ...], List[float]]] = {}
        self._lock = threading.Lock()

    def incr(self, name: str, labels: Tuple[str, ...] = ()) -> None:
        with self._lock:
            bucket = self._counters.setdefault(name, {})
            bucket[labels] = bucket.get(labels, 0) + 1

    def observe(self, name: str, value: float, labels: Tuple[str, ...] = ()) -> None:
        with self._lock:
            bucket = self._histograms.setdefault(name, {})
            bucket.setdefault(labels, []).append(value)

    def snapshot(self) -> str:
        """输出 Prometheus 文本格式（exposition format 0.0.4）"""
        lines: List[str] = []
        with self._lock:
            counters = {k: dict(v) for k, v in self._counters.items()}
            histograms = {k: dict(v) for k, v in self._histograms.items()}

        for name in sorted(counters):
            for labels, val in sorted(counters[name].items()):
                lines.append(f"{_render(name, labels)} {val}")

        for name in sorted(histograms):
            for labels, values in sorted(histograms[name].items()):
                if not values:
                    continue
                lines.append(f"{_render(name, labels, '_sum')} {sum(values)}")
                lines.append(f"{_render(name, labels, '_count')} {len(values)}")

        return ("\n".join(lines) + "\n") if lines else "# no metrics yet\n"


def _render(name: str, labels: Tuple[str, ...], suffix: str = "") -> str:
    metric = name + suffix
    if not labels:
        return metric
    names = LABEL_NAMES.get(name) or tuple(f"label_{i}" for i in range(len(labels)))
    pairs = [
        f'{names[i] if i < len(names) else f"label_{i}"}="{_escape(v)}"'
        for i, v in enumerate(labels)
    ]
    return f"{metric}{{{','.join(pairs)}}}"


def _escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


#: 全局单例
registry = MetricsRegistry()


# ---------------- 预定义指标 ----------------
def record_request(method: str, path: str, status_code: int, duration_ms: float) -> None:
    registry.incr("love_advisor_requests_total", (method, str(status_code)))
    registry.observe("love_advisor_request_duration_ms", duration_ms, (path,))


def record_llm_call(agent: str, duration_ms: float, ok: bool) -> None:
    registry.incr("love_advisor_llm_calls_total", (agent, "ok" if ok else "error"))
    registry.observe("love_advisor_llm_duration_ms", duration_ms, (agent,))


def record_stage(agent: str, duration_ms: float) -> None:
    registry.observe("love_advisor_stage_duration_ms", duration_ms, (agent,))


def record_cache(hit: bool) -> None:
    registry.incr("love_advisor_cache_total", ("hit" if hit else "miss",))


def record_queue_depth(depth: int) -> None:
    registry.observe("love_advisor_llm_queue_depth", float(depth))
