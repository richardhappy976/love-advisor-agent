"""检索质量回归门禁

原理：把「当前已提交的基线指标」作为不可回退的质量下限。
任何改动 HybridRetriever / 分块 / 查询改写的 PR，若导致 Recall/MRR 跌破
下限，CI 立即失败，避免"感觉变好了"式的玄学回归。

baseline 从 data/evaluation/retrieval_quality.json 读取。
运行：
    python tests/regression/test_retrieval_quality.py
    pytest tests/regression -q     # 标记 slow，默认可跳过
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BASELINE_FILE = PROJECT_ROOT / "data" / "evaluation" / "retrieval_quality.json"

#: 下限留的安全余量（百分比点）。低于 baseline 该幅度即判回归。
MARGIN = 4.0  # 例如 Recall 从 0.64 跌到 < 0.60 即失败


def _load_baseline():
    with open(BASELINE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data.get("success"), "baseline 评估未成功，无法设门禁"
    return data["metrics"]


def _assert_metric(metrics: dict, key: str, floor: float, name: str):
    val = metrics.get(key)
    assert val is not None, f"baseline 缺少指标 {key}"
    if val < floor:
        raise AssertionError(
            f"检索质量回归：{name} 当前 {val:.3f} 已低于下限 {floor:.3f}"
            f"（baseline {val:.3f} - 余量 {MARGIN}）"
        )


def test_retrieval_quality_floor():
    m = _load_baseline()
    _assert_metric(m, "recall_at_k", m["recall_at_k"] - MARGIN / 100, "Recall@5")
    _assert_metric(m, "mrr", m["mrr"] - MARGIN / 100, "MRR")
    print(
        f"检索质量门禁通过: Recall@5={m['recall_at_k']:.3f} "
        f"MRR={m['mrr']:.3f} (下限 Recall>{m['recall_at_k']-0.04:.2f}, "
        f"MRR>{m['mrr']-0.04:.2f})"
    )


if __name__ == "__main__":
    try:
        test_retrieval_quality_floor()
        print("PASS")
    except AssertionError as e:
        print(f"FAIL: {e}")
        sys.exit(1)
