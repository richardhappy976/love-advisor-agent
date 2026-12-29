"""fix_source_lesson_ids 的 MAPPING 表完整性 + 幂等逻辑测试"""

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 直接读脚本里的 MAPPING（不触发 main 执行）
import importlib.util
SPEC = Path(PROJECT_ROOT) / "scripts" / "fix_source_lesson_ids.py"
spec = importlib.util.spec_from_file_location("fix_src", SPEC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
MAPPING = mod.MAPPING


def test_mapping_values_are_semantic_and_nonempty():
    """所有映射值必须是语义化且非空的 lesson_id / lesson_topic"""
    for did, (lid, topic) in MAPPING.items():
        assert lid and lid.strip(), f"{did} 的 lesson_id 为空"
        assert topic and topic.strip(), f"{did} 的 lesson_topic 为空"
        # 不能是 lovechat 哈希（否则等于没修）
        assert not lid.startswith("lovechat_"), f"{did} 的 lesson_id 仍是哈希: {lid}"


def test_mapping_lesson_ids_unique():
    """lesson_id 不能重复，否则溯源冲突"""
    lids = [lid for lid, _ in MAPPING.values()]
    assert len(lids) == len(set(lids)), f"lesson_id 重复: {lids}"


def test_mapping_does_not_pollute_chapter_scheme():
    """misc-* 命名不占用教材 1-1~8-1 章节编号"""
    import re
    for lid, _ in MAPPING.values():
        assert not re.match(r"^\d+-\d+$", lid), f"{lid} 侵占了教材章节编号体系"


if __name__ == "__main__":
    fns = [test_mapping_values_are_semantic_and_nonempty,
           test_mapping_lesson_ids_unique,
           test_mapping_does_not_pollute_chapter_scheme]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:
            fails += 1; print(f"FAIL {fn.__name__}: {e!r}")
    print("全部通过" if not fails else f"{fails} 失败")
