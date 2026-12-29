#!/usr/bin/env python3
"""修复 data/parsed/*.json 中缺失的 lesson_id / lesson_topic（根治，改源数据）

此前 fix_lesson_ids.py 修的是构建后的 bm25_index.pkl，治标不治本：
每次重新 build_vectorstore，空 lesson_id 又会出现。本脚本直接修源 JSON，
下次构建自然携带正确 lesson_id。

设计：
- 幂等：只处理 lesson_id 为空的对象，可重复执行
- 精确：按 document_id 定位（不靠中文文件名，避免改名失效）
- 安全：修改前备份到 data/parsed/.backup/
- 可控：--dry-run 先预览，不加参数才真正写入

用法：
    python scripts/fix_source_lesson_ids.py --dry-run    # 预览
    python scripts/fix_source_lesson_ids.py              # 实际修复
"""

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

PARSED_DIR = PROJECT_ROOT / "data" / "parsed"
BACKUP_DIR = PARSED_DIR / ".backup"

#: document_id -> (lesson_id, lesson_topic)
#: 命名依据：
#:  - 两个独立 PDF（未分类）用 misc-<主题>
#:  - 3 篇同属「聊天开场白【3项】」category，按内容递进序 misc-opening-1/2/3
#:  - 刻意不占用教材 1-1~8-1 的章节编号体系，避免污染既有溯源
MAPPING = {
    "lovechat_ba4fbb04af8920c6": ("misc-36ji", "36计"),
    "lovechat_ead01b462ccd8f73": ("misc-chat", "线上聊天手册"),
    "lovechat_714184cfc14e38fe": ("misc-opening-1", "开场白注意事项"),
    "lovechat_57dcce4c8dc87176": ("misc-opening-2", "高情商的打招呼开场白"),
    "lovechat_b94032d38fddd83b": ("misc-opening-3", "很实用的8种聊天开场白方式"),
}


def scan() -> list:
    """返回需要修复的文件列表 [(path, doc_id, 新lesson_id, 新lesson_topic)]"""
    targets = []
    for f in sorted(PARSED_DIR.glob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[skip] {f.name}: 读取失败 {e}")
            continue
        did = (doc.get("meta") or {}).get("document_id", "")
        if did not in MAPPING:
            continue
        new_lid, new_topic = MAPPING[did]
        cur_lid = (doc.get("meta") or {}).get("lesson_id", "")
        if cur_lid and str(cur_lid).strip():
            continue  # 已有值，幂等跳过
        targets.append((f, did, new_lid, new_topic))
    return targets


def backup():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = BACKUP_DIR / stamp
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(PARSED_DIR.glob("*.json")):
        shutil.copy2(f, dst / f.name)
    return dst


def apply(dry_run: bool):
    targets = scan()
    print(f"发现 {len(targets)} 个待修复文档\n")

    if not targets:
        print("没有需要修复的文档（lesson_id 已全部就绪）。")
        return

    for f, did, new_lid, new_topic in targets:
        print(f"  {f.name}")
        print(f"    lesson_id:   '' -> {new_lid}")
        print(f"    lesson_topic: '' -> {new_topic}")
    print()

    if dry_run:
        print("[dry-run] 未实际修改。去掉 --dry-run 后执行。")
        return

    backup_dir = backup()
    print(f"已备份到: {backup_dir}\n")

    for f, did, new_lid, new_topic in targets:
        doc = json.loads(f.read_text(encoding="utf-8"))
        doc["meta"]["lesson_id"] = new_lid
        doc["meta"]["lesson_topic"] = new_topic
        f.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  ✓ 修复 {f.name}")

    print(f"\n完成：修复 {len(targets)} 个文档。下次 build_vectorstore 将携带正确 lesson_id。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="修复 parsed 源数据缺失的 lesson_id")
    ap.add_argument("--dry-run", action="store_true", help="预览不写盘")
    args = ap.parse_args()
    apply(dry_run=args.dry_run)
