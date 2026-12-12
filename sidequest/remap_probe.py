"""旁路第二阶段：经验身份能否"自动重映射"——类级 w_f 跨世界对齐探路。

背景：
- 第一阶段已证：骨架级 w 跨世界归零的主因是经验身份指错对象（B-aligned oracle 能救回）。
- D6/D8 的类级 w_f 用 legacy 特征 f(S)=(len,1[0∈S],sum%2)，恰好把世界A真骨架 (4,3,0)
  与世界B真骨架 (3,2,0) 归入同一类 (3,1,1)——天然的跨世界对齐通道。
- D6/D8 只在同世界/换出题器测过类级，**从未测过类级跨世界**。本驱动填这个空。

设计（养成世界A，测量世界B，全部真实养成无 oracle）：
  载体 × 测量条件：
    - 骨架级 w (D7)：A-native 养成，世界B测 → 预期失败（复现第一阶段）
    - 类级 w_f (D8)：A-native 养成，世界B测 → 本实验关键读数
  两个出题器：PEAKED-A / UNIFORM
  测量：世界B留出 800–1600，K=3, λ=1。

判据（描述性，非主线门）：
  Q1: 类级养成后 w_f 在 A 真骨架类的计数 > 0（养成生效）
  Q2: 类级 w_f 在世界B的 D > 骨架级 w 在世界B的 D（自动对齐优于身份锁定）
  Q3: 类级 w_f 世界B命中水平 > base（真的带来增益）

用法：python remap_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402

TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
BLOCK = d7.D7_BLOCK
HOLDOUT_B = d7.D7_B_HOLDOUT
EVNAME = "E3"
LAM = d7.LAMBDA


def _mean(xs):
    return Fraction(sum(xs), len(xs)) if xs else Fraction(0)


def wf_audit(wf, cls):
    return wf[d8.FEATURES.index(cls)] if cls in d8.FEATURES else None


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks_a, tasks_b = d7._tasks()
    idx = range(*HOLDOUT_B)

    # ---------- 骨架级：世界A养成（复用第一阶段口径） ----------
    s0 = (tasks_a[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    st_skel, _ = d7.run_steps(tasks_a, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0, lam=LAM)
    g_A, w_skel = st_skel[0], st_skel[1]

    # ---------- 类级：世界A养成（D8 的 run_steps_f） ----------
    s0f = (tasks_a[BLOCK[0]]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_f, rec_f = d8.run_steps_f(tasks_a, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0f, lam=LAM)
    g_Af, wf = st_f[0], st_f[1]

    cls_ab = d8._feat(TRUTH_A)
    cls_b = d8._feat(TRUTH_B)
    wa_cls = wf_audit(wf, cls_ab)
    if wa_cls is None or wa_cls <= 0:
        raise d8.ApparatusError(f"类级养成未使共享类 {cls_ab} 计数为正：{wa_cls}")

    cells = {}
    for prop in ("PEAKED-A", "UNIFORM"):
        # base：骨架级 w=0
        base = d7.measure_holdout(s0, tasks_b, idx, EVNAME, prop, lam=LAM)
        cells[f"{prop}|skel-base"] = {
            "level": str(_mean([h["hit"] for h in base])),
            "n": len(base),
        }
        # 骨架级 A-native（经验身份锁在A骨架）
        sk = d7.measure_holdout(st_skel, tasks_b, idx, EVNAME, prop, lam=LAM)
        cells[f"{prop}|skel-A-native"] = {
            "level": str(_mean([h["hit"] for h in sk])),
            "n": len(sk),
        }
        # 类级 A-native（经验按类对齐，含 A/B 共享类）
        cl = d8.measure_holdout_f(st_f, tasks_b, idx, EVNAME, prop, lam=LAM)
        cells[f"{prop}|class-A-native"] = {
            "level": str(_mean([h["hit"] for h in cl])),
            "n": len(cl),
        }
        # 类级 oracle 上界（往共享类注入计数，验证类级通道可达性）
        wf_or = list(wf)
        wf_or[d8.FEATURES.index(cls_ab)] += 13
        st_or = (g_Af, tuple(wf_or), 0)
        orc = d8.measure_holdout_f(st_or, tasks_b, idx, EVNAME, prop, lam=LAM)
        cells[f"{prop}|class-oracle"] = {
            "level": str(_mean([h["hit"] for h in orc])),
            "n": len(orc),
        }

    deltas = {}
    for prop in ("PEAKED-A", "UNIFORM"):
        b = Fraction(cells[f"{prop}|skel-base"]["level"])
        for name in ("skel-A-native", "class-A-native", "class-oracle"):
            deltas[f"{prop}|{name}"] = str(Fraction(cells[f"{prop}|{name}"]["level"]) - b)

    result = {
        "schema": "sidequest-remap-probe-v1",
        "note": "旁路探索，非主线判词；类级跨世界是 D6/D8 从未测过的组合。",
        "setup": {
            "truth_A": list(TRUTH_A), "truth_B": list(TRUTH_B),
            "shared_class": list(cls_ab), "truth_B_class": list(cls_b),
            "shared_class_equal_B_class": cls_ab == cls_b,
            "holdout_B": list(HOLDOUT_B), "evname": EVNAME, "lambda": LAM,
            "features": [list(f) for f in d8.FEATURES],
        },
        "w_audit": {
            "skeleton_w_at_A": w_skel[ref._index(TRUTH_A)],
            "skeleton_w_at_B": w_skel[ref._index(TRUTH_B)],
            "class_w_at_shared_class": wa_cls,
            "class_ledger_len": len(rec_f),
        },
        "cells": cells,
        "deltas": deltas,
        "query_logic": {
            "Q1_class_learned": wa_cls > 0,
            "Q2_class_beats_skeleton": all(
                Fraction(deltas[f"{p}|class-A-native"]) > Fraction(deltas[f"{p}|skel-A-native"])
                for p in ("PEAKED-A", "UNIFORM")),
            "Q3_class_positive": all(
                Fraction(deltas[f"{p}|class-A-native"]) > 0
                for p in ("PEAKED-A", "UNIFORM")),
        },
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "event": "REMAP_PROBE_WRITTEN", "out": args.out,
        "shared_class": list(cls_ab), "class_w": wa_cls,
        "Q1": result["query_logic"]["Q1_class_learned"],
        "Q2": result["query_logic"]["Q2_class_beats_skeleton"],
        "Q3": result["query_logic"]["Q3_class_positive"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
