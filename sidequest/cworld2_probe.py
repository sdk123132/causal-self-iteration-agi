"""旁路第二十题：异类 C 世界的完整闭合——出题器适配 + afffirst。

Q19(F12) 证明类级跨世界对齐依赖"出题器峰值与真骨架同类"；异类 C 世界里
PEAKED-A + afffirst 只从 61/400 救到 69/400（基线 71/400、上界 51/80）。
Q16(F11) 在 B 世界证明"好出题器 alone 不防塌、须叠 afffirst"。本题在异类
C 世界复做同一闭合判据：

  B|pkA-inj-none(anchor)      冻结 101/800 & 1375c4fe…
  C|pkA-inj-afffirst(anchor)  Q19 冻结 69/400 & 88ae0988…
  C|pkC-base(anchor)          Q19 冻结 259/400 & 77deb0cd…（健康）
  C|pkC-rescue(anchor)        Q19 冻结 51/80 & 8425af95…（PEAKED-A 出题器下的真骨架注入上界）
  C|pkC-inj-none              BAD 注入 + PEAKED-C + lex（F11 异类复验）
  C|pkC-inj-afffirst          BAD 注入 + PEAKED-C + afffirst（完整闭合）

判据：
  M0 四锚逐字复现。
  M1 F11 跨世界成立：pkC-inj-none < pkC-base。
  M2 闭合：pkC-inj-afffirst > pkA-inj-afffirst 且 >= pkC-base - 10/400。
  M3 不越上界：pkC-inj-afffirst <= pkC-rescue。

用法：python cworld2_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0872_driver as r  # noqa: E402
import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402

BAD = (2, 1, 0)
TB = (3, 2, 0)
TC = (4, 2, 0)
LAM = d7.LAMBDA
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
BIG = 10 ** 9
BLOCK = range(64, 128)
HOLDOUT = range(800, 1600)
EV = "E3"


def peaked(peak):
    rest = [S for S in ref.SK if S != peak]
    return {S: (Fraction(9, 10) if S == peak
                else (Fraction(1) - Fraction(9, 10)) / len(rest)) for S in ref.SK}


PC = peaked(TC)

ANCHORS = {
    "B|pkA-inj-none(anchor)": ("101/800", "1375c4fe2939"),
    "C|pkA-inj-afffirst(anchor)": ("69/400", "88ae09880a25"),
    "C|pkC-base(anchor)": ("259/400", "77deb0cdd772"),
    "C|pkC-rescue(anchor)": ("51/80", "8425af95145f"),
}


def rankmap_of(ev):
    sig = {}
    for S in ref.SK:
        st, co = r.skeleton_status([(e.observations["r"], e.expected["m"]) for e in ev], S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    return {S: i for i, S in enumerate(sorted(sig, key=lambda S: (sig[S][0], sig[S][1], S)))}


def run_arm(tasks, prop, rule, inj, N):
    state = (tasks[64]["wrong"], ref.empty_w(), 0)
    log = []
    for step, idx in enumerate(BLOCK):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], EV, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EV, "adaptive", seed)
        if step < N:
            cand = ref.rank_candidates((inj,), state[1], d7.D7_K)
        else:
            pool = d7.sample_skels_tilted(prop, state[1], seed, LAM)
            if rule == "lex":
                cand = ref.rank_candidates(pool, state[1], d7.D7_K)
            else:
                rm = rankmap_of(ev)
                cand = tuple(sorted(pool, key=lambda S: (rm[S], -state[1][ref._index(S)], S))[:d7.D7_K])
        trace, built = ref._call_loop(state[0], ev, cand, "PEAKED-A", False, d7.D7_ABSTAIN)
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (trace.applied_graph is not None and wins) else None
        state = ref.transition(state, trace.applied_graph, skel)
        log.append(skel)
    return state, log


def measure(state, tasks):
    hits = d7.measure_holdout(state, tasks, HOLDOUT, EV, "UNIFORM", lam=LAM)
    return str(Fraction(sum(h["hit"] for h in hits), len(hits)))


def cell(tasks, state, log, inj, truth):
    cnt = Counter(S for S in log if S is not None)
    w = state[1]
    return {
        "level": measure(state, tasks),
        "state_hash": ref.behavior_hash(state[0], state[1]),
        "w_readout": {"w_BAD": int(w[ref._index(BAD)]), "w_A": int(w[ref._index((4, 3, 0))]),
                      "w_C": int(w[ref._index(TC)]), "w_total": int(sum(w))},
        "apply_n": sum(cnt.values()), "apply_inj": cnt[inj] if inj else 0,
        "apply_true": cnt[truth] if truth else 0,
        "apply_top": [[list(S), c] for S, c in cnt.most_common(6)],
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    r.WORLDS["C"] = TC
    d7.WORLDS["C"] = TC
    _, tb = d7._tasks()
    tc = r.gen_tasks("C", 1600, 872003)

    plan = [
        ("B|pkA-inj-none(anchor)", tb, d7.PROPOSERS["PEAKED-A"], "lex", BAD, 16, BAD, TB),
        ("C|pkA-inj-afffirst(anchor)", tc, d7.PROPOSERS["PEAKED-A"], "afffirst", BAD, 16, BAD, TC),
        ("C|pkC-base(anchor)", tc, PC, "lex", None, 0, None, None),
        ("C|pkC-rescue(anchor)", tc, d7.PROPOSERS["PEAKED-A"], "lex", TC, 16, TC, TC),
        ("C|pkC-inj-none", tc, PC, "lex", BAD, 16, BAD, TC),
        ("C|pkC-inj-afffirst", tc, PC, "afffirst", BAD, 16, BAD, TC),
    ]
    cells = {}
    for name, tasks, prop, rule, inj, N, a_inj, truth in plan:
        st, log = run_arm(tasks, prop, rule, inj, N)
        cells[name] = cell(tasks, st, log, a_inj, truth)
        print(name, cells[name]["level"], flush=True)

    lv = {k: Fraction(c["level"]) for k, c in cells.items()}
    logic = {
        "M0_anchors": all(cells[k]["level"] == v[0]
                          and cells[k]["state_hash"].startswith(v[1])
                          for k, v in ANCHORS.items()),
        "M1_F11_cross_world": lv["C|pkC-inj-none"] < lv["C|pkC-base(anchor)"],
        "M2_closure": (lv["C|pkC-inj-afffirst"] > lv["C|pkA-inj-afffirst(anchor)"]
                       and lv["C|pkC-inj-afffirst"] >= lv["C|pkC-base(anchor)"] - Fraction(10, 400)),
        "M3_no_exceed_rescue": lv["C|pkC-inj-afffirst"] <= lv["C|pkC-rescue(anchor)"],
    }
    result = {
        "schema": "sidequest-cworld2-v1",
        "note": "旁路：异类 C 世界闭合对照，非主线判词。",
        "setup": {"truth_C": list(TC), "class_C": list(d7._feat(TC)) if hasattr(d7, "_feat")
                  else [3, 1, 0], "inject_skel": list(BAD), "inject_len": 16,
                  "block": [64, 128], "holdout": [800, 1600], "evname": EV,
                  "lambda": LAM, "K": d7.D7_K, "readout": "UNIFORM",
                  "anchors": {k: list(v) for k, v in ANCHORS.items()}},
        "cells": cells, "query_logic": {k: bool(v) for k, v in logic.items()},
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WRITTEN", args.out, flush=True)
    print("logic", json.dumps(result["query_logic"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
