"""旁路研究独立验证：不 import cross_world_probe，直接复用主线 driver 重算关键读数。

只读取 sidequest/results/cross_world_probe_s100_run1.json 的设置，独立重算：
  - w_A 养成计数（世界A真骨架 vs 世界B真骨架）
  - 三组 w 身份在两个出题器下的池含率 / 选中率 / 命中水平
用于排除旁路驱动自身 bug 造成的假阳性。
"""
from __future__ import annotations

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

TA, TB = (4, 3, 0), (3, 2, 0)


def shift(w, a=TA, b=TB):
    o = list(w)
    c = o[ref._index(a)]
    o[ref._index(a)] = 0
    o[ref._index(b)] += c
    return tuple(o)


def hits(graph, w, tasks, indices, prop):
    out = []
    for i in indices:
        t = tasks[i]
        s = ref.task_seed(prop, t["world"], "E3", t["id"])
        ev, _ = ref.interaction_evidence(graph, t, "E3", "adaptive", s)
        pool = d7.sample_skels_tilted(d7.PROPOSERS[prop], w, s, d7.LAMBDA)
        chosen = ref.rank_candidates(pool, w, d7.D7_K)
        snap = ref.holdout_snapshot((graph, w, 0))
        tr, _ = ref._call_loop(snap["state"][0], ev, chosen, prop, True, d7.D7_ABSTAIN)
        d = tr.applied_graph if tr.applied_graph is not None else snap["state"][0]
        out.append((ref.quality_of(d, t["truths"]),
                    int(TB in [tuple(x) for x in pool]),
                    int(TB in [tuple(x) for x in chosen])))
    return out


def mean(xs):
    return Fraction(sum(xs), len(xs)) if xs else Fraction(0)


def main():
    result_path = ROOT / "sidequest" / "results" / "cross_world_probe_s100_run1.json"
    rec = json.loads(result_path.read_text(encoding="utf-8"))
    ta, tb = d7._tasks()
    s0 = (ta[d7.D7_BLOCK[0]]["wrong"], ref.empty_w(), 0)
    st, _ = d7.run_steps(ta, range(*d7.D7_BLOCK), "A", "E3", "PEAKED-A", s0, lam=d7.LAMBDA)
    g, wa = st[0], st[1]
    wl = shift(wa)
    ws = {"base": ref.empty_w(), "A-native": wa, "B-aligned": wl}
    idx = range(*d7.D7_B_HOLDOUT)

    recomputed = {}
    for p in ("PEAKED-A", "UNIFORM"):
        for name, w in ws.items():
            hs = hits(g, w, tb, idx, p)
            recomputed[f"{p}|{name}"] = {
                "level": str(mean([h[0] for h in hs])),
                "pool": str(mean([h[1] for h in hs])),
                "chosen": str(mean([h[2] for h in hs])),
            }

    mismatches = []
    for key, rv in recomputed.items():
        cv = rec["cells"][key]
        if Fraction(rv["level"]) != Fraction(cv["level"]):
            mismatches.append(f"{key}.level {rv['level']} vs {cv['level']}")
        if Fraction(rv["pool"]) != Fraction(cv["pool_has_truth"]):
            mismatches.append(f"{key}.pool {rv['pool']} vs {cv['pool_has_truth']}")
        if Fraction(rv["chosen"]) != Fraction(cv["chosen_has_truth"]):
            mismatches.append(f"{key}.chosen {rv['chosen']} vs {cv['chosen_has_truth']}")

    out = {
        "schema": "sidequest-cross-world-verify-v1",
        "note": "独立重算，不 import 旁路驱动；复用主线 driver 对象。",
        "recomputed": recomputed,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "w_audit": {
            "wa_TA": wa[ref._index(TA)], "wa_TB": wa[ref._index(TB)],
            "wl_TA": wl[ref._index(TA)], "wl_TB": wl[ref._index(TB)],
        },
    }
    p = ROOT / "sidequest" / "results" / "cross_world_probe_verify.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "VERIFY_WRITTEN", "mismatches": len(mismatches),
                      "out": str(p.relative_to(ROOT))}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
