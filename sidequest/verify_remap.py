"""独立重算第二阶段（不 import remap_probe），复用 D7/D8 driver 重算类级跨世界读数。"""
import json
import sys
from fractions import Fraction
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import a_0916_d1_driver as ref  # noqa
import a_0967_d7_driver as d7  # noqa
import a_0970_d8_driver as d8  # noqa

TASKA, TASKB = d7._tasks()
IDX = range(*d7.D7_B_HOLDOUT)


def mean(h):
    return Fraction(sum(x["hit"] for x in h), len(h))


def main():
    rec = json.loads((ROOT / "sidequest" / "results" / "remap_probe_s100_run1.json").read_text(encoding="utf-8"))
    s0 = (TASKA[d7.D7_BLOCK[0]]["wrong"], ref.empty_w(), 0)
    st_s, _ = d7.run_steps(TASKA, range(*d7.D7_BLOCK), "A", "E3", "PEAKED-A", s0, lam=d7.LAMBDA)
    s0f = (TASKA[d7.D7_BLOCK[0]]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_f, _ = d8.run_steps_f(TASKA, range(*d7.D7_BLOCK), "A", "E3", "PEAKED-A", s0f, lam=d8.LAMBDA)
    cls = d8._feat((4, 3, 0))
    wf_or = list(st_f[1]); wf_or[d8.FEATURES.index(cls)] += 13
    st_or = (st_f[0], tuple(wf_or), 0)

    recomputed = {}
    for p in ("PEAKED-A", "UNIFORM"):
        for name, st, fn in [
            ("skel-base", s0, d7.measure_holdout),
            ("skel-A-native", st_s, d7.measure_holdout),
            ("class-A-native", st_f, d8.measure_holdout_f),
            ("class-oracle", st_or, d8.measure_holdout_f),
        ]:
            recomputed[f"{p}|{name}"] = str(mean(fn(st, TASKB, IDX, "E3", p, lam=d7.LAMBDA)))

    mism = []
    for k, v in recomputed.items():
        if Fraction(v) != Fraction(rec["cells"][k]["level"]):
            mism.append(f"{k}: {v} vs {rec['cells'][k]['level']}")

    out = {"schema": "sidequest-remap-verify-v1",
           "recomputed": recomputed, "mismatch_count": len(mism), "mismatches": mism}
    p = ROOT / "sidequest" / "results" / "remap_probe_verify.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "REMAP_VERIFY_WRITTEN", "mismatches": len(mism)}, sort_keys=True))


if __name__ == "__main__":
    main()
