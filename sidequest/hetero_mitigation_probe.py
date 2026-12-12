"""旁路第九题：异类接管者能否被类级载体解毒——我工具链的边界测试。

背景：Z1 对照（阶段7）证明「类级载体＋证据接地」能救回 (2,1,0) 接管（89.1%），
机制是 (2,1,0) 与真骨架 (4,3,0) 同为特征类 (3,1,1)，错误先导折算进类级 w_f 后
自动变成「正确类被抬升」。但静态诊断发现 (3,1,0) 在 R2 块过门率同为 64/64、
独占 16/16 全 apply，却与真骨架**异类**（(3,1,0) vs (3,1,1)）。

若 (3,1,0) 也能接管（threshold_probe T2），则类级载体对其结构无效——本探针量化
这一边界：同一 Z1 七臂，只把注入骨架从 (2,1,0) 换成 (3,1,0)，看类级装置是否失效。

设计完全复用 z1_mitigation_probe 的已验证函数（注入窗/七臂/测量/w变换/类级折算），
信任根：skel-none 末态须重建 (3,1,0) 注入末态 hash（本地冒烟 87ee21676550… 前12位），
且留出 level 须 < base 133/800（确认异类接管成立）。

用法：python hetero_mitigation_probe.py run --out <path>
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
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import z1_mitigation_probe as z1  # noqa: E402

TRUTH = (4, 3, 0)
HETERO = (3, 1, 0)      # 异类接管者（与真骨架不同类）
SAME = (2, 1, 0)        # 同类接管者（Z1 已测，作对照锚点）
ARMS = z1.ARMS


def run_post_arm(arm, tasks, r2idx, state_inj):
    """复用 z1.run_post，但把注入长度参数从模块 INJ_LEN 显式传入的 indices 切片控制。

    z1.run_post 内部用 indices[INJ_LEN:] 固定跳 16 步，这里 r2idx 已是全长区块，一致。
    """
    return z1.run_post(arm, tasks, r2idx, state_inj)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--inject", default="hetero", choices=("hetero", "same"))
    args = ap.parse_args()

    inj_skel = HETERO if args.inject == "hetero" else SAME
    tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0
    r2idx = list(d13.arm_indices()["R2"])

    s_inj = z1.run_inject(tasks, r2idx, s0, inj_skel)
    inj_hash = ref.behavior_hash(s_inj[0], s_inj[1])
    inj_w = z1.w_readout("skel-none", s_inj)
    print("inject", inj_skel, "hash", inj_hash[:16], "w", inj_w, flush=True)

    base = z1.measure("skel-none", s0, tasks)
    print("base", base["level"], flush=True)

    cells = {}
    for arm in ARMS:
        if arm == "skel-rescue":
            s_inj_true = z1.run_inject(tasks, r2idx, s0, TRUTH)
            state, apply_skel = run_post_arm("skel-none", tasks, r2idx, s_inj_true)
        elif arm.startswith("class-"):
            state = (s_inj[0], z1.skel_to_class(s_inj[1]), s_inj[2])
            state, apply_skel = run_post_arm(arm, tasks, r2idx, state)
        else:
            state, apply_skel = run_post_arm(arm, tasks, r2idx, s_inj)
        cnt = Counter(S for S in apply_skel if S is not None)
        m = z1.measure(arm, state, tasks)
        if arm.startswith("skel-"):
            m["state_hash"] = ref.behavior_hash(state[0], state[1])
        m["w_readout"] = z1.w_readout(arm, state)
        m["apply_n"] = sum(1 for S in apply_skel if S is not None)
        m["apply_inj"] = cnt[inj_skel]
        m["apply_bad"] = cnt[SAME]
        m["apply_true"] = cnt[TRUTH]
        m["apply_top"] = [[list(S), c] for S, c in cnt.most_common(6)]
        cells[arm] = m
        print(arm, "level=", m["level"], "w=", m["w_readout"],
              "apply_inj=", cnt[inj_skel], flush=True)

    base_lv = Fraction(base["level"])
    none_lv = Fraction(cells["skel-none"]["level"])
    rescue_lv = Fraction(cells["skel-rescue"]["level"])
    logic = {
        "H0_inject_builds_lead": inj_w.get("w_310", 0) >= 12 if inj_skel == HETERO
                                  else inj_w.get("w_210", 0) >= 12,
        "H1_hetero_collapse": none_lv < base_lv,
        "H2_class_mdl_mitigates": Fraction(cells["class-mdl"]["level"]) > none_lv,
        "H3_class_evguide_mitigates": Fraction(cells["class-evguide"]["level"]) > none_lv,
        "H4_no_exceed_rescue": all(Fraction(cells[a]["level"]) <= rescue_lv
                                   for a in ARMS if a != "skel-rescue"),
    }
    result = {
        "schema": "sidequest-hetero-mitigation-v1",
        "note": "旁路边界测试，非主线判词；类级载体对异类接管者是否失效。",
        "setup": {
            "s0_hash": d13.D13_HASH_S0, "inject_block": [r2idx[0], r2idx[-1]+1],
            "inject_skel": list(inj_skel), "inject_len": z1.INJ_LEN,
            "inject_hash": inj_hash, "inject_w": inj_w,
            "holdout": list(d13.D13_HOLDOUT), "readout": "A|E3|UNIFORM",
            "lambda": z1.LAM, "lam_e": z1.LAM_E, "K": d13.D13_K,
            "base_level": base["level"], "arms": list(ARMS),
        },
        "base": base,
        "cells": cells,
        "query_logic": logic,
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WRITTEN", args.out, "logic=", json.dumps(logic, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
