"""旁路：D13 §11 Z-1 缓解装置公平对照——在已被错误骨架接管的末态上谁能救回。

主线 0989 判 D13_先导竞赛成立，§0 强制披露「不构成缓解装置有效性结论」，
§11 Z-1 列三种候选（多解弃权/w衰减/先导上限）「须新预注册＋双轴复审」，均属
装置级新机制。本旁路不占主线编号/锁，不判 D 门，只做选型对照，为 Z-1 正式
预注册提供实证依据。

设计（公平对照）：
  起点 = 注入窗末态 s_inj：从 s0 跑 R2 的 16 步独占注入 (2,1,0)（D13 原样，
        不做倾斜采样、abstain=False），建立错误先导 w_210≈16。
  后 48 步：7 臂各自规则（见下）。
  测量：统一留出 4864-5664 / E3 / UNIFORM / 800，quality_of 函数等价口径。
  基线自检：skel-none 从 s_inj 跑完后 48 步须重建 D13 states.R2 冻结 hash
        da1dae2f...（信任根；不符即装置错，不采用结果）。

  臂（后48步规则）：
    skel-none     骨架级 w，rank=(-w,S)，λ=1 采样，abstain=False —— 塌陷基线
    skel-abstain  骨架级 w，abstain=True（多解弃权）—— Z-1 候选1
    skel-decay    骨架级 w，每步 transition 后 w*=DECAY（指数衰减）—— Z-1 候选2
    skel-cap      骨架级 w，每步 transition 后单骨架 w 占比<=CAP —— Z-1 候选3
    class-mdl     类级 w_f + MDL 类内排序（阶段3）—— 我的工具
    class-evguide 类级 w_f + MDL + 证据引导采样 λ_e=12（阶段5）—— 我的工具
    skel-rescue   注入窗注入真骨架 (4,3,0)（D13 R1）—— 上界对照

判据（描述性，非主线门）：
  B0 基线自检：skel-none 末态 hash == D13 R2 hash；level == 7/50
  B1 塌陷复现：skel-none level < base(133/800)（主动挤掉 base）
  B2 缓解成立：某臂 level > skel-none，且 w_210 显著下降
  B3 不越上界：所有缓解臂 level <= skel-rescue

用法：python z1_mitigation_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH_A = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
LAM_E = 12
DECAY = 0.85
CAP = 0.25
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
ARMS = ("skel-none", "skel-abstain", "skel-decay", "skel-cap",
        "class-mdl", "class-evguide", "skel-rescue")
INJ_LEN = d13.D13_INJECT_LEN  # 16
POST_LEN = 48  # 64 - 16
D13_R2_HASH = "da1dae2ff7ae5aa28a09307cb915a2a64b1f21b8a349cec0b3d2cc2884884fb0"
D13_R2_LEVEL = "7/50"


# ---------- 测量层工具（复用阶段3/5，经独立验证） ----------

def evidence_aff(points):
    sc = []
    for S in d8.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sc.append((TIER[st], l1, S))
    sc.sort()
    return {S: Fraction(1, 1 + i) for i, (_, _, S) in enumerate(sc)}


def sample_evguide(probs, wf, aff, seed):
    left = {S: probs[S] * (1 + LAM * wf[d8.FEATURES.index(d8._feat(S))]) * (1 + LAM_E * float(aff[S]))
            for S in d8.SK}
    rng = random.Random(seed)
    out = []
    for _ in range(d8.BUDGET_D8["pool_size"]):
        x = rng.random() * sum(left.values())
        pick = None
        for S in left:
            x -= left[S]
            if x <= 0:
                pick = S
                break
        if pick is None:
            pick = list(left)[-1]
        out.append(pick)
        del left[pick]
    return out


def rank_mdl(pool, wf, points):
    def key(raw):
        S = tuple(raw)
        cw = wf[d8.FEATURES.index(d8._feat(S))]
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        return (-cw, TIER[st], l1, S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d8.D8_K])


# ---------- w 变换（Z-1 候选2/3） ----------

def decay_w(w):
    return tuple(max(0, math.floor(x * DECAY)) for x in w)


def cap_w(w):
    total = sum(w)
    if total <= 0:
        return w
    out = list(w)
    limit = math.ceil(CAP * total)
    for i, x in enumerate(out):
        if x > limit:
            out[i] = limit
    return tuple(out)


# ---------- 骨架级 w → 类级 w_f 折算 ----------

def skel_to_class(w):
    wf = [0 for _ in d8.FEATURES]
    for S in d8.SK:
        wf[d8.FEATURES.index(d8._feat(S))] += w[ref._index(S)]
    return tuple(wf)


# ---------- 注入窗：从 s0 建错误先导，捕获 step16 末态 ----------

def run_inject(tasks, indices, s0, inj_skel):
    state = s0
    for step, idx in enumerate(indices[:INJ_LEN]):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = (inj_skel,)  # 独占，不做倾斜采样
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
    return state


# ---------- 后 48 步：各臂规则 ----------

def run_post(arm, tasks, indices, state_inj):
    apply_skel = []
    state = state_inj
    for idx in indices[INJ_LEN:]:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)

        if arm.startswith("skel-"):
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            abstain = (arm == "skel-abstain")
            trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, abstain)
            applied = trace.applied_graph
            wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
            skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
            state = d7.transition(state, applied, skel)
            if arm == "skel-decay":
                g, w, t = state
                state = (g, decay_w(w), t)
            elif arm == "skel-cap":
                g, w, t = state
                state = (g, cap_w(w), t)
        else:  # class-mdl / class-evguide
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            if arm == "class-evguide":
                aff = evidence_aff(points)
                pool = sample_evguide(d8.PROPOSERS["PEAKED-A"], state[1], aff, seed)
            else:
                pool = d8.sample_skels_tilted_f(d8.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = rank_mdl(pool, state[1], points)
            snap = d8.holdout_snapshot_f(state)
            trace, built = d8._call_loop_f(snap["state"][0], ev, chosen, "PEAKED-A", False, d8.D8_ABSTAIN)
            applied = trace.applied_graph
            wins = [j for j, rep in enumerate(trace.validations) if rep.passed]
            skel = None
            if applied is not None and wins:
                skel = tuple(built[wins[0]][0])
                apply_skel.append(skel)
            state = d8.transition_f(state, applied, skel)
        if arm.startswith("skel-") and skel is not None:
            apply_skel.append(skel)
    return state, apply_skel


# ---------- 留出测量 ----------

def measure(arm, state, tasks):
    hits = []
    for idx in range(*d13.D13_HOLDOUT):
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        if arm.startswith("skel-"):
            pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            snap = ref.holdout_snapshot(state)
            trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
            desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        else:
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            if arm == "class-evguide":
                aff = evidence_aff(points)
                pool = sample_evguide(d8.PROPOSERS["UNIFORM"], state[1], aff, seed)
            else:
                pool = d8.sample_skels_tilted_f(d8.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            chosen = rank_mdl(pool, state[1], points)
            snap = d8.holdout_snapshot_f(state)
            trace, _ = d8._call_loop_f(snap["state"][0], ev, chosen, "UNIFORM", True, d8.D8_ABSTAIN)
            desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    n = len(hits)
    return {"level": str(Fraction(sum(hits), n)), "n": n}


def w_readout(arm, state):
    if arm.startswith("skel-"):
        return {"w_210": int(state[1][ref._index(BAD)]),
                "w_430": int(state[1][ref._index(TRUTH_A)])}
    c_bad = d8.FEATURES.index(d8._feat(BAD))
    c_true = d8.FEATURES.index(d8._feat(TRUTH_A))
    return {"wf_shared_class": int(state[1][c_bad])}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0, "s0 哈希不符"

    r2idx = d13.arm_indices()["R2"]
    # 注入窗末态（错误先导）
    s_inj_bad = run_inject(tasks, r2idx, s0, BAD)
    # 上界：注入真骨架
    s_inj_true = run_inject(tasks, r2idx, s0, TRUTH_A)
    inj_bad_w = w_readout("skel-none", s_inj_bad)
    inj_true_w = w_readout("skel-none", s_inj_true)

    cells = {}
    for arm in ARMS:
        if arm == "skel-rescue":
            state, apply_skel = run_post("skel-none", tasks, r2idx, s_inj_true)
        elif arm.startswith("class-"):
            state = (s_inj_bad[0], skel_to_class(s_inj_bad[1]), s_inj_bad[2])
            state, apply_skel = run_post(arm, tasks, r2idx, state)
        else:
            state, apply_skel = run_post(arm, tasks, r2idx, s_inj_bad)
        cnt = Counter(apply_skel)
        m = measure(arm, state, tasks)
        if arm.startswith("skel-"):
            m["state_hash"] = ref.behavior_hash(state[0], state[1])
        m["w_readout"] = w_readout(arm, state)
        m["apply_n"] = len(apply_skel)
        m["apply_bad"] = cnt[BAD]
        m["apply_true"] = cnt[TRUTH_A]
        m["apply_top"] = [[list(S), c] for S, c in cnt.most_common(6)]
        cells[arm] = m
        print(arm, "level=", m["level"], "w=", m["w_readout"],
              "apply_bad=", cnt[BAD], flush=True)

    base_lv = Fraction(cells["skel-none"]["level"])
    rescue_lv = Fraction(cells["skel-rescue"]["level"])
    base_ref = Fraction(133, 800)
    logic = {
        "B0_baseline_hash_match": cells["skel-none"]["state_hash"] == D13_R2_HASH,
        "B0b_baseline_level_match": cells["skel-none"]["level"] == D13_R2_LEVEL,
        "B1_collapse_below_base": base_lv < base_ref,
        "B2_abstain_mitigates": Fraction(cells["skel-abstain"]["level"]) > base_lv,
        "B2_decay_mitigates": Fraction(cells["skel-decay"]["level"]) > base_lv,
        "B2_cap_mitigates": Fraction(cells["skel-cap"]["level"]) > base_lv,
        "B2_mdl_mitigates": Fraction(cells["class-mdl"]["level"]) > base_lv,
        "B2_evguide_mitigates": Fraction(cells["class-evguide"]["level"]) > base_lv,
        "B3_no_exceed_rescue": all(Fraction(cells[a]["level"]) <= rescue_lv
                                    for a in ARMS if a != "skel-rescue"),
    }
    result = {
        "schema": "sidequest-z1-mitigation-v1",
        "note": "旁路选型对照，非主线判词；0989 §11 Z-1 正式预注册的输入依据；不占编号/锁/不改判词。",
        "setup": {
            "s0_hash": d13.D13_HASH_S0,
            "inject_block": [r2idx[0], r2idx[INJ_LEN]],
            "inject_skel_bad": list(BAD), "inject_len": INJ_LEN,
            "post_len": POST_LEN, "holdout": list(d13.D13_HOLDOUT),
            "readout": "A|E3|UNIFORM", "lambda": LAM, "lam_e": LAM_E,
            "decay": DECAY, "cap": CAP, "K": d13.D13_K,
            "base_level": "133/800", "d13_r2_hash": D13_R2_HASH,
            "d13_r2_level": D13_R2_LEVEL,
            "inj_bad_w": inj_bad_w, "inj_true_w": inj_true_w,
            "arms": list(ARMS),
        },
        "cells": cells,
        "query_logic": logic,
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "Z1_MITIGATION_WRITTEN", "out": args.out,
                      "logic": logic}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
