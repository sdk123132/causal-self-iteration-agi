"""D-0b：bootstrap 不确定性 + 选择性预测（risk-coverage / AURC）。"""
from __future__ import annotations

import numpy as np

from .intervention_transfer import build_intervention_data, fit_intervention, predict_do


def bootstrap_predict(x1, x2, m1, m2, y, q1, q2, *, B=12, lam=1e-6, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    preds = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        w = fit_intervention(np.asarray(x1)[idx], np.asarray(x2)[idx], np.asarray(m1)[idx], np.asarray(m2)[idx], np.asarray(y)[idx], lam=lam)
        preds.append(predict_do(w, q1, q2))
    preds = np.asarray(preds)
    return preds.mean(axis=0), preds.var(axis=0, ddof=1)


def _aurc(unc, err, coverages):
    order = np.argsort(unc)
    serr = np.asarray(err)[order]
    rc = [float(serr[: max(1, int(len(serr) * c))].mean()) for c in coverages]
    return float(np.trapezoid(rc, coverages))


def selective_metrics(unc, err, *, coverage=0.8, seed=0, random_reps=200):
    unc = np.asarray(unc, dtype=float)
    err = np.asarray(err, dtype=float)
    if unc.shape != err.shape or len(unc) == 0:
        raise ValueError("unc/err 需等长非空")
    k = int(len(unc) * coverage)
    order = np.argsort(unc)
    kept = order[:k]
    abst = order[k:]
    risk_all = float(err.mean())
    risk_kept = float(err[kept].mean())
    risk_abst = float(err[abst].mean()) if len(abst) else 0.0
    coverages = np.linspace(0.5, 1.0, 26)
    aurc = _aurc(unc, err, coverages)
    rng = np.random.default_rng(seed)
    aurc_rand = []
    for _ in range(random_reps):
        perm = rng.permutation(len(unc))
        aurc_rand.append(_aurc(np.arange(len(unc)), err[perm], coverages))
    # 置信区间：对 kept/abst 索引重采样
    diffs = []
    for _ in range(500):
        ik = rng.integers(0, len(kept), len(kept))
        ia = rng.integers(0, len(abst), len(abst))
        diffs.append(float(err[kept[ik]].mean() - err[abst[ia]].mean()))
    ci_low = float(np.percentile(diffs, 2.5))
    return {
        "risk_all": risk_all, "risk_kept": risk_kept, "risk_abstained": risk_abst,
        "ratio_kept_all": risk_kept / risk_all if risk_all > 0 else float("inf"),
        "aurc": aurc, "aurc_random": float(np.mean(aurc_rand)),
        "abst_minus_kept": risk_abst - risk_kept, "diff_kept_minus_abst_ci_low": ci_low,
        "S1": bool(risk_kept <= 0.5 * risk_all),
        "S2": bool(risk_abst > risk_kept and ci_low < 0.0),
        "S3": bool(aurc < float(np.mean(aurc_rand))),
    }


__all__ = ["bootstrap_predict", "selective_metrics"]