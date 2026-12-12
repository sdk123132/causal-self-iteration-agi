"""D-0b：受限族可调用预测器与交叉验证工具（性质 2 弃权用）。"""
from __future__ import annotations

import numpy as np

FAMILIES = ("linear", "cubic", "tanh", "constant")


def fit_predictor(family, x, y, *, b_min=0.1, k_range=(1.5, 3.5)):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        raise ValueError("至少需要 2 个点")
    if family == "constant":
        c = float(np.mean(y))
        return lambda q: np.full(np.shape(q), c)
    if family == "linear":
        a = float(np.polyfit(x, y, 1)[0])
        if abs(a) < 0.5:
            a = 0.5 * (1.0 if a >= 0 else -1.0)
        c = float(np.mean(y - a * x))
        return lambda q: a * np.asarray(q) + c
    if family == "cubic":
        coef = np.polyfit(x, y, 3)
        b = float(coef[0])
        if abs(b) < b_min:
            best = None
            for sb in (b_min, -b_min):
                D = np.stack((x, np.ones_like(x)), axis=1)
                sol, *_ = np.linalg.lstsq(D, y - sb * x ** 3, rcond=None)
                a, c = float(sol[0]), float(sol[1])
                if abs(a) < 0.5:
                    a = 0.5 * (1.0 if a >= 0 else -1.0)
                    c = float(np.mean(y - sb * x ** 3 - a * x))
                pred = a * x + c + sb * x ** 3
                rss = float(np.sum((y - pred) ** 2))
                if best is None or rss < best[0]:
                    best = (rss, a, sb, c)
            _, a, sb, c = best
            return lambda q: a * np.asarray(q) + c + sb * np.asarray(q) ** 3
        a, b2, c, d = coef
        return lambda q: ((a * np.asarray(q) + b2) * np.asarray(q) + c) * np.asarray(q) + d
    if family == "tanh":
        best = None
        for k in np.linspace(k_range[0], k_range[1], 60):
            D = np.stack((np.tanh(k * x), np.ones_like(x)), axis=1)
            sol, *_ = np.linalg.lstsq(D, y, rcond=None)
            pred = D @ sol
            rss = float(np.sum((y - pred) ** 2))
            if best is None or rss < best[0]:
                best = (rss, float(sol[0]), float(k), float(sol[1]))
        _, a, k, c = best
        return lambda q: a * np.tanh(k * np.asarray(q)) + c
    raise ValueError(f"未知机制族: {family!r}")


def cv_mse(family, x, y, *, folds=5, b_min=0.1):
    idx = np.arange(len(x))
    parts = np.array_split(idx, folds)
    tot = 0.0
    cnt = 0
    for p in parts:
        tr = np.setdiff1d(idx, p)
        if len(tr) < 2 or len(p) == 0:
            continue
        pred = fit_predictor(family, np.asarray(x)[tr], np.asarray(y)[tr], b_min=b_min)
        tot += float(np.sum((np.asarray(y)[p] - pred(np.asarray(x)[p])) ** 2))
        cnt += len(p)
    return tot / max(cnt, 1)


def cv_ranking(x, y, *, folds=5, b_min=0.1, families=FAMILIES):
    cvs = {f: cv_mse(f, x, y, folds=folds, b_min=b_min) for f in families}
    order = sorted(cvs, key=cvs.get)
    gap = (cvs[order[1]] - cvs[order[0]]) / max(cvs[order[0]], 1e-12)
    return {"order": order, "cvs": cvs, "gap": float(gap)}


def certificate_stat(true_f, R, n, *, true_family, q_points=201, b_min=0.1, noise=0.02):
    q = np.linspace(-R, R, q_points)
    yt = np.asarray(true_f(q), dtype=np.float64)
    best = None
    for g in FAMILIES:
        if g == true_family:
            continue
        pred = fit_predictor(g, q, yt, b_min=b_min)(q)
        d = float(np.mean((yt - pred) ** 2)) / (2 * noise ** 2)
        if best is None or d < best:
            best = d
    return float(n * best)


__all__ = ["fit_predictor", "cv_mse", "cv_ranking", "certificate_stat", "FAMILIES"]