"""M5-78 契约：分段阈值族自选查询点的装置可失败性（docs/0158 §3、§5、§6）。

先红后绿：本文件先于驱动落盘，驱动不存在时全部失败；驱动正确后转绿。
只断言装置性质与冻结分布，不预设闭环判别方向。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DRIVER = ROOT / "logs" / "automation" / "m78_seg_query.py"

# docs/0158 §4 冻结分布（全枚举，R=2/R=3）
FROZEN_DIST = {
    2: {0: 16, 2: 112, 4: 25},
    3: {0: 24, 2: 252, 4: 49},
}


def _driver():
    if not DRIVER.exists():
        pytest.fail(f"驱动不存在（实现前红）：{DRIVER}")
    spec = importlib.util.spec_from_file_location("m78_driver", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_f2_distribution_matches_frozen_r2():
    """F2′：R=2 全枚举 argmax 分布须与预注册冻结值逐项相等。"""
    d = _driver()
    dist = d.argmax_distribution(R=2)
    assert dist == FROZEN_DIST[2], f"R=2 分布 {dist} != 冻结 {FROZEN_DIST[2]}"


def test_f2_distribution_matches_frozen_r3():
    d = _driver()
    dist = d.argmax_distribution(R=3)
    assert dist == FROZEN_DIST[3], f"R=3 分布 {dist} != 冻结 {FROZEN_DIST[3]}"


def test_f2_value_count_at_least_three():
    """F2′ 条件 1：两种盒宽下取值数均 >= 3。"""
    d = _driver()
    for R in (2, 3):
        dist = d.argmax_distribution(R=R)
        assert len(dist) >= 3, f"R={R} 仅 {len(dist)} 种取值"


def test_f2_each_value_at_least_five():
    """F2′ 条件 2：每个取值至少 5 个证据对。"""
    d = _driver()
    for R in (2, 3):
        dist = d.argmax_distribution(R=R)
        assert min(dist.values()) >= 5, f"R={R} 最小计数 {min(dist.values())} < 5"


def test_f2_non_monotone_witness():
    """F2′ 条件 3：按 |y| 排序后 argmax 序列变化次数 >= 3。"""
    d = _driver()
    assert d.argmax_transitions(R=2) >= 3


def test_no_informative_point_returns_none():
    """无可判别点必须返回 None，不得任选。"""
    d = _driver()
    # 同一假说世界：所有假说等价 => div 恒 0
    hyps = d.hypotheses_of(ev_x=(1, 3), ev_y=(2, 4), R=2)
    assert hyps, "R=2 下 (1,2)/(3,4) 应有解"
    assert d.select_point(hyps[:1], query=(0, 2, 4)) is None


def test_selector_signature_has_no_answer_face():
    """F6：选择器签名不得接收 a,b,c,d,tau 或 world。"""
    d = _driver()
    import inspect
    params = set(inspect.signature(d.select_point).parameters)
    forbidden = {"a", "b", "c", "d", "tau", "world", "params", "answer"}
    assert not (params & forbidden), f"签名含答案面: {params & forbidden}"


def test_world_query_changes_with_x():
    """F6：环境作答必须随 x 变化（防环境造假）。"""
    d = _driver()
    w = d.BlackBoxWorld((2, 1, 3, 0), tau=3)
    vals = {w.query(x) for x in (0, 1, 2, 3, 4)}
    assert len(vals) > 1, "环境返回常数"


def test_world_hides_parameters():
    """F6：世界对象不得通过公开属性暴露参数。"""
    d = _driver()
    w = d.BlackBoxWorld((2, 1, 3, 0), tau=3)
    public = [n for n in dir(w) if not n.startswith("_")]
    for bad in ("a", "b", "c", "d", "tau", "params"):
        assert bad not in public, f"世界公开暴露了 {bad}"


def test_consistent_set_exact():
    """一致集必须精确过证据点。"""
    d = _driver()
    cs = d.consistent_set(ev_x=(1, 3), ev_y=(2, 4), R=2)
    assert cs, "R=2 下 (1,2)/(3,4) 应有解"
    for (a, b, c, dd), tau in cs:
        f = lambda x, a=a, b=b, c=c, dd=dd, tau=tau: a * x + b if x < tau else c * x + dd
        assert f(1) == 2 and f(3) == 4


def test_mutation_argmin_red():
    """M-ARGMAX：argmin 版本必须使分布断言判红。"""
    d = _driver()
    dist = d.argmax_distribution(R=2, mutate="M-ARGMAX")
    assert dist != FROZEN_DIST[2]


def test_mutation_flat_red():
    """M-FLAT：div 恒 0 必须使取值数塌为 1。"""
    d = _driver()
    dist = d.argmax_distribution(R=2, mutate="M-FLAT")
    assert len(dist) == 1


def test_mutation_claim_red():
    """M-CLAIM：无可判别点时任选必须被判红。"""
    d = _driver()
    with pytest.raises(AssertionError):
        d.assert_no_informative_ok(select_fallback=True)


def test_mutation_env_red():
    """M-ENV：常数环境必须被环境真实性断言判红。"""
    d = _driver()
    with pytest.raises(AssertionError):
        d.assert_world_live(constant=True)


@pytest.mark.parametrize("seed", [211, 223])
def test_heldout_artifact_if_present(seed):
    p1 = ROOT / "results" / f"0158_seg_query_{seed}_run1.json"
    p2 = ROOT / "results" / f"0158_seg_query_{seed}_run2.json"
    if not (p1.exists() and p2.exists()):
        pytest.skip(f"正式相产物尚未生成：seed {seed}")
    assert p1.read_bytes() == p2.read_bytes(), "双跑必须逐字节一致"
    d = json.loads(p1.read_text(encoding="utf-8"))
    assert d["seed"] == seed
    assert d["verdict"]