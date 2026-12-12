"""0679/0680 契约测试：SequentialDOptimalDesigner + ContextDesignPolicy。"""
import numpy as np
import pytest

from causal_rsi.drive.context_design_policy import (
    ContextDesignPolicy,
    SequentialDOptimalDesigner,
    _phi,
)


def test_design_shape_endpoints_monotone_deterministic():
    designer = SequentialDOptimalDesigner()
    design = designer.design()
    assert design.shape == (8,)
    assert np.isclose(design.min(), -1.0)
    assert np.isclose(design.max(), 1.0)
    assert np.all(np.diff(design) >= 0)
    assert np.all((design >= -1.0) & (design <= 1.0))
    assert np.array_equal(design, SequentialDOptimalDesigner().design())


def test_design_points_are_distinct():
    design = SequentialDOptimalDesigner().design()
    assert len(np.unique(np.round(design, 9))) == 8


def test_fit_predict_recovers_cubic():
    designer = SequentialDOptimalDesigner(lambda_=0.0)
    design = designer.design()
    beta = np.array([0.3, -1.2, 0.7, 0.5])
    y = _phi(design) @ beta
    pred = designer.fit_predict(design, y)
    truth = _phi(designer.targets) @ beta
    assert np.max(np.abs(pred - truth)) < 1e-6


def test_fit_predict_handles_observation_noise():
    rng = np.random.default_rng(0)
    designer = SequentialDOptimalDesigner()
    design = designer.design()
    beta = np.array([0.1, 0.8, -0.4, 0.2])
    y = _phi(design) @ beta + rng.normal(0.0, 1e-3, size=design.size)
    pred = designer.fit_predict(design, y)
    truth = _phi(designer.targets) @ beta
    assert np.max(np.abs(pred - truth)) < 5e-3


def test_policy_learns_threshold():
    tasks = []
    for R in (0.4, 0.6, 0.8, 1.0, 1.5, 2.0):
        if R <= 0.7:
            tasks.append({"R": R, "old": 0.6, "new": 0.4})
        else:
            tasks.append({"R": R, "old": 0.4, "new": 0.6})
    policy = ContextDesignPolicy().fit(tasks)
    assert 0.6 <= policy.r0 < 0.8
    assert policy.choose(0.5) == "new"
    assert policy.choose(1.5) == "old"


def test_policy_all_old_when_new_never_better():
    tasks = [{"R": R, "old": 0.1, "new": 0.5} for R in (0.4, 0.8, 1.2, 2.0)]
    policy = ContextDesignPolicy().fit(tasks)
    assert policy.r0 == pytest.approx(0.3)
    assert all(policy.choose(R) == "old" for R in (0.4, 0.8, 1.2, 2.0))


def test_policy_all_new_when_new_always_better():
    tasks = [{"R": R, "old": 0.5, "new": 0.1} for R in (0.4, 0.8, 1.2, 2.0)]
    policy = ContextDesignPolicy().fit(tasks)
    assert policy.r0 >= 2.0
    assert all(policy.choose(R) == "new" for R in (0.4, 0.8, 1.2, 2.0))


def test_policy_requires_fit_and_nonempty():
    with pytest.raises(RuntimeError):
        ContextDesignPolicy().choose(1.0)
    with pytest.raises(ValueError):
        ContextDesignPolicy().fit([])
