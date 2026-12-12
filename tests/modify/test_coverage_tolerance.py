from __future__ import annotations

import pytest

from causal_rsi.modify import validate_tolerant as VT


@pytest.fixture(autouse=True)
def _reset_tol():
    VT.set_tolerance(0.0)
    yield
    VT.set_tolerance(0.0)


def test_default_exact():
    assert VT._covered_equal(0.1, 0.1) is True
    assert VT._covered_equal(0.1, 0.2) is False


def test_tolerance_covers_and_rejects():
    VT.set_tolerance(0.05)
    assert VT._covered_equal(0.1, 0.12) is True
    assert VT._covered_equal(0.1, 0.2) is False
    VT.set_tolerance(0.0)
    assert VT._covered_equal(0.1, 0.12) is False


def test_tolerance_not_applied_to_nonnumeric():
    VT.set_tolerance(1.0)
    assert VT._covered_equal(True, False) is False
    assert VT._covered_equal("a", "b") is False
