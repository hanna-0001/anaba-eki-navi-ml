"""門番のテスト（AC-11・AC-13、D-59・D-60・D-65）。正しい答えは Hana が決めた（2027-01-01）。"""

import math

import pytest

from src.gate import GateError, judge


@pytest.mark.parametrize(
    ("improve_pct", "folds_won", "ref_base", "ref_new", "expected"),
    [
        pytest.param(12, 5, 0, 0, ("合格", ""), id="A"),
        pytest.param(12, 3, 0, 1, ("不合格", "②③"), id="B"),
        pytest.param(9.96, 5, 0, 0, ("不合格", "①"), id="C"),
        pytest.param(12, 3, 0, 0, ("不合格", "②"), id="D"),
        pytest.param(12, 5, 0, 1, ("不合格", "③"), id="E"),
        pytest.param(10, 4, 2, 2, ("合格", ""), id="ちょうど線の上"),
    ],
)
def test_ac11_judge(improve_pct, folds_won, ref_base, ref_new, expected):
    assert judge(improve_pct, folds_won, ref_base, ref_new) == expected


def test_ac13_judge_stops_on_nan():
    with pytest.raises(GateError):  # りんごF
        judge(math.nan, 5, 0, 0)
