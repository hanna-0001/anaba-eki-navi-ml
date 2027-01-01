"""一覧に加える値段のテスト（D-58）。処理は src/search.py にあり、ここは呼ぶだけ（D-24）。"""

from pathlib import Path

import numpy as np
import pytest

from src.features import load_points
from src.search import load_folds, load_stations, make_list

ROOT = Path(__file__).resolve().parent.parent


def test_d58_prices_match_score():
    """実際 ÷ 相場 が、点数から出した倍率と同じ（バーと「約◯割」が食い違わない）。"""
    stations = load_stations(ROOT / "data" / "stations.csv")
    points = load_points(ROOT / "data" / "land_price_points.csv")
    folds = load_folds(ROOT / "models" / "land_price_folds.joblib")
    table, _ = make_list("003549", 3, stations, points, folds)
    ratio = table["actual_yen"] / table["expected_yen"]
    assert ratio.tolist() == pytest.approx(np.exp(table["residual_mean"]).tolist())
