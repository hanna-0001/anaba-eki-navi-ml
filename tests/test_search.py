"""一覧のテスト（AC-01・AC-02、D-41〜D-44）。処理は src/search.py にあり、ここは呼ぶだけ（D-24）。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import load_points
from src.search import (
    SearchError,
    add_labels,
    cheapness_label,
    flow_label,
    load_folds,
    make_list,
    rank_stations,
    stations_within,
)
from src.search import load_stations as read_stations

ROOT = Path(__file__).resolve().parent.parent
KITASENJU = "003260"


def load_stations() -> pd.DataFrame:
    """駅の表を読む。駅IDは文字のまま（先頭の0を残す）。"""
    return pd.read_csv(ROOT / "data" / "stations.csv", dtype={"station_id": str})


def test_ac01_flow_label_boundaries():
    """人の流れの境目は、2万人と6万人（D-44）。"""
    assert flow_label(19999) == "少ない"
    assert flow_label(20000) == "ふつう"
    assert flow_label(59999) == "ふつう"
    assert flow_label(60000) == "多い"


def test_ac02_reference_only_when_one_point():
    """図の1段目：参考値の印は、土地が1つの駅にだけつく（D-06）。"""
    points = pd.DataFrame({"station_id": ["A", "B", "B"]})
    ranked = pd.DataFrame({"station_id": ["A", "B"], "passengers": [30000, 30000]})
    ichiran = add_labels(ranked, points)
    assert ichiran["is_reference"].tolist() == [True, False]


def test_ac01_near_has_base_and_no_far_station():
    """図の2段目：基準の駅が入り、選んだ距離より遠い駅が混ざらない（D-41・D-42）。"""
    near = stations_within(KITASENJU, 3, load_stations())
    assert KITASENJU in near["station_id"].tolist()
    assert near["km"].max() <= 3
    assert len(near) == 14


def test_ac01_cheapest_station_is_first():
    """図の3段目：1位は、範囲内で点数が一番小さい駅（D-43・D-44）。"""
    near = stations_within(KITASENJU, 3, load_stations())
    points = load_points(ROOT / "data" / "land_price_points.csv")
    folds = load_folds(ROOT / "models" / "land_price_folds.joblib")
    ranked = rank_stations(near, points, folds)
    assert ranked["residual_mean"].iloc[0] == ranked["residual_mean"].min()
    assert ranked["residual_mean"].is_monotonic_increasing
    assert ranked["rank"].tolist() == list(range(1, len(ranked) + 1))


def test_d44_flow_label_stops_on_missing():
    """人数が空欄の駅が来たら、「多い」と言わずに止まる（D-44）。"""
    # 2. 止まったかを見張る
    with pytest.raises(SearchError):
        # 1. 空欄を渡して、言葉にしてもらう
        flow_label(float("nan"))


def _list_inputs():
    stations = read_stations(ROOT / "data" / "stations.csv")
    points = load_points(ROOT / "data" / "land_price_points.csv")
    folds = load_folds(ROOT / "models" / "land_price_folds.joblib")
    return stations, points, folds


def test_ac01_kitasenju_3km():
    """北千住・3km：一覧14行、1位は北千住、順位を出せない駅0（AC-01）。"""
    stations, points, folds = _list_inputs()
    table, n_unranked = make_list(KITASENJU, 3, stations, points, folds)
    assert len(table) == 14
    assert table["station_id"].iloc[0] == KITASENJU
    assert n_unranked == 0


def test_ac01_tachikawa_3km():
    """立川・3km：一覧9行、1位は日野で相場より安くない（0以上）、順位を出せない駅2（AC-01）。"""
    stations, points, folds = _list_inputs()
    found = stations.loc[stations["display_name"] == "立川（中央線・南武線・青梅線）", "station_id"]
    assert len(found) == 1
    table, n_unranked = make_list(found.iloc[0], 3, stations, points, folds)
    assert len(table) == 9
    assert table["station_name"].iloc[0] == "日野"
    assert table["residual_mean"].iloc[0] >= 0
    assert n_unranked == 2


def test_d43_list_scores_match_saved():
    """一覧の各行の点数が、学習のときに保存した同じ駅の点数と一致する（D-43・AC-01・AC-08）。"""
    stations, points, folds = _list_inputs()
    # 1. 保存した答えを、駅IDで引ける辞書にする
    saved = pd.read_csv(ROOT / "data" / "station_scores.csv", dtype={"station_id": str})
    answer = dict(zip(saved["station_id"], saved["residual_mean"], strict=True))
    # 2. アプリと同じやり方で一覧を作る
    table, _ = make_list(KITASENJU, 10, stations, points, folds)
    assert len(table) > 100
    # 3. 1行ずつ、同じ駅の点数と比べる
    for station_id, score in zip(table["station_id"], table["residual_mean"], strict=True):
        assert score == pytest.approx(answer[station_id], abs=1e-9)

def test_d58_cheapness_label():
    """通訳さんの答えを、人が決めた正解表と比べる（AC-01・AC-02・D-58）。"""
    assert cheapness_label(np.log(0.63), False) == "相場より 約4割安い"
    assert cheapness_label(np.log(0.50), False) == "相場より 約5割安い"
    assert cheapness_label(np.log(0.97), False) == "相場とほぼ同じ"
    assert cheapness_label(np.log(1.03), False) == "相場とほぼ同じ"
    assert cheapness_label(np.log(1.50), False) == "相場より高い"
    assert cheapness_label(np.log(0.68), True) == "参考値"