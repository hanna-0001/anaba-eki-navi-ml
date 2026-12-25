"""モデルのテスト（AC-03・AC-08、D-03・D-05・D-14・D-43）。処理は src/ にあり、ここは呼ぶだけ（D-24）。

TODO(human)（train.fit_fold_models・search.station_residual_mean）が残っている間は、
保存したファイルや担当モデルに頼るテストは落ちたままになる（skip しない、と決めた）。
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from src.features import FEATURE_COLUMNS, YOUTO_CATEGORIES, load_points, log_price
from src.prepare import YOUTO_MAP
from src.search import load_folds, station_residual_mean
from src.train import (
    FINAL_MODEL_FILE,
    FOLDS_FILE,
    SCORES_FILE,
    build_pipeline,
    make_splits,
    make_xy,
    station_scores,
    train,
)

ROOT = Path(__file__).resolve().parent.parent
POINTS_CSV = ROOT / "data" / "land_price_points.csv"
SCORES_CSV = ROOT / "data" / SCORES_FILE
FOLDS_PATH = ROOT / "models" / FOLDS_FILE
FINAL_MODEL_PATH = ROOT / "models" / FINAL_MODEL_FILE

# 説明変数に入ってはいけない列（D-03）
FORBIDDEN = {"station_id", "point_id", "station_name", "lat", "lon", "station_dist_m"}


def _small_points() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "point_id": ["p1", "p2", "p3", "p4", "p5", "p6"],
            "station_id": ["001", "001", "002", "002", "003", "003"],
            "price_yen_m2": [500000, 520000, 300000, 310000, 800000, 790000],
            "passengers": [10000, 10000, 5000, 5000, 90000, 90000],
            "dist_tokyo_km": [10.0, 10.2, 20.0, 20.5, 3.0, 3.1],
            "youto": ["住宅系", "商業系", "住宅系", "工業系", "商業系", "住宅系"],
            "station_dist_m": [300, 400, 500, 600, 200, 100],
            "lat": [35.7] * 6,
            "lon": [139.7] * 6,
        }
    )


def _assert_no_forbidden(model) -> None:
    assert list(model.feature_names_in_) == FEATURE_COLUMNS
    names_out = set(model[:-1].get_feature_names_out())
    for name in FORBIDDEN:
        assert name not in model.feature_names_in_
        assert not any(name in out for out in names_out), (name, names_out)


def test_ac03_feature_columns():
    """AC-03：モデルの説明変数に、駅名・駅ID・座標が入っていない。"""
    X, y, _ = make_xy(_small_points())  # 地点の表には station_id・lat・lon などがある
    model = build_pipeline(1.0).fit(X, y)
    _assert_no_forbidden(model)

    # 保存した最終モデルと担当モデル5つも同じ
    _assert_no_forbidden(joblib.load(FINAL_MODEL_PATH))
    for m in load_folds(FOLDS_PATH)["models"]:
        _assert_no_forbidden(m)


def test_ac08_station_scores_match_search():
    """AC-08：保存した穴場度と、アプリと同じやり方（search.py）で出した穴場度が同じ。"""
    saved = pd.read_csv(SCORES_CSV, dtype={"station_id": str})
    points = load_points(POINTS_CSV)
    folds = load_folds(FOLDS_PATH)
    got = [station_residual_mean(sid, points, folds) for sid in saved["station_id"]]
    np.testing.assert_allclose(got, saved["residual_mean"].to_numpy(), rtol=0, atol=1e-9)

    counts = points["station_id"].value_counts()
    assert saved["n_points"].tolist() == [int(counts[sid]) for sid in saved["station_id"]]


def test_d05_station_fold_matches_splits():
    """各駅の班は1つだけで、make_splits の test_idx と一致する。地点の駅をすべて含む。"""
    points = load_points(POINTS_CSV)
    station_fold = load_folds(FOLDS_PATH)["station_fold"]
    groups = points["station_id"].to_numpy()
    assert set(station_fold) == set(groups)
    for k, (_, test_idx) in enumerate(make_splits(points)):
        assert {station_fold[g] for g in groups[test_idx]} == {k}


def test_d05_folds_match_cross_val_predict():
    """担当モデルが train_idx だけで fit されている（全データで fit していない）。"""
    points = load_points(POINTS_CSV)
    X, y, _ = make_xy(points)
    splits = make_splits(points)
    folds = load_folds(FOLDS_PATH)

    from_folds = np.full(len(points), np.nan)
    for k, (_, test_idx) in enumerate(splits):
        from_folds[test_idx] = folds["models"][k].predict(X.iloc[test_idx])
    expected = cross_val_predict(build_pipeline(folds["alpha"]), X, y, cv=splits)
    np.testing.assert_allclose(from_folds, expected, rtol=0, atol=1e-9)


def test_d43_cheaper_is_negative():
    """実際が予想より安い駅はマイナス、高い駅はプラス（穴場の向き、CLAUDE.md 15）。"""
    points = _small_points()
    y = log_price(points)
    pred = y.copy()
    pred[points["station_id"] == "001"] += 0.2  # 予想より実際が安い → 穴場
    pred[points["station_id"] == "002"] -= 0.3  # 予想より実際が高い
    scores = station_scores(points, y, pred).set_index("station_id")
    assert scores.loc["001", "residual_mean"] < 0
    assert scores.loc["002", "residual_mean"] > 0
    assert abs(scores.loc["003", "residual_mean"]) < 1e-12
    assert scores["n_points"].tolist() == [2, 2, 2]


def test_d14_train_twice_same_scores(tmp_path):
    """2回動かすと、station_scores.csv のバイト列・報告・最終モデルの予想が同じ。"""
    out = {}
    for name in ("a", "b"):
        report = train(POINTS_CSV, tmp_path / name / "models", tmp_path / name / "data")
        out[name] = (report, (tmp_path / name / "data" / SCORES_FILE).read_bytes())
    assert out["a"] == out["b"]

    X, _, _ = make_xy(load_points(POINTS_CSV))
    pa = joblib.load(tmp_path / "a" / "models" / FINAL_MODEL_FILE).predict(X)
    pb = joblib.load(tmp_path / "b" / "models" / FINAL_MODEL_FILE).predict(X)
    np.testing.assert_array_equal(pa, pb)


def test_d03_youto_categories_match_prepare():
    assert YOUTO_CATEGORIES == tuple(YOUTO_MAP.values())
