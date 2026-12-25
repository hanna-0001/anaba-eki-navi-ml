"""地価のモデルを学習し、担当モデル・最終モデル・駅ごとの穴場度を保存する（AC-03・AC-08、D-03・D-05・D-31・D-43）。

使い方：python -m src.train （data/land_price_points.csv → models/・data/）
station_scores.csv は、このファイルの担当モデルのループで出した予想から作る。
src/search.py の推論は使わない（AC-08 が自分同士の答え合わせにならないように）。
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import (
    FEATURE_COLUMNS,
    YOUTO_CATEGORIES,
    DataError,
    load_points,
    log_price,
)

# ---- ファイルの場所 ----
POINTS_CSV = Path("data/land_price_points.csv")
MODELS_DIR = Path("models")
DATA_DIR = Path("data")
FOLDS_FILE = "land_price_folds.joblib"
FINAL_MODEL_FILE = "land_price_model.joblib"
SCORES_FILE = "station_scores.csv"

# ---- 決めた値 ----
N_SPLITS = 5
ALPHAS = np.logspace(-3, 3, 13)
SCORES_COLUMNS = ["station_id", "residual_mean", "n_points"]


class TrainError(ValueError):
    """止まる条件。メッセージにファイルのパスは入れない。"""


def _log_passengers():
    return Pipeline(
        [
            ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )


def build_pipeline(alpha: float) -> Pipeline:
    """前処理と Ridge を1つにまとめた Pipeline（CLAUDE.md 7）。入力は FEATURE_COLUMNS の3列。"""
    pre = ColumnTransformer(
        [
            ("passengers", _log_passengers(), ["passengers"]),
            ("dist", StandardScaler(), ["dist_tokyo_km"]),
            ("youto", OneHotEncoder(categories=[list(YOUTO_CATEGORIES)]), ["youto"]),
        ]
    )
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha))])


def _single_regression() -> Pipeline:
    """比べる相手：passengers の対数だけの単回帰。"""
    pre = ColumnTransformer([("passengers", _log_passengers(), ["passengers"])])
    return Pipeline([("pre", pre), ("lr", LinearRegression())])


def make_xy(points: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """X（3列だけ）・y（対数地価）・groups（駅ID）。"""
    return points[FEATURE_COLUMNS].copy(), log_price(points), points["station_id"].to_numpy()


def make_splits(points: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold（groups＝駅ID、shuffle なし）の班分けを1回だけ作る。全部の比較で使い回す（D-31）。"""
    n_stations = points["station_id"].nunique()
    if n_stations < N_SPLITS:
        raise TrainError(f"駅の数が {N_SPLITS} より少ないので、{N_SPLITS} つの班に分けられません：{n_stations}")
    X, y, groups = make_xy(points)
    return list(GroupKFold(n_splits=N_SPLITS).split(X, y, groups=groups))


def rmse(y, pred) -> float:
    """全地点をまとめた RMSE（対数のまま）。"""
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))


def choose_alpha(X, y, splits) -> tuple[float, Pipeline, dict]:
    """全データで GridSearchCV を1回だけ動かして α を決める。refit したものが最終モデル。"""
    gs = GridSearchCV(
        build_pipeline(1.0),
        {"ridge__alpha": ALPHAS},
        cv=splits,
        scoring="neg_root_mean_squared_error",
        n_jobs=None,
    )
    gs.fit(X, y)
    best = float(gs.best_params_["ridge__alpha"])
    info = {"best_alpha": best, "alpha_at_edge": bool(best in (float(ALPHAS[0]), float(ALPHAS[-1])))}
    return best, gs.best_estimator_, info


def fit_fold_models(X, y, groups, splits, alpha):
    """GroupKFold の5つの班で担当モデルを fit する（D-05・D-43）。

    入力：
      X: DataFrame（FEATURE_COLUMNS の3列だけ）、y: ndarray（対数地価）
      groups: ndarray（station_id、文字）
      splits: make_splits の5つの (train_idx, test_idx)
      alpha: choose_alpha で決めた α
    出力：
      models: list[Pipeline]。長さ5。models[k] は splits[k] の train_idx だけで fit したもの（build_pipeline(alpha) から作る）
      station_fold: dict[str, int]。splits[k] の test_idx に入る駅ID → k
      oof_pred: ndarray。長さ＝地点数。oof_pred[test_idx] = models[k].predict(X.iloc[test_idx])
    """
    # TODO(human): GroupKFold の5つの班で fit するループ
    models = []
    station_fold = {}
    oof_pred =np.full(len(X) , np.nan)# 予測値を格納する配列を初期化
    for k, (train_idx, test_idx) in enumerate(splits):
        y_train = y[train_idx]
        X_train = X.iloc[train_idx]
        model = build_pipeline(alpha)
        model.fit(X_train, y_train)
        models.append(model)
        oof_pred[test_idx] = model.predict(X.iloc[test_idx])  # 予測値を格納
        for g in groups[test_idx]:
            station_fold[g] = k
    return models, station_fold, oof_pred

def check_fold_result(models, station_fold, oof_pred, groups, splits) -> None:
    """担当モデルのループの出力を確かめる。おかしければ止まる。"""
    if len(models) != N_SPLITS:
        raise TrainError(f"担当モデルが {N_SPLITS} つではありません：{len(models)}")
    if set(station_fold) != set(groups):
        raise TrainError("station_fold の駅が、地点の駅と一致しません")
    for k, (_, test_idx) in enumerate(splits):
        wrong = sorted({g for g in groups[test_idx] if station_fold[g] != k})
        if wrong:
            raise TrainError(f"班 {k} の駅の班の番号が splits と違います：{wrong[:10]}")
    oof_pred = np.asarray(oof_pred, dtype=float)
    if oof_pred.shape != (len(groups),) or np.isnan(oof_pred).any():
        raise TrainError("oof_pred の長さが地点数と違うか、空き（NaN）があります")


def baseline_rmse(X, y, splits) -> dict:
    """比べる相手2つの RMSE（同じ班分け・同じ式）。"""
    dummy = cross_val_predict(DummyRegressor(), X, y, cv=splits)
    single = cross_val_predict(_single_regression(), X, y, cv=splits)
    return {"dummy": rmse(y, dummy), "single": rmse(y, single)}


def station_scores(points: pd.DataFrame, y, oof_pred) -> pd.DataFrame:
    """穴場度＝実際の対数地価 − 予想 の、駅ごとの平均（CLAUDE.md 15）。マイナスほど穴場。"""
    df = pd.DataFrame({"station_id": points["station_id"].to_numpy(), "residual": np.asarray(y) - np.asarray(oof_pred)})
    g = df.groupby("station_id", sort=True)["residual"]
    out = pd.DataFrame({"residual_mean": g.mean(), "n_points": g.size().astype("int64")}).reset_index()
    return out[SCORES_COLUMNS]


def _folds_missing_youto(X, splits) -> list[int]:
    return [k for k, (train_idx, _) in enumerate(splits) if set(YOUTO_CATEGORIES) - set(X["youto"].iloc[train_idx])]


def _write_all(jobs: list[tuple[Path, callable]]) -> None:
    """全部を一時ファイルに書き終えてから、os.replace で続けて置きかえる。

    根拠：https://docs.python.org/3/library/os.html#os.replace
    限界：1ファイルずつは atomic だが、置きかえの途中で止まると古いものと新しいものが混ざる。
    """
    tmps: list[tuple[str, Path]] = []
    try:
        for final, write in jobs:
            final.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=final.parent, suffix=".tmp")
            os.close(fd)
            tmps.append((tmp, final))
            write(tmp)
        for tmp, final in tmps:
            os.replace(tmp, final)
    finally:
        for tmp, _ in tmps:
            if os.path.exists(tmp):
                os.remove(tmp)


def train(points_csv=POINTS_CSV, models_dir=MODELS_DIR, data_dir=DATA_DIR) -> dict:
    """学習して3つのファイルを書き、報告を返す。全部を計算してから書く。"""
    points = load_points(points_csv)
    X, y, groups = make_xy(points)
    splits = make_splits(points)

    alpha, final_model, alpha_info = choose_alpha(X, y, splits)
    models, station_fold, oof_pred = fit_fold_models(X, y, groups, splits, alpha)
    check_fold_result(models, station_fold, oof_pred, groups, splits)
    scores = station_scores(points, y, oof_pred)

    rmses = {**baseline_rmse(X, y, splits), "ridge": rmse(y, oof_pred)}
    folds_bundle = {
        "models": list(models),
        "station_fold": {str(k): int(v) for k, v in sorted(station_fold.items())},
        "alpha": alpha,
        "feature_columns": list(FEATURE_COLUMNS),
        "sklearn_version": sklearn.__version__,
    }

    models_dir, data_dir = Path(models_dir), Path(data_dir)
    _write_all(
        [
            (models_dir / FOLDS_FILE, lambda p: joblib.dump(folds_bundle, p)),
            (models_dir / FINAL_MODEL_FILE, lambda p: joblib.dump(final_model, p)),
            (data_dir / SCORES_FILE, lambda p: scores.to_csv(p, index=False, lineterminator="\n", encoding="utf-8")),
        ]
    )

    counts = points["station_id"].value_counts()
    return {
        "n_points": len(points),
        "n_stations": int(points["station_id"].nunique()),
        "n_stations_lt3": int((counts < 3).sum()),
        "fold_n_points": [len(t) for _, t in splits],
        "fold_n_stations": [len(set(groups[t])) for _, t in splits],
        **alpha_info,
        "rmse": rmses,
        "ridge_worse_than_single": bool(rmses["ridge"] >= rmses["single"]),
        "folds_missing_youto": _folds_missing_youto(X, splits),
    }


def main() -> int:
    try:
        report = train()
    except (DataError, TrainError) as e:
        print(f"止まりました：{e}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
