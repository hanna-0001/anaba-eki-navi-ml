"""推論：担当モデルで駅の穴場度を出す（AC-08、D-05・D-41〜D-43）。app.py と AC-08 のテストが呼ぶ。

学習のコード（src/train.py）は import しない（D-33）。
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.features import haversine_km, log_price

FOLDS_PATH = Path("models/land_price_folds.joblib")
N_FOLDS = 5
FOLDS_KEYS = ("models", "station_fold", "alpha", "feature_columns", "sklearn_version")


class SearchError(ValueError):
    """推論で止まる条件。メッセージにファイルのパスや例外の中身は入れない（D-11）。"""


def load_folds(path=FOLDS_PATH) -> dict:
    """models/land_price_folds.joblib を読み、中身がそろっているかを確かめる。"""
    folds = joblib.load(path)
    if not isinstance(folds, dict) or any(k not in folds for k in FOLDS_KEYS):
        raise SearchError("担当モデルのファイルの中身が足りません")
    if len(folds["models"]) != N_FOLDS:
        raise SearchError(f"担当モデルが {N_FOLDS} つではありません")
    if folds["sklearn_version"] != sklearn.__version__:
        raise SearchError(
            f"担当モデルを保存したときの scikit-learn（{folds['sklearn_version']}）と、今の版（{sklearn.__version__}）が違います"
        )
    return folds


def station_residual_mean(station_id: str, points: pd.DataFrame, folds: dict) -> float:
    """その駅を見ていない担当モデルで出した穴場度（実際の対数地価 − 予想 の平均）。

    入力：
      station_id: 駅ID（文字）
      points: features.load_points で読んだ地点の表
      folds: load_folds の中身
    出力：
      float。マイナスほど穴場（CLAUDE.md 15）
    """
    rows = points[points["station_id"] == station_id]
    if rows.empty:
        raise SearchError(f"駅ID {station_id} の地点がありません")
    k = folds["station_fold"][station_id]
    model = folds["models"][k]
    X = rows[folds["feature_columns"]]
    pred = model.predict(X)
    y = log_price(rows)
    sa = y - pred
    return float(sa.mean())
def stations_within(base_id: str, max_km: float, stations: pd.DataFrame) -> pd.DataFrame:
    """基準の駅から直線 max_km 以内の駅を、距離の列 km つきで返す。基準の駅も入る（D-41・D-42）。"""
    found = stations[stations["station_id"] == base_id]
    if found.empty:
        raise SearchError("基準の駅が見つかりません")
    base = found.iloc[0]
    km = haversine_km(base["lat"], base["lon"], stations["lat"], stations["lon"])
    with_km = stations.assign(km=km)
    return with_km[with_km["km"] <= max_km]


def rank_stations(near: pd.DataFrame, points: pd.DataFrame, folds: dict) -> pd.DataFrame:
    """近い駅に点数をつけ、相場より安い順に並べて順位をつける（D-43・D-44）。"""
    # 1. 土地のデータがある駅だけ残す
    has_points = near[near["station_id"].isin(points["station_id"])]
    # 2. 点数を入れるリストを用意する
    scores = []
    # 3. 駅IDを1つずつ取り出す
    for station_id in has_points["station_id"]:
        # 4. 駅の点数を計算し、リストに追加する
        scores.append(station_residual_mean(station_id, points, folds))
    # 5. 点数を、駅の表の横につける
    scored = has_points.assign(residual_mean=scores)
    # 6. 点数の小さい順（安い順）に並べる
    ranked = scored.sort_values("residual_mean")
    # 7. 上から1、2、3と順位をつけて、外に出す
    return ranked.assign(rank=range(1, len(ranked) + 1))


def flow_label(passengers: float) -> str:
    """1日の乗降客数を、少ない・ふつう・多いの言葉にする（D-44）。"""
    # 0. 空欄なら、ここで止まる
    if pd.isna(passengers):
        raise SearchError("乗降客数が空欄の駅があります")
    # 1. 2万人より少なければ、ここで終わり
    if passengers < 20000:
        return "少ない"
    # 2. 残ったうち、6万人より少なければ、ここで終わり
    if passengers < 60000:
        return "ふつう"
    # 3. どちらでもなければ、6万人以上
    return "多い"


def add_labels(ranked: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """一覧に、人の流れの言葉と、参考値の印をつける（D-06・D-44）。"""
    # 1. 駅ごとに、土地がいくつあるか数える
    counts = points["station_id"].value_counts()
    # 2. 一覧の駅の順番どおりに、その数を引いてくる
    n_points = ranked["station_id"].map(counts)
    # 3. 人数を1つずつ flow_label に通して、言葉にする
    flow = ranked["passengers"].map(flow_label)
    # 4. 2つの列をつけて外に出す。土地が2未満なら参考値（True）
    return ranked.assign(flow=flow, is_reference=n_points < 2)


def cheapness_label(residual_mean: float, is_reference: bool) -> str:
    """点数を、カードで一番大きく出す言葉にする（D-58）。"""
    # 1. 地点が1つだけの駅は、割合を出さない
    if is_reference:
        return "参考値"
    # 2. 相場との差を「割」に直す（マイナスなら相場より高い）
    wari = (1 - np.exp(residual_mean)) * 10
    # 3. 差が0.5割より小さい
    if abs(wari) < 0.5:
        return "相場とほぼ同じ"
    # 4. 相場より高い
    if wari < 0:
        return "相場より高い"
    # 5. 相場より安い。割合は四捨五入する
    return f"相場より 約{int(wari + 0.5)}割安い"


def add_prices(table: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """一覧に、実際の値段と相場の値段（円/㎡）をつける（D-58）。"""
    # 1. 地価を対数に直す
    log_points = points.assign(log_yen=log_price(points))
    # 2. 駅ごとに、対数地価の平均を出す
    log_mean = log_points.groupby("station_id")["log_yen"].mean()
    # 3. 一覧の駅の順に並べ、円に戻す
    actual = np.exp(table["station_id"].map(log_mean))
    # 4. 実際の値段を、相場との倍率で割って、相場を求める
    expected = actual / np.exp(table["residual_mean"])
    # 5. 実際の値段と相場を、一覧の列に加える
    return table.assign(actual_yen=actual, expected_yen=expected)


def load_stations(path) -> pd.DataFrame:
    """駅の表（data/stations.csv）を読む。駅IDは文字のまま（先頭の0を残す）。"""
    return pd.read_csv(path, dtype={"station_id": str})


def make_list(base_id: str, max_km: float, stations: pd.DataFrame, points: pd.DataFrame, folds: dict):
    """一覧を作る（D-41〜D-44）。stations_within → rank_stations → add_labels の順に呼ぶ。

    出力：(一覧の表, 範囲内だが土地のデータがなく順位を出せない駅の数)
    """
    near = stations_within(base_id, max_km, stations)
    ranked = rank_stations(near, points, folds)
    table = add_prices(add_labels(ranked, points), points)
    return table, len(near) - len(ranked)