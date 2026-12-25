"""特徴量の計算と、学習・推論で共通の読み込み（D-03・D-42）。"""

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0

# モデルに渡す列はこの3つだけ（D-03：駅名・駅ID・座標は入れない）
FEATURE_COLUMNS = ["passengers", "dist_tokyo_km", "youto"]
# OneHot のカテゴリを固定する。src/prepare.py の YOUTO_MAP の値と同じ（テストで確かめる）
YOUTO_CATEGORIES = ("住宅系", "商業系", "工業系")
POINTS_REQUIRED_COLUMNS = ["point_id", "station_id", "price_yen_m2", *FEATURE_COLUMNS]


class DataError(ValueError):
    """入力の表がおかしいときに止まる。メッセージにファイルのパスは入れない。"""


def haversine_km(lat1, lon1, lat2, lon2):
    """2点の直線距離（大円距離、km）。引数は緯度が先、度で渡す。

    GeoJSON の座標は［経度, 緯度］の順なので、呼ぶ側で入れかえること。
    数でも numpy の配列でも動く。
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def load_points(path) -> pd.DataFrame:
    """data/land_price_points.csv を読む。station_id・point_id は文字のまま（先頭の0を残す）。"""
    points = pd.read_csv(path, dtype={"point_id": str, "station_id": str})
    missing = [c for c in POINTS_REQUIRED_COLUMNS if c not in points.columns]
    if missing:
        raise DataError(f"地点の表に必要な列がありません：{missing}")
    empty = [c for c in POINTS_REQUIRED_COLUMNS if points[c].isna().any()]
    if empty:
        raise DataError(f"地点の表の列に空欄があります：{empty}")
    for c in ("price_yen_m2", "passengers"):
        if (points[c] <= 0).any():
            raise DataError(f"{c} に0以下の値があります（対数がとれません）")
    unknown = sorted(set(points["youto"]) - set(YOUTO_CATEGORIES))
    if unknown:
        raise DataError(f"youto に知らない値があります：{unknown}")
    return points


def log_price(points: pd.DataFrame) -> np.ndarray:
    """目的変数：地価（円/m²）の対数。"""
    return np.log(points["price_yen_m2"].to_numpy(dtype=float))
