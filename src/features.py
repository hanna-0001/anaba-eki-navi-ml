"""特徴量の計算（D-42）。"""

import numpy as np

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """2点の直線距離（大円距離、km）。引数は緯度が先、度で渡す。

    GeoJSON の座標は［経度, 緯度］の順なので、呼ぶ側で入れかえること。
    数でも numpy の配列でも動く。
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
