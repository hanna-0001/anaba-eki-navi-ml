"""元データ（data/raw/）から学習用の2つの表を作る（AC-07、D-18〜D-22・D-24・D-42・D-45・D-47・D-48）。

使い方：python -m src.prepare （data/raw → data）
ノートブックからは、下の関数を1つずつ呼べる（D-24）。
"""

import json
import os
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import haversine_km

# ---- ファイルの場所（raw_dir からの場所） ----
L01_PATH = Path("L01-26_13/L01-26_13.geojson")
S12_PATH = Path("S12-25/UTF-8/S12-25_NumberOfPassengers.geojson")
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data")
POINTS_CSV = "land_price_points.csv"
STATIONS_CSV = "stations.csv"

# ---- 決めた値 ----
MAX_STATION_DIST_M = 800  # 最寄り駅までの道路距離がこれを超える地点は外す（D-21）
MAX_EXTRA_STRAIGHT_M = 500  # 直線距離が道路距離よりこれ以上長ければ結びつけない
YOUTO_MAP = {"000": "住宅系", "005": "商業系", "009": "工業系"}
YOUTO_DROP = {"013"}  # 林地
TOKYO_NAME = "東京"
SHINJUKU_NAME = "新宿"
TOKYO_SHINJUKU_KM = (5.0, 7.0)
# L01_048 の表記を S12 にそろえる対応表（D-21）。名前を比べるときだけ使う
STATION_NAME_ALIAS = {
    "小田急町田": "町田",
    "つくばエクスプレス浅草": "浅草",
    "都営市ヶ谷": "市ケ谷",
    "都営水道橋": "水道橋",
    "都営豊島園": "豊島園",
}

# ---- S12 の列（2024年度） ----
S12_ID = "S12_001g"
S12_NAME = "S12_001"
S12_LINE = "S12_003"
S12_DUP = "S12_058"  # 重複コード
S12_HAS_DATA = "S12_059"  # データ有無コード
S12_NOTE = "S12_060"  # 備考
S12_PASSENGERS = "S12_061"
S12_YEAR_COLS = (S12_DUP, S12_HAS_DATA, S12_NOTE, S12_PASSENGERS)

# ---- L01 の列 ----
L01_ID_PARTS = ("L01_001", "L01_002", "L01_003")
L01_YOUTO = "L01_002"
L01_PRICE = "L01_008"
L01_STATION_NAME = "L01_048"
L01_STATION_DIST = "L01_050"

# ---- 出力の列（D-47。変えない） ----
POINTS_COLUMNS = ["point_id", "station_id", "price_yen_m2", "passengers", "dist_tokyo_km", "youto", "station_dist_m"]
STATIONS_COLUMNS = ["station_id", "station_name", "display_name", "lat", "lon", "n_lines", "passengers"]


class PrepareError(ValueError):
    """止まる条件（D-48）。メッセージにファイルのパスは入れない。"""


def load_geojson(path) -> list[dict]:
    """GeoJSON の features を返す。読むだけ（D-18）。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["features"]


def s12_rows(features: list[dict]) -> pd.DataFrame:
    """S12 の1行＝1つの線。線の点の平均の緯度経度をつける（D-19）。"""
    records = []
    for i, feat in enumerate(features):
        props = feat["properties"]
        missing = [c for c in S12_YEAR_COLS if c not in props]
        if missing:
            raise PrepareError(f"S12 に2024年度の列がありません：{missing}")
        geom = feat["geometry"]
        if geom["type"] != "LineString":
            raise PrepareError(f"S12 の {i} 行目の形が LineString ではありません：{geom['type']}")
        coords = np.asarray(geom["coordinates"], dtype=float)  # ［経度, 緯度］
        records.append(
            {
                "station_id": props[S12_ID],
                "station_name": props[S12_NAME],
                "line_name": props[S12_LINE],
                "dup": props[S12_DUP],
                "has_data": props[S12_HAS_DATA],
                "passengers": props[S12_PASSENGERS],
                "lat": coords[:, 1].mean(),
                "lon": coords[:, 0].mean(),
            }
        )
    return pd.DataFrame.from_records(records)


def _display_name(name: str, lines: list[str]) -> str:
    lines = sorted(set(lines))
    if not lines:
        return name
    if len(lines) >= 4:
        return f"{name}（{'・'.join(lines[:3])}ほか）"
    return f"{name}（{'・'.join(lines)}）"


def build_stations(rows: pd.DataFrame) -> pd.DataFrame:
    """駅IDごとの表（D-19・D-20・D-45）。駅IDのない行は使わない。

    乗降客数＝重複コード1の行の合計。重複コード1の行のどれかがデータなしなら NaN（埋めない）。
    重複コード1の行が1つもない駅は has_dup1=False（名前の照合に使わない）。
    """
    records = []
    for sid, g in rows[rows["station_id"].notna()].groupby("station_id", sort=True):
        dup1 = g[g["dup"] == 1]
        has_dup1 = len(dup1) > 0
        if has_dup1 and (dup1["has_data"] == 1).all():
            passengers = int(dup1["passengers"].astype(int).sum())
        else:
            passengers = pd.NA
        not3 = g[g["dup"] != 3]
        name = g["station_name"].iloc[0]
        records.append(
            {
                "station_id": sid,
                "station_name": name,
                "display_name": _display_name(name, not3["line_name"].tolist()),
                "lat": g["lat"].mean(),
                "lon": g["lon"].mean(),
                "n_lines": len(not3),
                "passengers": passengers,
                "has_dup1": has_dup1,
            }
        )
    st = pd.DataFrame.from_records(records)
    st["passengers"] = st["passengers"].astype("Int64")
    return st


def pick_station_id(stations: pd.DataFrame, name: str) -> str:
    """名前の駅IDのうち、重複コード1の行がある駅IDが1つだけならそれを返す。ほかは止まる。"""
    ids = stations.loc[(stations["station_name"] == name) & stations["has_dup1"], "station_id"].tolist()
    if len(ids) != 1:
        raise PrepareError(f"駅名「{name}」の駅IDが1つに決まりません：{ids}")
    return ids[0]


def _latlon(stations: pd.DataFrame, sid: str) -> tuple[float, float]:
    row = stations.loc[stations["station_id"] == sid].iloc[0]
    return float(row["lat"]), float(row["lon"])


def check_tokyo_shinjuku(stations: pd.DataFrame, tokyo_id: str, shinjuku_id: str) -> float:
    """東京駅〜新宿駅の直線距離が 5〜7km に入らなければ止まる（緯度と経度の取り違えのしるし）。"""
    km = float(haversine_km(*_latlon(stations, tokyo_id), *_latlon(stations, shinjuku_id)))
    lo, hi = TOKYO_SHINJUKU_KM
    if not lo <= km <= hi:
        raise PrepareError(f"東京駅〜新宿駅の直線距離が {lo}〜{hi}km に入りません：{km:.3f}km（緯度と経度の取り違え？）")
    return km


def l01_points(features: list[dict]) -> pd.DataFrame:
    """L01 の1行＝1地点（D-21）。point_id の重複、知らない用途の値で止まる。"""
    records = []
    for feat in features:
        p = feat["properties"]
        lon, lat = feat["geometry"]["coordinates"]  # ［経度, 緯度］
        records.append(
            {
                "point_id": "-".join(str(p[c]) for c in L01_ID_PARTS),
                "youto_code": p[L01_YOUTO],
                "price_yen_m2": int(p[L01_PRICE]),
                "station_name": p[L01_STATION_NAME],
                "station_dist_m": int(p[L01_STATION_DIST]),
                "lat": float(lat),
                "lon": float(lon),
            }
        )
    pts = pd.DataFrame.from_records(records)
    dups = sorted(pts.loc[pts["point_id"].duplicated(keep=False), "point_id"].unique())
    if dups:
        raise PrepareError(f"point_id が重複しています：{dups}")
    unknown = sorted(set(pts["youto_code"]) - YOUTO_MAP.keys() - YOUTO_DROP)
    if unknown:
        raise PrepareError(f"L01_002 に知らない値があります：{unknown}")
    return pts.sort_values("point_id", kind="stable").reset_index(drop=True)


def match_key(name: str, alias: bool = False) -> str:
    """名前を比べるときだけ使うキー（D-21）。順番：対応表（alias=True のとき）→ NFKC →「ヶ」を「ケ」。

    NFKC は、S12 の「笹塚」の U+FA10（互換漢字）を U+585A にそろえるため。
    """
    if alias:
        name = STATION_NAME_ALIAS.get(name, name)
    return unicodedata.normalize("NFKC", name).replace("ヶ", "ケ")


def link_points(points: pd.DataFrame, stations: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """地点を駅IDに結びつける（D-21・D-22）。

    名前は match_key で比べる（L01 側だけ対応表も当てる）。出力の名前は元の文字のまま。
    最寄り駅名と同じ名前で、重複コード1の行がある駅IDの中から、いちばん近いもの（同じ距離なら駅IDの小さい方）を選ぶ。
    直線距離が道路距離より MAX_EXTRA_STRAIGHT_M 以上長ければ結びつけない。
    結びつかなかった地点は station_id が NA になる。
    """
    usable = stations[stations["has_dup1"]].sort_values("station_id")
    by_key = {
        key: g.sort_values("station_id")
        for key, g in usable.assign(key=usable["station_name"].map(match_key)).groupby("key", sort=True)
    }
    exact_names = set(usable["station_name"])

    station_ids, straight_m, reason = [], [], []
    for row in points.itertuples(index=False):
        cand = by_key.get(match_key(row.station_name, alias=True))
        if cand is None:
            station_ids.append(pd.NA)
            straight_m.append(np.nan)
            reason.append("no_name")
            continue
        km = haversine_km(row.lat, row.lon, cand["lat"].to_numpy(), cand["lon"].to_numpy())
        k = int(np.argmin(km))  # 同じ距離なら先（駅IDの小さい方）
        m = float(km[k]) * 1000
        if m - row.station_dist_m >= MAX_EXTRA_STRAIGHT_M:
            station_ids.append(pd.NA)
            straight_m.append(m)
            reason.append("straight_over_road")
        else:
            station_ids.append(cand["station_id"].iloc[k])
            straight_m.append(m)
            reason.append("")

    linked = points.copy()
    linked["station_id"] = pd.array(station_ids, dtype="str")
    linked["straight_m"] = straight_m
    linked["unlink_reason"] = reason

    # 重複コード1の行がないので候補から外した駅ID（地点の駅名に出てくるものだけ）と、代わりに選ばれた駅ID
    l01_keys = linked["station_name"].map(lambda n: match_key(n, alias=True))
    excluded = stations[~stations["has_dup1"] & stations["station_name"].map(match_key).isin(set(l01_keys))]
    excluded = excluded.sort_values("station_id")
    replacements = []
    for ex in excluded.itertuples(index=False):
        same = linked[l01_keys == match_key(ex.station_name)]
        replacements.append(
            {
                "excluded_station_id": ex.station_id,
                "station_name": ex.station_name,
                "replaced_by": sorted(same["station_id"].dropna().unique().tolist()),
                "n_points": len(same),
                "n_unlinked": int(same["station_id"].isna().sum()),
            }
        )

    unlinked = linked[linked["station_id"].isna()]
    counts = Counter(unlinked["station_name"])
    by_fix = linked["station_id"].notna() & ~linked["station_name"].isin(exact_names)
    info = {
        "n_linked_by_name_fix": int(by_fix.sum()),
        "n_unlinked": len(unlinked),
        "unlinked_names": [[n, c] for n, c in sorted(counts.items(), key=lambda t: (-t[1], t[0]))],
        "n_straight_over_road_500m": int((linked["unlink_reason"] == "straight_over_road").sum()),
        "n_excluded_station_ids": len(excluded),
        "excluded_station_replacements": replacements,
    }
    return linked, info


def check_zero_passengers(rows: pd.DataFrame, linked_ids) -> int:
    """結びついた駅IDに「重複コード1・データあり・0人」の行があれば止まる。全国の件数を返す。"""
    zero = rows[(rows["dup"] == 1) & (rows["has_data"] == 1) & (rows["passengers"] == 0)]
    hit = zero[zero["station_id"].isin(set(linked_ids))].sort_values(["station_id", "line_name"])
    if len(hit):
        listing = hit[["station_id", "station_name", "line_name"]].values.tolist()
        raise PrepareError(f"乗降客数が0の行（重複コード1・データあり）があります：{listing}")
    return len(zero)


def build_tables(raw_dir) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """2つの表と報告を作る。ファイルは書かない（D-48）。"""
    raw_dir = Path(raw_dir)
    rows = s12_rows(load_geojson(raw_dir / S12_PATH))
    stations_all = build_stations(rows)

    tokyo_id = pick_station_id(stations_all, TOKYO_NAME)
    shinjuku_id = pick_station_id(stations_all, SHINJUKU_NAME)
    tokyo_shinjuku_km = check_tokyo_shinjuku(stations_all, tokyo_id, shinjuku_id)

    points = l01_points(load_geojson(raw_dir / L01_PATH))
    linked, link_info = link_points(points, stations_all)
    pts = linked[linked["station_id"].notna()]

    # stations.csv の駅＝結びついた駅ID（用途・800m で絞る前）
    linked_ids = set(pts["station_id"])
    n_zero_nationwide = check_zero_passengers(rows, linked_ids)
    stations = stations_all[stations_all["station_id"].isin(linked_ids)].sort_values("station_id")

    n_before = len(pts)
    pts = pts[~pts["youto_code"].isin(YOUTO_DROP)]
    n_drop_youto = n_before - len(pts)

    n_before = len(pts)
    pts = pts[pts["station_dist_m"] <= MAX_STATION_DIST_M]
    n_drop_800 = n_before - len(pts)

    pts = pts.merge(stations[["station_id", "passengers"]], on="station_id", how="left")
    n_before = len(pts)
    pts = pts[pts["passengers"].notna()]
    n_drop_nan = n_before - len(pts)

    t_lat, t_lon = _latlon(stations_all, tokyo_id)
    dist_tokyo = haversine_km(pts["lat"].to_numpy(), pts["lon"].to_numpy(), t_lat, t_lon)

    points_df = pd.DataFrame(
        {
            "point_id": pts["point_id"].to_numpy(),
            "station_id": pts["station_id"].to_numpy(),
            "price_yen_m2": pts["price_yen_m2"].astype("int64").to_numpy(),
            "passengers": pts["passengers"].astype("int64").to_numpy(),
            "dist_tokyo_km": [f"{x:.3f}" for x in dist_tokyo],
            "youto": pts["youto_code"].map(YOUTO_MAP).to_numpy(),
            "station_dist_m": pts["station_dist_m"].astype("int64").to_numpy(),
        }
    ).sort_values("point_id", kind="stable")[POINTS_COLUMNS].reset_index(drop=True)

    stations_df = pd.DataFrame(
        {
            "station_id": stations["station_id"].to_numpy(),
            "station_name": stations["station_name"].to_numpy(),
            "display_name": stations["display_name"].to_numpy(),
            "lat": [f"{x:.6f}" for x in stations["lat"]],
            "lon": [f"{x:.6f}" for x in stations["lon"]],
            "n_lines": stations["n_lines"].astype("int64").to_numpy(),
            "passengers": stations["passengers"].astype("Int64").array,
        }
    )[STATIONS_COLUMNS].reset_index(drop=True)

    report = {
        "n_l01_points": len(points),
        "n_s12_rows": len(rows),
        "n_s12_rows_no_station_id": int(rows["station_id"].isna().sum()),
        "tokyo_station_id": tokyo_id,
        "shinjuku_station_id": shinjuku_id,
        "tokyo_shinjuku_km": round(tokyo_shinjuku_km, 3),
        **link_info,
        "n_zero_rows_nationwide": n_zero_nationwide,
        "n_drop_youto": int(n_drop_youto),
        "n_drop_over_800m": int(n_drop_800),
        "n_drop_nan_passengers": int(n_drop_nan),
        "n_stations": len(stations_df),
        "n_stations_nan": int(stations_df["passengers"].isna().sum()),
        "n_stations_multi_line": int((stations_df["n_lines"] >= 2).sum()),
        "n_points_final": len(points_df),
    }
    return points_df, stations_df, report


def write_csv_atomic(tables: dict[str, pd.DataFrame], out_dir) -> None:
    """表をすべて一時ファイルに書き終えてから、os.replace で続けて置きかえる（D-48）。

    根拠：https://docs.python.org/3/library/os.html#os.replace
          https://docs.python.org/3/library/tempfile.html#tempfile.mkstemp
    限界：1ファイルずつは atomic だが、置きかえの間に止まると片方だけ新しくなる。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmps: dict[str, str] = {}
    try:
        for name, df in tables.items():
            fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".tmp")
            os.close(fd)
            tmps[name] = tmp
            df.to_csv(tmp, index=False, lineterminator="\n", encoding="utf-8")
        for name, tmp in tmps.items():
            os.replace(tmp, out_dir / name)
    finally:
        for tmp in tmps.values():
            if os.path.exists(tmp):
                os.remove(tmp)


def prepare(raw_dir, out_dir) -> dict:
    """data/raw → out_dir に2つの CSV を書き、件数の報告を返す（D-24・D-48）。"""
    points_df, stations_df, report = build_tables(raw_dir)
    write_csv_atomic({POINTS_CSV: points_df, STATIONS_CSV: stations_df}, out_dir)
    return report


def main() -> int:
    try:
        report = prepare(RAW_DIR, OUT_DIR)
    except PrepareError as e:
        print(f"止まりました：{e}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
