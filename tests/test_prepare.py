"""src/prepare.py のテスト（AC-07、D-21・D-42・D-48）。処理は src/ にあり、ここは呼ぶだけ（D-24）。"""

from pathlib import Path

import pandas as pd
import pytest

from src.features import haversine_km
from src.prepare import (
    L01_PATH,
    POINTS_CSV,
    S12_PATH,
    STATIONS_CSV,
    PrepareError,
    check_tokyo_shinjuku,
    link_points,
    match_key,
    prepare,
)

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# 東京駅・新宿駅のおよその緯度経度（S12 から作った値に近いもの）
TOKYO = (35.681283, 139.766748)
SHINJUKU = (35.690, 139.700)


def _stations(rows):
    df = pd.DataFrame(rows, columns=["station_id", "station_name", "lat", "lon"])
    df["display_name"] = df["station_name"]
    df["n_lines"] = 1
    df["passengers"] = pd.array([1000] * len(df), dtype="Int64")
    df["has_dup1"] = True
    return df


def test_ac07_prepare_twice_same_csv(tmp_path):
    """AC-07：data/raw/ の元データで prepare を2回動かすと、CSV の中身が同じ（報告の dict も同じ）。"""
    if not ((RAW_DIR / L01_PATH).exists() and (RAW_DIR / S12_PATH).exists()):
        pytest.skip("data/raw/ に元データがないため（AC-07 の Given を満たさない）")
    out_a, out_b = tmp_path / "a", tmp_path / "b"  # まだないフォルダを渡す（prepare が作る）
    report_a = prepare(RAW_DIR, out_a)
    report_b = prepare(RAW_DIR, out_b)
    for name in (POINTS_CSV, STATIONS_CSV):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name
    assert report_a == report_b
    assert not list(out_a.glob("*.tmp")) and not list(out_b.glob("*.tmp"))


def test_d42_haversine_tokyo_shinjuku():
    km = float(haversine_km(*TOKYO, *SHINJUKU))
    assert 5.0 <= km <= 7.0
    assert km == pytest.approx(6.1, abs=0.2)


def test_d48_swapped_latlon_stops():
    """緯度と経度を入れかえると 5〜7km に入らず止まる。"""
    swapped = _stations([("T", "東京", TOKYO[1], TOKYO[0]), ("S", "新宿", SHINJUKU[1], SHINJUKU[0])])
    with pytest.raises(PrepareError):
        check_tokyo_shinjuku(swapped, "T", "S")
    ok = _stations([("T", "東京", *TOKYO), ("S", "新宿", *SHINJUKU)])
    assert 5.0 <= check_tokyo_shinjuku(ok, "T", "S") <= 7.0


def test_d21_station_name_alias():
    """表記ゆれ：対応表 → NFKC → ヶ→ケ で照合し、出力の名前は S12 の元のまま。"""
    assert match_key("笹塚") == match_key("笹塚")
    assert match_key("小田急町田", alias=True) == match_key("町田")
    assert match_key("阿佐ケ谷") == match_key("阿佐ヶ谷")

    stations = _stations(
        [
            ("001", "町田", 35.5420, 139.4455),
            ("002", "阿佐ヶ谷", 35.7047, 139.6358),
            ("003", "笹塚", 35.6738, 139.6673),
        ]
    )
    points = pd.DataFrame(
        {
            "point_id": ["p1", "p2", "p3"],
            "youto_code": ["000", "000", "000"],
            "price_yen_m2": [1, 1, 1],
            "station_name": ["小田急町田", "阿佐ケ谷", "笹塚"],
            "station_dist_m": [300, 300, 300],
            "lat": [35.5430, 35.7050, 35.6760],
            "lon": [139.4460, 139.6360, 139.6680],
        }
    )
    linked, info = link_points(points, stations)
    assert linked["station_id"].tolist() == ["001", "002", "003"]
    assert info["n_linked_by_name_fix"] == 3
    assert info["n_unlinked"] == 0
    # 出力の駅名は、そろえる前の L01 の元の文字のまま
    assert linked["station_name"].tolist() == ["小田急町田", "阿佐ケ谷", "笹塚"]
