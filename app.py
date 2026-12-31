"""穴場駅ナビ：画面だけ（D-33）。一覧の計算は src/search.py の make_list が担当モデルで行う（D-43）。

学習・点数の計算・並べかえ・距離の計算はここに書かない。
失敗の原因は logging でサーバー側にだけ残し、画面には短い案内文だけを出す（AC-04・D-11）。
"""

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from src.features import load_points
from src.search import load_folds, load_stations, make_list

ROOT = Path(__file__).resolve().parent
STATIONS_CSV = ROOT / "data" / "stations.csv"
POINTS_CSV = ROOT / "data" / "land_price_points.csv"
FOLDS_PATH = ROOT / "models" / "land_price_folds.joblib"

DISTANCES_KM = [2, 3, 5, 10]
DEFAULT_KM_INDEX = 1  # 3km
ERROR_MESSAGE = "ただいま表示できません。時間をおいて、もう一度お試しください。"
NOT_CHEAP_MESSAGE = (
    "この範囲には、相場より安い駅が見つかりませんでした。相場に近い順に並べています。距離を広げると、見つかることがあります。"
)
EMPTY_MESSAGE = "この範囲には、順位を出せる駅がありません。距離を広げてください。"
ORDER_NOTE = "相場（人の流れ・都心からの距離・用途が似た土地の値段の予想）より安い順に並べています。"

logger = logging.getLogger(__name__)


@st.cache_data
def cached_stations() -> pd.DataFrame:
    return load_stations(STATIONS_CSV)


@st.cache_data
def cached_points() -> pd.DataFrame:
    return load_points(POINTS_CSV)


@st.cache_resource
def cached_folds() -> dict:
    return load_folds(FOLDS_PATH)


def to_display(table: pd.DataFrame) -> pd.DataFrame:
    """一覧を、画面に出す5列の文字にする（並びは make_list のまま）。"""
    n = len(table)
    return pd.DataFrame(
        {
            "順位": [f"{n}駅中{r}位" for r in table["rank"]],
            "駅名": table["display_name"].tolist(),
            "直線距離": [f"{km:.1f}km" for km in table["km"]],
            "人の流れ": table["flow"].tolist(),
            "参考値": ["参考値" if ref else "" for ref in table["is_reference"]],
        }
    )


# ---- いつも出すもの ----
st.title("穴場駅ナビ")
st.markdown(
    "- 候補の駅を広げるためのツールです。出店先を決めるものではありません。\n"
    "- 距離は直線です。電車での近さとは違うことがあります。\n"
    "- 人の流れは1日の乗降客数です。乗換客を含む場合があります。\n"
    "- 現地で確かめること：①前の道の人通り ②狙う客層がいるか ③競合の店"
)

main = st.container()  # 入力と一覧の場所。出典より先に作り、あとで中身を入れる

st.divider()
st.caption(
    "データの出典\n\n"
    "- 「国土数値情報（駅別乗降客数データ）」（国土交通省）"
    "（<https://nlftp.mlit.go.jp/ksj/gml/datalist/KsjTmplt-S12-2024.html>）を加工して作成\n"
    "- 「国土数値情報（地価公示データ）」（国土交通省）"
    "（<https://nlftp.mlit.go.jp/ksj/gml/datalist/KsjTmplt-L01-2026.html>）を加工して作成"
)

with main:
    # 1. 読み込み。失敗したら入力欄も出さずに止める
    loaded = False
    try:
        stations = cached_stations()
        points = cached_points()
        folds = cached_folds()
        loaded = True
    except Exception:
        logger.exception("データまたは担当モデルの読み込みに失敗しました")
    if not loaded:
        st.error(ERROR_MESSAGE)
        st.stop()

    # 2. 入力（D-41）
    names = dict(zip(stations["station_id"], stations["display_name"], strict=True))
    base_id = st.selectbox(
        "基準の駅",
        options=stations["station_id"].tolist(),
        index=None,
        format_func=lambda sid: names[sid],
        placeholder="駅名を入れて探せます",
        filter_mode="contains",
    )
    max_km = st.radio(
        "直線距離",
        DISTANCES_KM,
        index=DEFAULT_KM_INDEX,
        horizontal=True,
        format_func=lambda km: f"{km}km",
    )
    if base_id is None:
        st.info("基準の駅を選んでください")
        st.stop()

    # 3. 一覧。失敗したら入力欄は残し、一覧の場所に案内文だけを出す
    made = False
    try:
        table, n_unranked = make_list(base_id, max_km, stations, points, folds)
        made = True
    except Exception:
        logger.exception("一覧を作れませんでした")
    if not made:
        st.error(ERROR_MESSAGE)
        st.stop()

    # 4. 一覧を出す（D-44）
    if table.empty:
        st.info(EMPTY_MESSAGE)
    else:
        if table["residual_mean"].iloc[0] >= 0:
            st.info(NOT_CHEAP_MESSAGE)
        else:
            st.caption(ORDER_NOTE)
        st.table(to_display(table), hide_index=True)
        st.caption("参考値＝土地のデータが1つだけの駅")
    if n_unranked >= 1:
        st.caption(f"データがなく順位を出せない駅：{n_unranked}駅")
