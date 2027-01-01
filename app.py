"""穴場駅ナビ：画面だけ（D-33）。一覧の計算は src/search.py の make_list が担当モデルで行う（D-43）。

学習・点数の計算・並べかえ・距離の計算はここに書かない。
失敗の原因は logging でサーバー側にだけ残し、画面には短い案内文だけを出す（AC-04・D-11）。
"""

import logging
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src.features import load_points
from src.search import cheapness_label, load_folds, load_stations, make_list

ROOT = Path(__file__).resolve().parent
STATIONS_CSV = ROOT / "data" / "stations.csv"
POINTS_CSV = ROOT / "data" / "land_price_points.csv"
FOLDS_PATH = ROOT / "models" / "land_price_folds.joblib"

DISTANCES_KM = [2, 3, 5, 10]
DEFAULT_KM_INDEX = 1  # 3km
FIRST_CARDS = 10  # 最初に見せる枚数。残りは押すと開く（10km では295駅になることがある）
CARD_CSS = """<style>
.card{border:1px solid #d5ddd9;border-radius:12px;padding:14px 16px;margin-bottom:12px}
.card .row{display:flex;justify-content:space-between;gap:12px;font-size:14px}
.card .name{font-size:18px;font-weight:700}
.card .rank{white-space:nowrap}
.card .big{font-size:24px;font-weight:700;margin:6px 0}
.card .cheap{color:#b4500f}
.card .ref{font-size:15px;margin:8px 0}
.card .bar{height:12px;border-radius:6px;background:#eceff0;margin:2px 0 8px}
.card .bar div{height:12px;border-radius:6px}
.card .sub{font-size:14px}
</style>"""
ERROR_MESSAGE = "ただいま表示できません。時間をおいて、もう一度お試しください。"
NOT_CHEAP_MESSAGE = (
    "この範囲には、相場より安い駅が見つかりませんでした。相場に近い順に並べています。距離を広げると、見つかることがあります。"
)
EMPTY_MESSAGE = "この範囲には、順位を出せる駅がありません。距離を広げてください。"
ORDER_NOTE = "相場（乗り降りの人数・都心からの距離・用途が似た土地の値段の予想）より安い順に並べています。"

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


def man_yen(yen: float) -> str:
    """円を「約190万円」の形にする。上から2けたに丸める（細かい数字は正確に見えすぎる、D-58）。"""
    return f"約{float(f'{yen / 10000:.2g}'):,.0f}万円/㎡"


def man_nin(passengers: float) -> str:
    """人数を「約2.6万人」の形にする。上から2けたに丸める。1万人より少なければ「約8,100人」。"""
    rounded = float(f"{passengers:.2g}")
    if rounded < 10000:
        return f"約{rounded:,.0f}人"
    return f"約{rounded / 10000:g}万人"


def bar(name: str, yen: float, longest: float, color: str) -> str:
    """値段1つ分の、名前・金額・バー。長いほうを100%にする。"""
    return (
        f'<div class="row"><span>{name}</span><span>{man_yen(yen)}</span></div>'
        f'<div class="bar"><div style="width:{yen / longest * 100:.0f}%;background:{color}"></div></div>'
    )


def card_html(row, n: int) -> str:
    """駅1つ分のカード（D-58）。計算済みの行を文字にするだけ。"""
    label = cheapness_label(row.residual_mean, row.is_reference)
    if row.is_reference:
        body = '<div class="ref">参考値：土地のデータが1つだけなので、割合は出していません</div>'
    else:
        longest = max(row.actual_yen, row.expected_yen)
        style = "big cheap" if "安い" in label else "big"
        body = (
            f'<div class="{style}">{label}</div>'
            + bar("実際の土地の値段", row.actual_yen, longest, "#146c54")
            + bar("似た条件の相場", row.expected_yen, longest, "#8fa39b")
        )
    return (
        f'<div class="card"><div class="row"><span class="name">{escape(row.display_name)}</span>'
        f'<span class="rank">{n}駅中{row.rank}位</span></div>{body}'
        f'<div class="sub">直線 {row.km:.1f}km ・ 1日の乗り降り {man_nin(row.passengers)}（{row.flow}）</div></div>'
    )


# ---- いつも出すもの ----
st.title("穴場駅ナビ")
st.write("似た条件の土地より安い駅を見つけて、出店の候補を広げるツールです。")

main = st.container()  # 入力と一覧の場所。出典より先に作り、あとで中身を入れる

st.divider()
st.markdown(
    "**このアプリの使い方**\n\n"
    "見落としていた割安な駅を見つけて、出店先の候補を広げるためのアプリです。"
    "気になる駅があったら、現地で様々な要素を見て、当アプリを出店の判断の参考にしてください。\n\n"
    "- 相場は、あくまでこのアプリの予想です。実際の値段と1.8倍ほどずれることがあります。なぜ安いのかは、数字だけでは分かりません。\n"
    "- 距離は直線です。電車での近さとは違うことがあります。\n"
    "- 1日の乗り降りは、乗った数と降りた数の合計です。同じ人が降りて、また乗ると2人分になります。乗換客を含む場合があります。\n"
    "- 土地の値段は2026年、乗り降りの人数は2024年度のデータです。\n\n"
    "**ご利用にあたって**\n"
    "- 表示する情報は、公開データをもとにした参考情報です。正確さ・最新であること・出店の成果を保証するものではありません。\n"
    "- 不動産の鑑定評価や、特定の物件・駅への出店をすすめるものではありません。\n"
    "- 国土交通省が作成・保証したものではありません。\n"
    "- 出店や契約などの最終的な判断は、現地や専門家に確認したうえで、ご自身の責任で行ってください。\n"
    "- このアプリの利用によって生じた損害について、運営者は、故意または重大な過失がある場合を除き、責任を負いません。"
    "ただし、法令により責任が免除されない場合は、この限りではありません。\n"
    "- 予告なく、内容の変更や公開の停止をすることがあります。"
)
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
    # 駅名の順にすると、打った名前とぴったり同じ駅が一番上に来る（「新宿」→ 新宿、新宿三丁目、…）
    options = stations.sort_values(["station_name", "station_id"])["station_id"].tolist()
    base_id = st.selectbox(
        "基準の駅",
        options=options,
        index=None,
        format_func=lambda sid: names[sid],
        placeholder="駅名を、はじめの文字から入れて探せます",
        filter_mode="prefix",  # 途中の文字も探すと、「新宿」で「東村山（…新宿線…）」が選ばれる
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
        cards = [card_html(row, len(table)) for row in table.itertuples()]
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
        st.html(CARD_CSS + "".join(cards[:FIRST_CARDS]))
        if len(cards) > FIRST_CARDS:
            with st.expander(f"{FIRST_CARDS + 1}位から下も見る（{len(cards) - FIRST_CARDS}駅）"):
                st.html(CARD_CSS + "".join(cards[FIRST_CARDS:]))
    if n_unranked >= 1:
        st.caption(f"データがなく順位を出せない駅：{n_unranked}駅")
