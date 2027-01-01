"""合格判定にかける挑戦者（新しいモデル）の作り方（D-61・D-62）。判定のコードは src/gate.py に置く。"""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import YOUTO_CATEGORIES


def youto_to_category(X: pd.DataFrame) -> pd.DataFrame:
    """用途の文字を「種類」に直す。"""
    X = X.copy()                                                           # ①
    X["youto"] = pd.Categorical(X["youto"], categories=YOUTO_CATEGORIES)   # ②③
    return X


def make_hgb() -> Pipeline:
    """1人目：常識つき HGB。人数が多いほど下がらない（1）、東京駅から遠いほど上がらない（-1）。
    新宿・渋谷・池袋の近くの高さは表せない。「街までの距離」を足した2人目で試す（D-68）。"""
    hgb = HistGradientBoostingRegressor(                       # ①
        early_stopping=False,
        random_state=0,
        monotonic_cst={"passengers": 1, "dist_tokyo_km": -1},  # ②
    )
    return Pipeline([("youto", FunctionTransformer(youto_to_category)), ("hgb", hgb)])  # ③


# 名前 → 作り方（() をつけないので、まだ作らない）
CHALLENGERS = {"hgb": make_hgb}