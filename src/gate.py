"""門番：挑戦者を今のモデルとくらべて、合否を出す（AC-11〜13、D-59〜D-66）。"""

import math

# 合格の線（D-27：試す前に決めた。結果を見てから変えない）
MIN_IMPROVE_PCT = 10
MIN_FOLDS_WON = 4


class GateError(ValueError):
    """判定せずに止まる条件（D-65）。"""


def judge(improve_pct, folds_won, ref_base, ref_new) -> tuple[str, str]:
    """線3つとくらべて（合否, 落ちた番号）を返す。丸める前の数でくらべる（D-59）。"""
    if any(math.isnan(v) for v in (improve_pct, folds_won, ref_base, ref_new)):  # 1
        raise GateError("測った数に空（nan）があるので、判定しません")
    failed = ""  # 2
    if improve_pct < MIN_IMPROVE_PCT:  # 3
        failed += "①"
    if folds_won < MIN_FOLDS_WON:  # 4
        failed += "②"
    if ref_new > ref_base:  # 5
        failed += "③"
    return ("不合格" if failed else "合格"), failed  # 6
