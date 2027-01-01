"""合格判定：挑戦者（新しいモデル）を今のモデルとくらべて、合否を出す（AC-11〜13、D-59〜D-66）。"""

import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn

from src.challengers import CHALLENGERS
from src.features import DataError, load_points
from src.train import (
    TrainError,
    build_pipeline,
    choose_alpha,
    make_splits,
    make_xy,
    rmse,
    station_scores,
)

# 合格の線（D-27：試す前に決めた。結果を見てから変えない）
MIN_IMPROVE_PCT = 10
MIN_FOLDS_WON = 4
TOP_N = 10
ROOT = Path(__file__).resolve().parent.parent
# 判定の結果を変えるものだけを見る（D-32）
WATCHED = ["src", "data/land_price_points.csv", "requirements.txt"]
# 記録の列13個（D-47）。変えるときは先に人が決める
LOG_COLUMNS = [
    *("judged_at", "commit", "model", "settings", "data_version"),
    *("rmse_base", "rmse_new", "improve_pct", "folds_won", "ref_base", "ref_new"),
    *("result", "failed_rule"),
]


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


def uncommitted_changes(root=ROOT) -> str:
    """対象の3か所の、コミットしていない変更を文字で返す。空の文字なら変更なし（AC-13、D-32）。"""
    result = subprocess.run(  # 1
        ["git", "status", "--porcelain", "--", *WATCHED],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:  # 2
        raise GateError("git で変更を調べられないので、判定しません")
    return result.stdout  # 3


def data_version(path) -> str:
    """中身の SHA-256 の先頭12文字。1文字でも変わると、別の値になる（D-47）。"""
    data = Path(path).read_bytes()  # 1
    return hashlib.sha256(data).hexdigest()[:12]  # 2・3


def oof_predict(make_model, X, y, splits) -> np.ndarray:
    """全部の地点を、その地点の班を見ていないモデルで予想する（D-05・D-26）。"""
    oof = np.full(len(y), np.nan)  # 1
    for train_idx, test_idx in splits:  # 2
        model = make_model()  # 3
        model.fit(X.iloc[train_idx], y[train_idx])  # 4
        oof[test_idx] = model.predict(X.iloc[test_idx])  # 5
    return oof  # 6


def count_reference(points, y, oof) -> int:
    """安い順の上位10駅のうち、土地が1つだけの駅（参考値）の数（AC-11 の③、D-06）。"""
    scores = station_scores(points, y, oof)  # 1
    top = scores.sort_values(["residual_mean", "station_id"]).head(TOP_N)  # 2・3
    return int((top["n_points"] == 1).sum())  # 4・5


def measure(points, y, splits, oof_base, oof_new) -> dict:
    """2つの予想をくらべた数を6つ返す。合否は決めない（AC-11、D-26・D-59）。"""
    rmse_base = rmse(y, oof_base)  # 1
    rmse_new = rmse(y, oof_new)  # 1
    improve_pct = (rmse_base - rmse_new) / rmse_base * 100  # 2
    folds_won = 0  # 3
    for _, test_idx in splits:  # 4
        if rmse(y[test_idx], oof_new[test_idx]) < rmse(y[test_idx], oof_base[test_idx]):  # 5
            folds_won += 1  # 6
    return {  # 7
        "rmse_base": rmse_base,
        "rmse_new": rmse_new,
        "improve_pct": improve_pct,
        "folds_won": folds_won,
        "ref_base": count_reference(points, y, oof_base),
        "ref_new": count_reference(points, y, oof_new),
    }


def append_log(path, row) -> None:
    """判定1回ぶんを、記録のいちばん下に1行足す。前の行は消さない（AC-12、D-32・D-47）。"""
    path = Path(path)
    if set(row) != set(LOG_COLUMNS):  # 1
        raise GateError("記録の項目が13個の列と違うので、書きません")
    is_new = not path.exists()  # 2
    if not is_new:  # 3
        with path.open(encoding="utf-8", newline="") as f:
            if next(csv.reader(f), []) != LOG_COLUMNS:
                raise GateError("今ある記録の見出しが13個の列と違うので、書きません")
    with path.open("a", encoding="utf-8", newline="") as f:  # 4
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS, lineterminator="\n")
        if is_new:  # 5
            writer.writeheader()
        writer.writerow(row)  # 6


def main(args, root=ROOT) -> int:
    """合格判定を1回動かす。判定できたら0（不合格でも0）、止まったら1を返す（AC-11〜13、D-63）。"""
    try:
        if len(args) != 1 or args[0] not in CHALLENGERS:  # 1
            raise GateError(f"挑戦者の名前を1つ書いてください：{'・'.join(CHALLENGERS)}")
        changes = uncommitted_changes(root)  # 2
        if changes:
            raise GateError(f"コミットしていない変更があるので、判定しません\n{changes}")
        points_csv = root / "data" / "land_price_points.csv"
        points = load_points(points_csv)  # 3
        X, y, _ = make_xy(points)
        splits = make_splits(points)
        alpha, _, _ = choose_alpha(X, y, splits)  # 4
        make_new = CHALLENGERS[args[0]]
        oof_base = oof_predict(lambda: build_pipeline(alpha), X, y, splits)  # 5
        oof_new = oof_predict(make_new, X, y, splits)
        m = measure(points, y, splits, oof_base, oof_new)  # 6
        result, failed = judge(m["improve_pct"], m["folds_won"], m["ref_base"], m["ref_new"])  # 7
        git = ["git", "rev-parse", "--short", "HEAD"]
        commit = subprocess.run(git, cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        new = make_new()[-1]
        settings = {"base": "Ridge", "alpha": alpha, "new": type(new).__name__, "params": new.get_params()}
        row = {  # 8
            **m,
            "judged_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "commit": commit,
            "model": args[0],
            "settings": json.dumps({**settings, "sklearn": sklearn.__version__}, sort_keys=True),
            "data_version": data_version(points_csv),
            "result": result,
            "failed_rule": failed,
        }
        append_log(root / "experiments" / "gate_log.csv", row)  # 9
    except (GateError, DataError, TrainError) as e:  # 10
        print(f"止まりました：{e}", file=sys.stderr)
        return 1
    print(f"{result} {failed}")  # 11
    print(f"RMSE {m['rmse_base']:.4f} → {m['rmse_new']:.4f}（{m['improve_pct']:.2f}% 改善）")
    print(f"勝った班 {m['folds_won']}/{len(splits)}、上位{TOP_N}駅の参考値 {m['ref_base']} → {m['ref_new']}駅")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
