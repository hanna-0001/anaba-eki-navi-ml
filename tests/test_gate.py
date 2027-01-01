"""門番のテスト（AC-11・AC-13、D-59・D-60・D-65）。正しい答えは Hana が決めた（2027-01-01）。"""

import csv
import math
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_predict

from src.challengers import make_hgb
from src.features import load_points
from src.gate import (
    LOG_COLUMNS,
    ROOT,
    GateError,
    append_log,
    count_reference,
    data_version,
    judge,
    main,
    measure,
    oof_predict,
    uncommitted_changes,
)
from src.train import build_pipeline, make_splits, make_xy


@pytest.mark.parametrize(
    ("improve_pct", "folds_won", "ref_base", "ref_new", "expected"),
    [
        pytest.param(12, 5, 0, 0, ("合格", ""), id="A"),
        pytest.param(12, 3, 0, 1, ("不合格", "②③"), id="B"),
        pytest.param(9.96, 5, 0, 0, ("不合格", "①"), id="C"),
        pytest.param(12, 3, 0, 0, ("不合格", "②"), id="D"),
        pytest.param(12, 5, 0, 1, ("不合格", "③"), id="E"),
        pytest.param(10, 4, 2, 2, ("合格", ""), id="ちょうど線の上"),
    ],
)
def test_ac11_judge(improve_pct, folds_won, ref_base, ref_new, expected):
    assert judge(improve_pct, folds_won, ref_base, ref_new) == expected


def test_ac13_judge_stops_on_nan():
    with pytest.raises(GateError):  # りんごF
        judge(math.nan, 5, 0, 0)


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def empty_dir(tmp_path, monkeypatch):
    """git の箱ではない、空のフォルダ。"""
    # コミットの自動検査の中では GIT_... が本物のリポジトリを指すので、先に消す
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)
    return tmp_path


@pytest.fixture
def small_repo(empty_dir):
    """全部コミットしてある、小さな練習用のリポジトリ。"""
    for name in ["src/a.py", "data/land_price_points.csv", "requirements.txt", "experiments/gate_log.csv"]:
        path = empty_dir / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("1\n", encoding="utf-8")
    _git(empty_dir, "init")
    _git(empty_dir, "add", ".")
    _git(
        empty_dir,
        *("-c", "user.name=test", "-c", "user.email=test@users.noreply.github.com"),
        *("-c", "commit.gpgsign=false", "commit", "-m", "test"),
    )
    return empty_dir


def test_ac13_no_changes(small_repo):
    assert uncommitted_changes(small_repo) == ""


@pytest.mark.parametrize("name", ["src/a.py", "data/land_price_points.csv", "requirements.txt", "src/new.py"])
def test_ac13_finds_change(small_repo, name):
    (small_repo / name).write_text("2\n", encoding="utf-8")
    assert name in uncommitted_changes(small_repo)


def test_d32_ignores_gate_log(small_repo):
    (small_repo / "experiments/gate_log.csv").write_text("2\n", encoding="utf-8")
    assert uncommitted_changes(small_repo) == ""


def test_ac13_stops_when_git_fails(empty_dir):
    with pytest.raises(GateError):
        uncommitted_changes(empty_dir)


def test_d47_data_version_follows_content(tmp_path):
    first, renamed, changed = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    first.write_text("ringo,100\n", encoding="utf-8")
    renamed.write_text("ringo,100\n", encoding="utf-8")
    changed.write_text("ringo,101\n", encoding="utf-8")
    assert len(data_version(first)) == 12
    assert data_version(first) == data_version(renamed)  # 名前だけちがう → 同じ印
    assert data_version(first) != data_version(changed)  # 1文字ちがう → 別の印


@pytest.mark.parametrize("make_model", [lambda: build_pipeline(1.0), make_hgb], ids=["ridge", "hgb"])
def test_d05_oof_matches_cross_val_predict(make_model):
    """公式の関数と同じ予想になる＝答えを見せた班を予想していない。"""
    points = load_points(ROOT / "data" / "land_price_points.csv")
    X, y, _ = make_xy(points)
    splits = make_splits(points)
    expected = cross_val_predict(make_model(), X, y, cv=splits)
    np.testing.assert_allclose(oof_predict(make_model, X, y, splits), expected, rtol=0, atol=1e-9)


def test_ac11_count_reference_only_top10():
    """12駅を安い順に作る。土地が1つの駅は3位・10位・11位。数えるのは10位までなので2。"""
    singles = {3, 10, 11}
    ids, residual = [], []
    for rank in range(1, 13):
        for _ in range(1 if rank in singles else 2):
            ids.append(f"{rank:03d}")
            residual.append(rank - 6.0)
    points = pd.DataFrame({"station_id": ids})
    assert count_reference(points, np.array(residual), np.zeros(len(ids))) == 2


@pytest.mark.parametrize(
    ("make_model", "expected"), [(lambda: build_pipeline(1.0), 0), (make_hgb, 2)], ids=["ridge", "hgb"]
)
def test_ac11_count_reference_real_data(make_model, expected):
    """本物のデータ：Ridge は0駅、常識つき HGB は2駅（計画の記録と同じ）。"""
    points = load_points(ROOT / "data" / "land_price_points.csv")
    X, y, _ = make_xy(points)
    oof = oof_predict(make_model, X, y, make_splits(points))
    assert count_reference(points, y, oof) == expected


def test_ac11_measure_small():
    """5班×りんご2個。はずれは Ridge が全部0.4、挑戦者は班ごとに 0.2・0.2・0.2・0.4・0.6。"""
    ids = np.repeat(["a", "b", "c", "d", "e"], 2)
    y = np.zeros(10)
    splits = [(np.flatnonzero(ids != s), np.flatnonzero(ids == s)) for s in "abcde"]
    oof_new = np.repeat([0.2, 0.2, 0.2, 0.4, 0.6], 2)
    m = measure(pd.DataFrame({"station_id": ids}), y, splits, np.full(10, 0.4), oof_new)
    assert m["folds_won"] == 3  # 正しい答えは Hana が決めた
    assert m["improve_pct"] == pytest.approx(10.56, abs=0.01)  # 全部まとめて1回で計算（班ごとの平均なら20）


def test_ac11_measure_real_data():
    """本物のデータ：常識つき HGB は 8.72%・5班・参考値0→2駅（計画の記録と同じ）。"""
    points = load_points(ROOT / "data" / "land_price_points.csv")
    X, y, _ = make_xy(points)
    splits = make_splits(points)
    oof_base = oof_predict(lambda: build_pipeline(1.0), X, y, splits)
    m = measure(points, y, splits, oof_base, oof_predict(make_hgb, X, y, splits))
    assert m["improve_pct"] == pytest.approx(8.72, abs=0.01)
    assert (m["folds_won"], m["ref_base"], m["ref_new"]) == (5, 0, 2)
    assert judge(m["improve_pct"], m["folds_won"], m["ref_base"], m["ref_new"]) == ("不合格", "①③")


@pytest.fixture
def log_row():
    """記録1行ぶん。settings には「,」と「"」が入る。"""
    return {name: "1" for name in LOG_COLUMNS} | {"settings": '{"alpha": 1.0, "model": "ridge"}', "failed_rule": "①③"}


def test_ac12_append_twice(tmp_path, log_row):
    path = tmp_path / "gate_log.csv"
    append_log(path, log_row)
    append_log(path, log_row)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3  # 見出し1行＋結果2行
    assert lines[0] == ",".join(LOG_COLUMNS)
    with path.open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == [log_row, log_row]  # 「,」が入っていても、列がずれない


def test_d47_stops_on_other_header(tmp_path, log_row):
    path = tmp_path / "gate_log.csv"
    path.write_text("judged_at,commit\n", encoding="utf-8")
    with pytest.raises(GateError):
        append_log(path, log_row)
    assert path.read_text(encoding="utf-8") == "judged_at,commit\n"  # 何も足していない


def test_d47_stops_on_missing_item(tmp_path, log_row):
    del log_row["data_version"]
    with pytest.raises(GateError):
        append_log(tmp_path / "gate_log.csv", log_row)
    assert not (tmp_path / "gate_log.csv").exists()  # ファイルも作らない


@pytest.fixture
def gate_repo(small_repo):
    """本物の土地の表が入った、練習用のリポジトリ。記録はまだない。"""
    shutil.copy(ROOT / "data" / "land_price_points.csv", small_repo / "data")
    _git(small_repo, "rm", "-q", "--cached", "experiments/gate_log.csv")
    (small_repo / "experiments" / "gate_log.csv").unlink()
    _git(small_repo, "add", "data")
    _git(
        small_repo,
        *("-c", "user.name=test", "-c", "user.email=test@users.noreply.github.com"),
        *("-c", "commit.gpgsign=false", "commit", "-m", "data"),
    )
    return small_repo


def _read_log(root):
    with (root / "experiments" / "gate_log.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_ac12_main_twice_real_data(gate_repo):
    """本物のデータで2回：不合格でも番号は0。2行残り、時刻のほかは同じ。"""
    assert main(["hgb"], gate_repo) == 0
    assert main(["hgb"], gate_repo) == 0
    first, second = _read_log(gate_repo)
    assert (first["result"], first["failed_rule"], first["folds_won"]) == ("不合格", "①③", "5")
    assert all(first[name] for name in LOG_COLUMNS)  # 空欄がない
    del first["judged_at"], second["judged_at"]
    assert first == second


def test_ac13_main_stops_on_change(gate_repo):
    (gate_repo / "src" / "a.py").write_text("2\n", encoding="utf-8")
    assert main(["hgb"], gate_repo) == 1
    assert not (gate_repo / "experiments" / "gate_log.csv").exists()


def test_ac13_main_stops_on_nan(gate_repo, monkeypatch):
    monkeypatch.setattr("src.gate.oof_predict", lambda make_model, X, y, splits: np.full(len(y), np.nan))
    assert main(["hgb"], gate_repo) == 1
    assert not (gate_repo / "experiments" / "gate_log.csv").exists()


@pytest.mark.parametrize("args", [[], ["nai"], ["hgb", "hgb"]])
def test_ac13_main_stops_on_wrong_name(gate_repo, args):
    assert main(args, gate_repo) == 1
