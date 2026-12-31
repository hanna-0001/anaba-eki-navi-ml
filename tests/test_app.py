"""画面のテスト（AC-01・AC-04）。Streamlit の AppTest で app.py をブラウザなしで動かす。"""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
TIMEOUT = 60
ERROR_MESSAGE = "ただいま表示できません。時間をおいて、もう一度お試しください。"
ORDER_NOTE_HEAD = "相場（人の流れ"
FAKE_PATH = "/fake/dir/models/land_price_folds.joblib"


@pytest.fixture(autouse=True)
def clear_caches():
    """st.cache_data・st.cache_resource が覚えている内容を、テストの前後で消す。"""
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _start() -> AppTest:
    return AppTest.from_file(APP, default_timeout=TIMEOUT).run()


def _texts(at: AppTest) -> list[str]:
    """画面に出ている文をすべて集める。"""
    texts = []
    for elements in (at.title, at.markdown, at.caption, at.info, at.warning, at.error, at.exception):
        texts += [str(e.value) for e in elements]
    for t in at.table:
        texts.append(t.value.to_string())
    return texts


def test_ac01_app_start():
    at = _start()
    assert not at.exception
    assert [i.value for i in at.info] == ["基準の駅を選んでください"]
    assert at.radio[0].value == 3
    assert len(at.table) == 0


def test_ac01_app_kitasenju():
    at = _start()
    at.selectbox[0].select("003260").run()
    assert not at.exception
    table = at.table[0].value
    assert len(table) == 14
    assert table["順位"].iloc[0] == "14駅中1位"
    assert len(at.info) == 0
    assert any(c.value.startswith(ORDER_NOTE_HEAD) for c in at.caption)


def test_ac01_app_tachikawa():
    at = _start()
    at.selectbox[0].select("003634").run()
    assert not at.exception
    assert len(at.table[0].value) == 9
    assert any("相場より安い駅が見つかりませんでした" in i.value for i in at.info)
    assert not any(c.value.startswith(ORDER_NOTE_HEAD) for c in at.caption)
    assert any(c.value == "データがなく順位を出せない駅：2駅" for c in at.caption)


def test_ac04_app_load_error(monkeypatch):
    def fail(*args, **kwargs):
        raise FileNotFoundError(FAKE_PATH)

    # app.py は実行のたびに src.search から import するので、ここを入れかえる。テストが終わると元に戻る
    monkeypatch.setattr("src.search.load_folds", fail)
    at = _start()
    assert [e.value for e in at.error] == [ERROR_MESSAGE]
    assert len(at.selectbox) == 0
    assert len(at.radio) == 0
    for text in _texts(at):
        assert FAKE_PATH not in text
        assert "FileNotFoundError" not in text
