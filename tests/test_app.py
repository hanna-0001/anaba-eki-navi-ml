"""画面のテスト（AC-01・AC-04）。Streamlit の AppTest で app.py をブラウザなしで動かす。"""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
TIMEOUT = 60
ERROR_MESSAGE = "ただいま表示できません。時間をおいて、もう一度お試しください。"
ORDER_NOTE_HEAD = "相場（乗り降りの人数"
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


def _cards(at: AppTest) -> str:
    """カードの HTML を全部つなげて返す。"""
    return "".join(e.proto.body for e in at.get("html"))


def _texts(at: AppTest) -> list[str]:
    """画面に出ている文をすべて集める。"""
    texts = []
    for elements in (at.title, at.markdown, at.caption, at.info, at.warning, at.error, at.exception):
        texts += [str(e.value) for e in elements]
    texts.append(_cards(at))
    return texts


def test_ac01_app_start():
    at = _start()
    assert not at.exception
    assert [i.value for i in at.info] == ["基準の駅を選んでください"]
    assert at.radio[0].value == 3
    assert _cards(at) == ""


def test_ac01_app_kitasenju():
    at = _start()
    at.selectbox[0].select("003260").run()
    assert not at.exception
    cards = _cards(at)
    assert cards.count('class="card"') == 14
    assert cards.index("14駅中1位") < cards.index("14駅中2位")
    assert len(at.info) == 0
    assert any(c.value.startswith(ORDER_NOTE_HEAD) for c in at.caption)


def test_ac01_app_tachikawa():
    at = _start()
    at.selectbox[0].select("003634").run()
    assert not at.exception
    assert _cards(at).count('class="card"') == 9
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


def test_ac02_app_reference_card():
    """参考値の駅のカードには、割合・金額・バーが出ない（AC-02・D-58）。東中野・3km で見る。"""
    at = _start()
    at.selectbox[0].select("003549").run()
    assert not at.exception
    cards = _cards(at).split('<div class="card">')[1:]
    assert len(cards) == 26
    reference = [c for c in cards if "参考値" in c]
    assert len(reference) == 5
    for card in reference:
        for word in ("割安い", "万円", 'class="bar"'):
            assert word not in card
    assert "相場より 約4割安い" in cards[0]


def test_ac01_app_passengers():
    """カードに、1日の乗り降りの人数と言葉が出る（AC-01・D-58）。東中野・3km で見る。"""
    at = _start()
    at.selectbox[0].select("003549").run()
    cards = _cards(at).split('<div class="card">')[1:]
    assert "高田馬場" in cards[0] and "1日の乗り降り 約81万人（多い）" in cards[0]
    assert "東長崎" in cards[1] and "1日の乗り降り 約2.6万人（ふつう）" in cards[1]
    assert "沼袋" in cards[2] and "1日の乗り降り 約1.8万人（少ない）" in cards[2]


def test_d41_typed_name_comes_first():
    """駅名を打って Enter を押すと、一番上の駅が選ばれる。どの駅名でも、一番上は同じ名前の駅になる（D-41）。"""
    box = _start().selectbox[0]
    mode = box.proto.DESCRIPTOR.fields_by_name["filter_mode"].enum_type.values_by_number[box.proto.filter_mode]
    assert mode.name.endswith("PREFIX")  # はじめの文字で探す
    labels = list(box.options)
    assert len(labels) == 557
    for name in {label.split("（")[0] for label in labels}:
        first = next(label for label in labels if label.startswith(name))
        assert first.split("（")[0] == name
    assert next(label for label in labels if label.startswith("新宿")).startswith("新宿（")
