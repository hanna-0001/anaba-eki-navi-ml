# 監査表（v2）

- 公開URL：<https://anaba-eki-navi-ml-dtuho5q2aaknnqqskpnd6t.streamlit.app>
- 確かめた日：2027-01-01
- 確かめたコミット：9eeaf1d（プルリクエスト #1）

| AC | 証拠 | 結果 |
|---|---|---|
| AC-01 | 公開URLで北千住3km（14駅、1位は北千住）と立川3km（9駅、案内文あり）を手で確認。「中野」と打って中野が選ばれることも確認。test_ac01 の各テスト、test_d41 | ✅ |
| AC-02 | 公開URLで小菅が「参考値」だけになり、割合・金額・バーが出ないことを確認。test_ac02 の各テスト | ✅ |
| AC-03 | test_ac03 | ✅ |
| AC-04 | 自分のMacでモデルの名前を変えて起動し、案内文だけを確認。test_ac04 | ✅ |
| AC-05 | check.sh の2番。app.py に学習のコードなし | ✅ |
| AC-06 | check.sh の3番と4番。README と公開URLに出典2つ。作者名は hanna-0001 だけ | ✅ |
| AC-07 | test_ac07（元データがある自分のMacで合格。GitHub Actions では元データがないのでスキップ） | ✅ |
| AC-08 | test_ac08、test_d43_list_scores_match_saved | ✅ |
| AC-11 | test_ac11 の各テスト | ✅ |
| AC-12 | test_ac12 の各テスト。本番で2回動かし、experiments/gate_log.csv に2行残ったことを確認 | ✅ |
| AC-13 | test_ac13 の各テスト。コミットしていない変更がある状態で動かし、止まって番号1になることを確認 | ✅ |

テスト：59本合格（GitHub Actions では58本合格、1本スキップ）。

# 監査表（v1）

- 公開URL：<https://anaba-eki-navi-ml-dtuho5q2aaknnqqskpnd6t.streamlit.app>
- 確かめた日：2026-12-31
- 確かめたコミット：aa6ab4d

| AC | 証拠 | 結果 |
|---|---|---|
| AC-01 | 公開URLで北千住3km（14駅、1位は北千住）と立川3km（9駅、案内文あり）を手で確認。test_ac01 の各テスト | ✅ |
| AC-02 | 公開URLで小菅に「参考値」。test_ac02 | ✅ |
| AC-03 | test_ac03 | ✅ |
| AC-04 | 自分のMacでモデルの名前を変えて起動し、案内文だけを確認。test_ac04 | ✅ |
| AC-05 | check.sh の2番。app.py に学習のコードなし | ✅ |
| AC-06 | check.sh の3番と4番。README と公開URLに出典2つ。作者名は hanna-0001 だけ | ✅ |
| AC-07 | test_ac07（元データがある自分のMacで合格） | ✅ |
| AC-08 | test_ac08、test_d43_list_scores_match_saved | ✅ |

テスト：23本合格。レビュー役：順位がまちがう不具合は0件、公開前の指摘2つは修正済み。
