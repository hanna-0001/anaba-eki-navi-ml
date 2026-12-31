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
