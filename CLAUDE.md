# CLAUDE.md

詳細は実装計画（リポジトリ外）の D-xx。分からないときは推測で補わず、質問する。

1. Python 3.14。venv は python3.14 -m venv .venv で作る（D-23）
2. 処理の本体は src/ に関数で置く。ノートブックとテストは呼ぶだけ（D-24）
3. app.py には画面だけを書く。前処理・学習・穴場度の計算は src/ に置く（D-33）
4. 駅名・駅ID・座標を説明変数に入れない（D-03）
5. 残差は GroupKFold（groups＝駅ID）の split で5回 fit した担当モデルで出す。各駅は、その駅を見ていない担当モデルで予想する。担当モデル5つと「駅ID→班」の対応表を models/land_price_folds.joblib に保存する。最終モデル1つで一覧を predict しない（D-05・D-43）
6. データ有無コードで「データなし」は NaN にし、0人にしない（D-20）
7. 前処理とモデルは Pipeline にまとめる。requirements.txt のバージョンを勝手に変えない。アプリで使うライブラリは requirements.txt、開発だけで使うものは requirements-dev.txt（D-08）
8. 精度の実験は1回に1つだけ変え、同じ GroupKFold・同じ RMSE で測り、experiments/log.md に記録する。ふつうの KFold は使わない（D-31・D-32）
9. エラー画面にファイルのパスや例外の中身を出さない（D-11）
10. APIキーやパスワードをコードに直書きしない（実装計画「費用とセキュリティ」）
11. 合格の条件は spec/acceptance.md の AC-xx。作業の前にどのACのためかを書く。spec/acceptance.md は人間が決めるので書き換えず、提案だけする（D-34）
12. テストの名前に AC 番号を入れる（例：test_ac03_...）。AC がない設計の確認は D 番号を入れる（例：test_d42_...）（D-34）
13. data/raw/ の元データは書き換えない（D-18）
14. 乱数を使う処理は random_state を固定する（D-14・D-26）
15. 穴場度＝実際の対数地価 − 予想の、駅ごとの平均。小さい（マイナスに大きい）ほど穴場（D-43）
16. コミットのときに scripts/check.sh が自動で動く。落ちたら原因を直す。--no-verify で飛ばさない（D-56）
