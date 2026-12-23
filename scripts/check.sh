#!/usr/bin/env bash
# 確認コマンド（D-38）：Ruff → grep（AC-05・AC-06）→ pytest
# どれかが落ちたら、そこで止まって 1 で終わる
set -u

fail() { echo "❌ $1"; exit 1; }

echo "== 1. Ruff（動かす前に分かるミス） =="
ruff check . || fail "Ruff で問題が見つかった"

echo "== 2. AC-05：app.py の中で学習していない =="
if [ -f app.py ]; then
  if grep -n "fit(" app.py; then fail "AC-05：app.py に fit( がある"; fi
else
  echo "（app.py はまだないのでスキップ）"
fi

echo "== 3. AC-06：秘密情報らしい言葉がない =="
if git grep -n -i -E "api_key|password|secret" -- ':^spec/' ':^audit/' ':^scripts/check.sh'; then
  fail "AC-06：秘密情報らしい言葉がある"
fi

echo "== 4. AC-06：コミットのアドレスが noreply だけ =="
bad=$(git log --format='%ae' | sort -u | grep -v 'users.noreply.github.com$' || true)
if [ -n "$bad" ]; then fail "AC-06：noreply 以外のアドレスがある"; fi

echo "== 5. pytest（AC-03・AC-07・AC-08） =="
python -m pytest -q
code=$?
if [ "$code" -eq 5 ]; then
  echo "（テストはまだ1本もないのでスキップ。AC-07 のテストができたら、このスキップを消す）"
elif [ "$code" -ne 0 ]; then
  fail "pytest が落ちた"
fi

echo "✅ 全部通った"
