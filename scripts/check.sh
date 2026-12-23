#!/usr/bin/env bash
# 確認コマンド（D-38）：Ruff → grep（AC-05・AC-06）→ pytest
# どれかが落ちたら、そこで止まって 1 で終わる
set -u

fail() { echo "❌ $1"; exit 1; }
cd "$(dirname "$0")/.." || fail "リポジトリの一番上に行けない"
[ -e .git ] || fail "リポジトリの一番上ではない"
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
python -m pytest -q -rs || fail "pytest が落ちた"

echo "✅ 全部通った"
