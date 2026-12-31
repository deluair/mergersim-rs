#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
  echo "Hosted CI is prohibited" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.prompt\.txt|\.events\.jsonl|\.last\.md|\.status|\.runner\.sh|.*\.(log|DONE|dta)|target/.*|__pycache__/.*)$'; then
  echo "Tracked runner or build artifact" >&2
  exit 1
fi
git diff --check
git diff --cached --check
python_bin="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ -z "${PYTHON:-}" && ! -x "$python_bin" ]]; then python_bin=python3; fi
export RUSTFLAGS="-C target-cpu=native"
export CFLAGS="-O3 -mcpu=native -std=c11 -Wall -Wextra -Werror"
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
cargo test --locked --release
cargo build --locked --release --bins
clang $CFLAGS benchmarks/reference.c -o target/release/reference
"$python_bin" benchmarks/check.py
