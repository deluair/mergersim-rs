#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
  echo "Hosted CI is prohibited" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.prompt\.txt|\.events\.jsonl|\.last\.md|\.status|\.runner\.sh|\.run\.log|.*\.DONE)$'; then
  exit 1
fi
cargo fmt --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo test --release
cargo build --release --bins
clang -O3 -std=c11 -Wall -Wextra -Werror benchmarks/reference.c -o target/release/reference
python3 benchmarks/check.py
