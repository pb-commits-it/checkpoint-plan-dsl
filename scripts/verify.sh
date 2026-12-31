#!/usr/bin/env bash
set -euo pipefail

export LC_ALL=C
export RUSTUP_AUTO_INSTALL=0
export CARGO_NET_OFFLINE=true
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-2}"
export RUST_TEST_THREADS="${RUST_TEST_THREADS:-2}"
export MAKEFLAGS="${MAKEFLAGS:--j2}"

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "${SCRIPT_DIR}/.." && pwd)"
CDPATH='' cd -- "$REPO_ROOT"

if [ "${STRICT_TREE:-0}" = "1" ]; then
  export CPD_STRICT_TREE=1
fi

echo "=== Checking zero external crate dependencies in Cargo.toml and Cargo.lock ==="
python3 -I -B - <<'PY'
import os

with open("Cargo.toml", "r", encoding="utf-8") as fh:
    section = None
    seen_deps = False
    seen_dev_deps = False
    for raw_line in fh:
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if section == "dependencies":
                seen_deps = True
            elif section == "dev-dependencies":
                seen_dev_deps = True
            elif (
                section.startswith("dependencies.")
                or section.startswith("dev-dependencies.")
                or section.startswith("build-dependencies.")
                or section.endswith(".dependencies")
                or section.endswith(".dev-dependencies")
                or section.endswith(".build-dependencies")
            ):
                raise SystemExit(f"FAIL: unexpected dependency table [{section}] in Cargo.toml")
        elif section in ("dependencies", "dev-dependencies", "build-dependencies"):
            raise SystemExit(f"FAIL: non-empty dependency entry in Cargo.toml: {line}")
    if not seen_deps or not seen_dev_deps:
        raise SystemExit("FAIL: Cargo.toml must declare empty [dependencies] and [dev-dependencies]")

with open("Cargo.lock", "rb") as fh:
    lock_raw = fh.read()
pkg_count = lock_raw.count(b"[[package]]")
if pkg_count != 1:
    raise SystemExit(f"FAIL: Cargo.lock must contain exactly 1 package, found {pkg_count}")
if os.path.exists(".github"):
    raise SystemExit("FAIL: .github directory must not exist")
PY

echo "=== Running default offline Rust verification matrix ==="
cargo fmt --check </dev/null
cargo clippy --offline --locked --all-targets -- -D warnings </dev/null
cargo clippy --offline --locked --all-targets --features mutants -- -D warnings </dev/null
cargo test --offline --locked </dev/null
cargo test --offline --locked --features mutants </dev/null
cargo test --offline --locked --release </dev/null
cargo build --offline --locked --release </dev/null

MSRV_TC="${MSRV_TOOLCHAIN:-1.85.0}"
if [ "${SKIP_MSRV:-0}" != "1" ]; then
  if command -v rustup >/dev/null 2>&1; then
    tc_list="$(rustup toolchain list </dev/null)"
    if [[ "$tc_list" == *"${MSRV_TC}-"* ]] || [[ $'\n'"$tc_list"$'\n' == *$'\n'"${MSRV_TC}"$'\n'* ]] || [[ $'\n'"$tc_list"$'\n' == *$'\n'"${MSRV_TC} "* ]]; then
      echo "=== MSRV toolchain ${MSRV_TC} detected; running offline MSRV checks ==="
      cargo +"${MSRV_TC}" fmt --check </dev/null
      cargo +"${MSRV_TC}" clippy --offline --locked --all-targets -- -D warnings </dev/null
      cargo +"${MSRV_TC}" clippy --offline --locked --all-targets --features mutants -- -D warnings </dev/null
      cargo +"${MSRV_TC}" test --offline --locked </dev/null
      cargo +"${MSRV_TC}" test --offline --locked --features mutants </dev/null
      cargo +"${MSRV_TC}" test --offline --locked --release </dev/null
    else
      echo "SKIP: offline MSRV toolchain '${MSRV_TC}' not installed (set MSRV_TOOLCHAIN or install offline to enable)"
    fi
  else
    echo "SKIP: rustup not found; skipping offline MSRV '${MSRV_TC}' check"
  fi
else
  echo "SKIP: MSRV check disabled via SKIP_MSRV=1"
fi

if [ "${RUN_BENCH:-0}" = "1" ]; then
  echo "=== Running large-model checkpoint plan benchmark (${BENCH_SCALE:-small}) ==="
  bench_args=(--scale "${BENCH_SCALE:-small}" --json)
  if [ -n "${BENCH_MAX_MS:-}" ]; then
    bench_args+=(--max-ms "${BENCH_MAX_MS}")
  fi
  cargo run --release --offline --locked --example bench_large_plan -- "${bench_args[@]}" </dev/null
fi

echo "PASS: offline verification completed cleanly"
