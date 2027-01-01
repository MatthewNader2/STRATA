#!/usr/bin/env bash
# scripts/reproduce_paper.sh — Deterministic CPU Artifact Evaluation & Verification Suite for STRATA.
#
# Usage:
#   bash scripts/reproduce_paper.sh [--cpu-only]
#   PYTHON_BIN=/path/to/python3 bash scripts/reproduce_paper.sh --cpu-only
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="cpu"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-only)
      MODE="cpu"
      shift
      ;;
    -h|--help)
      echo "Usage: bash scripts/reproduce_paper.sh [--cpu-only]"
      echo "Runs all deterministic CPU-only static, manifest, contract, compiler, pytest, Profile 0, and certificate verification gates."
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen

echo "[repro] 1/9 Static neutrality & AST hygiene check..."
"$PYTHON_BIN" scripts/check_static.py

echo "[repro] 2/9 Strict Pydantic manifest linter (including fixtures)..."
"$PYTHON_BIN" scripts/lint_modules.py --include-fixtures

echo "[repro] 3/9 Strict 5-axis & neutrality manifest audit (including fixtures)..."
"$PYTHON_BIN" scripts/audit_modules.py --strict-five-axis --strict-neutral --include-fixtures

echo "[repro] 4/9 Canonical manifest idempotency check..."
"$PYTHON_BIN" scripts/neutralize_modules.py --check --include-fixtures

echo "[repro] 5/9 Live manifest signature & placeholder contract verification..."
"$PYTHON_BIN" scripts/contract_test_manifests.py --include-fixtures --strict

echo "[repro] 6/9 Recompile SQLite Schema v8 universe DB, validate, and audit..."
"$PYTHON_BIN" tools/compile_universe.py
"$PYTHON_BIN" strata_cli.py validate
"$PYTHON_BIN" strata_cli.py audit

echo "[repro] 7/9 Full deterministic pytest suite..."
"$PYTHON_BIN" -m pytest tests/

echo "[repro] 8/9 Pure-symbolic Profile 0 theory matrix..."
"$PYTHON_BIN" test.py --profiles 0 --early-stop

echo "[repro] 9/9 Zero-LLM certificate_v1 emission & standalone verification round-trip..."
TMP_CERT="$(mktemp "${TMPDIR:-/tmp}/strata_cert_XXXXXX.json")"
trap 'rm -f "$TMP_CERT"' EXIT
"$PYTHON_BIN" -m strata run "NUMPY_LINSPACE(start=0.0, stop=1.0, num=5)" --profile 0 --no-exec --cert-out "$TMP_CERT"
"$PYTHON_BIN" -m strata verify-cert "$TMP_CERT" --db modules/universe.db --require-certified --json

echo "[repro] SUCCESS ($MODE mode): all 9 deterministic gates passed."
