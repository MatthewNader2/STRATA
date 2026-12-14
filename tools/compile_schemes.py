#!/usr/bin/env python3
"""
tools/compile_schemes.py — Compiler CLI for STRATA's separate Algebraic Schemes & Traits DB.

Usage:
    python3 tools/compile_schemes.py [--schemes-dir schemes] [--db-path schemes/schemes.db]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for p in (str(SRC_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scheme_db import compile_schemes_db, validate_scheme_purity  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile STRATA algebraic schemes manifests into schemes.db.")
    parser.add_argument("--schemes-dir", default=str(ROOT_DIR / "schemes"), help="Directory containing *.json scheme manifests.")
    parser.add_argument("--modules-dir", default=str(ROOT_DIR / "modules"), help="Directory containing module manifests for scheme purity validation.")
    parser.add_argument("--db-path", default=str(ROOT_DIR / "schemes" / "schemes.db"), help="Output compiled DB file path.")
    args = parser.parse_args(argv)

    purity_violations = validate_scheme_purity(schemes_dir=args.schemes_dir, modules_dir=args.modules_dir)
    if purity_violations:
        for pv in purity_violations:
            print(f"[compile_schemes] PURITY ERROR: {pv}", file=sys.stderr)
        return 1

    try:
        compiled = compile_schemes_db(schemes_dir=args.schemes_dir, db_path=args.db_path)
    except Exception as exc:
        print(f"[compile_schemes] ERROR: {exc}", file=sys.stderr)
        return 1

    realization_count = sum(len(s.realizations) for s in compiled.schemes)
    hole_count = sum(len(s.holes) for s in compiled.schemes)
    print(
        f"[compile_schemes] OK — compiled {len(compiled.schemes)} schemes "
        f"({realization_count} realizations, {hole_count} typed holes, "
        f"{len(compiled.traits)} traits, {len(compiled.trait_instances)} trait instances) "
        f"into {args.db_path} [schema={compiled.schema_version}, fp={compiled.fingerprint[:12]}]."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
