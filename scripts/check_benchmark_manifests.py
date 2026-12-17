#!/usr/bin/env python3
"""Check every benchmark manifest (benchmarks/**/benchmark.toml).

Schema: docs/llm/manifest-schema.md. Standard library only, Python >= 3.11.

Usage (from the repository root):
    python3 -I scripts/check_benchmark_manifests.py [ROOT]

ROOT defaults to the repository that contains this script. Prints one line per
manifest and every problem found; exits 1 if any manifest has an error,
0 otherwise. Not wired into docs/make.jl yet.
"""
from __future__ import annotations

import csv
import os
import re
import sys
import tomllib
from pathlib import Path

REQUIRED_TEXT = ("id", "what", "command", "hardware", "precision", "date", "commit", "status")
STATUSES = {"current", "superseded", "failed", "unindexed"}
FORMATS = {"csv", "text", "json", "image"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OVERRIDABLE = ("command", "hardware", "precision", "date", "commit", "status")


def nonempty_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def check_csv_header(path: Path, columns: list[str], header: bool) -> str | None:
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            first = next(csv.reader(fh), None)
    except (OSError, UnicodeDecodeError) as exc:
        return f"cannot read: {exc}"
    if first is None:
        return "file is empty"
    if header:
        found = [c.strip() for c in first]
        if found != columns:
            return f"header {found} does not match declared columns {columns}"
    elif len(first) != len(columns):
        return f"first row has {len(first)} fields, {len(columns)} columns declared"
    return None


def check_manifest(path: Path, root: Path, hardware_ids: set[str]) -> list[str]:
    errors: list[str] = []
    try:
        m = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return [f"cannot parse: {exc}"]
    folder = path.parent
    has_todo = isinstance(m.get("todo"), list) and any(nonempty_str(t) for t in m["todo"])

    for key in REQUIRED_TEXT:
        if not nonempty_str(m.get(key)):
            errors.append(f"missing or empty key '{key}'")
    if m.get("schema") != 1:
        errors.append("key 'schema' must be 1")
    if nonempty_str(m.get("status")) and m["status"] not in STATUSES:
        errors.append(f"status '{m['status']}' not in {sorted(STATUSES)}")
    date = m.get("date")
    if nonempty_str(date) and date != "unknown" and not DATE_RE.match(date):
        errors.append(f"date '{date}' is not YYYY-MM-DD or 'unknown'")

    unknown = [k for k in REQUIRED_TEXT if m.get(k) == "unknown"]
    cost = m.get("rerun_cost")
    if not isinstance(cost, dict):
        errors.append("missing table [rerun_cost]")
    else:
        if not nonempty_str(cost.get("wall_time")):
            errors.append("rerun_cost.wall_time missing or empty")
        elif cost["wall_time"] == "unknown":
            unknown.append("rerun_cost.wall_time")
        if not (isinstance(cost.get("gpus"), int) and cost["gpus"] >= 0):
            errors.append("rerun_cost.gpus must be an integer >= 0")
    if unknown and not has_todo:
        errors.append(f"keys {unknown} are 'unknown' but no 'todo' note explains why")

    hid = m.get("hardware_id")
    if hid is not None and hid not in hardware_ids:
        errors.append(f"hardware_id '{hid}' not a section of benchmarks/hardware.toml")

    for claim in m.get("claim_in", []):
        if not nonempty_str(claim):
            errors.append("empty entry in claim_in")
        elif not claim.startswith("paper:"):
            target = root / claim.split("#", 1)[0]
            if not target.exists():
                errors.append(f"claim_in path not found: {claim}")

    fig = m.get("figure")
    if fig is not None and not (folder / fig).exists() and not (root / fig).exists():
        errors.append(f"figure not found: {fig}")

    data = m.get("data")
    if not isinstance(data, list) or not data:
        errors.append("no [[data]] entry")
        data = []
    for i, entry in enumerate(data, 1):
        where = f"data[{i}]"
        name = entry.get("file")
        if not nonempty_str(name):
            errors.append(f"{where}: missing 'file'")
            continue
        where = f"data[{i}] {name}"
        fpath = folder / name
        if not fpath.is_file():
            errors.append(f"{where}: file not found")
            continue
        fmt = entry.get("format")
        if fmt not in FORMATS:
            errors.append(f"{where}: format '{fmt}' not in {sorted(FORMATS)}")
        for key in OVERRIDABLE:
            if key in entry and not nonempty_str(entry[key]):
                errors.append(f"{where}: '{key}' is empty")
        if entry.get("status", "current") not in STATUSES:
            errors.append(f"{where}: status '{entry['status']}' not in {sorted(STATUSES)}")
        if fmt == "csv":
            cols = entry.get("columns")
            if not isinstance(cols, dict) or not cols:
                errors.append(f"{where}: csv entry needs a [data.columns] table")
                continue
            empty = [c for c, unit in cols.items() if not nonempty_str(unit)]
            if empty:
                errors.append(f"{where}: columns without unit or meaning: {empty}")
            problem = check_csv_header(fpath, list(cols), entry.get("header", True))
            if problem:
                errors.append(f"{where}: {problem}")
    return errors


def main(argv: list[str]) -> int:
    root = Path(argv[1]).resolve() if len(argv) > 1 else Path(__file__).resolve().parent.parent
    bench = root / "benchmarks"
    hw_path = bench / "hardware.toml"
    try:
        hardware_ids = set(tomllib.loads(hw_path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"cannot read {hw_path}: {exc}")
        return 1
    # Exact lowercase name only: on case-insensitive file systems the glob
    # also returns Julia's Manifest.toml, which is not a benchmark manifest.
    manifests = sorted(
        Path(d) / "benchmark.toml" for d, _, files in os.walk(bench) if "benchmark.toml" in files
    )
    if not manifests:
        print(f"no benchmark.toml under {bench}")
        return 1
    failed = 0
    for path in manifests:
        rel = path.relative_to(root)
        errors = check_manifest(path, root, hardware_ids)
        if errors:
            failed += 1
            print(f"FAIL {rel}")
            for e in errors:
                print(f"     - {e}")
        else:
            print(f"ok   {rel}")
    print(f"{len(manifests)} manifest(s), {failed} with errors")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
