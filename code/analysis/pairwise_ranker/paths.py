"""Project / report path helpers for pairwise ranker runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = PACKAGE_DIR.parent
CODE_DIR = ANALYSIS_DIR.parent
BASE_DIR = CODE_DIR.parent

DEFAULT_INPUT = BASE_DIR / "data" / "revision_groups"
REPORTS_ROOT = BASE_DIR / "reports" / "pairwise_ranker"
RUNS_DIR = REPORTS_ROOT / "runs"
LATEST_POINTER = REPORTS_ROOT / "latest.json"


def make_run_id(seed: int) -> str:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"{day}_seed{seed}"


def run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


def ensure_run_dirs(run_id: str) -> Path:
    root = run_dir(run_id)
    for sub in ("splits", "context", "checkpoints", "summaries"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    return root


def set_latest(run_id: str) -> None:
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    LATEST_POINTER.write_text(
        json.dumps({"run_id": run_id, "path": str(run_dir(run_id))}, indent=2) + "\n",
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
