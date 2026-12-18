#!/usr/bin/env python3
"""
Full clean rebuild: run EVERY enabled experiment across all blocks in one
resumable session, each in its own subprocess (MLP-safe isolation).

Blocks run in order:
    experiments (readmission) -> multitarget_experiments (mortality/los/icu)
    -> disease_experiments -> operational_experiments

Usage:
    python3 experiments/run_all.py            # resume: skip entries already in DB
    python3 experiments/run_all.py --fresh    # wipe DB first, then run all
    python3 experiments/run_all.py --no-skip  # re-run everything, don't skip

Interruption-safe: completed entries are saved per-subprocess; re-running
skips whatever is already in the DB (unless --no-skip).
"""

import sys
import subprocess
import sqlite3
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
CONFIG = ROOT / "config" / "experiments.yaml"
DB_PATH = ROOT / "results" / "centralised_exp.db"
WORKER = ROOT / "experiments" / "run_one_experiment.py"

BLOCKS = [
    "experiments",
    "disease_experiments",
    "operational_experiments",
]


def _already_done(exp_id: str) -> bool:
    if not DB_PATH.exists():
        return False
    conn = sqlite3.connect(DB_PATH)
    try:
        n = conn.execute(
            "SELECT COUNT(*) FROM experiment_results WHERE experiment_id = ?", (exp_id,)
        ).fetchone()[0]
    except sqlite3.OperationalError:
        # Table doesn't exist yet (e.g. right after --fresh) -> nothing done.
        n = 0
    finally:
        conn.close()
    return n > 0


def main():
    fresh = "--fresh" in sys.argv
    no_skip = "--no-skip" in sys.argv

    if fresh and DB_PATH.exists():
        # Drop just the results table so the schema (and id sequence) is rebuilt
        # fresh by the worker's ExperimentRunner._init_db on next run.
        conn = sqlite3.connect(DB_PATH)
        conn.execute("DROP TABLE IF EXISTS experiment_results")
        conn.commit()
        conn.close()
        logger.info("--fresh: dropped experiment_results table (clean rebuild)")

    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)

    # Collect all enabled entries across blocks, preserving block order.
    entries = []
    for block in BLOCKS:
        for e in cfg.get(block, []):
            if e.get("enabled", True):
                entries.append((block, e["id"], e.get("target", "?"), e.get("model", "?")))

    total = len(entries)
    if total == 0:
        print("No enabled experiments found.")
        sys.exit(0)

    skipped, passed, failed = [], [], []
    print(f"\n{'='*72}")
    print(f"FULL REBUILD: {total} entries (each x6 anonymisation levels = {total*6} rows)")
    print(f"{'='*72}\n")

    for i, (block, exp_id, target, model) in enumerate(entries, 1):
        prefix = f"[{i:02d}/{total}] {exp_id}"

        if not no_skip and _already_done(exp_id):
            logger.info(f"{prefix} — SKIP (already in DB)")
            skipped.append(exp_id)
            continue

        logger.info(f"{prefix} — running (target={target}, model={model})")
        result = subprocess.run([sys.executable, str(WORKER), exp_id], cwd=str(ROOT))

        if result.returncode == 0:
            logger.info(f"{prefix} — OK")
            passed.append(exp_id)
        else:
            logger.error(f"{prefix} — FAILED (exit {result.returncode})")
            failed.append(exp_id)

    print(f"\n{'='*72}")
    print(f"DONE — {len(passed)} passed, {len(skipped)} skipped, {len(failed)} failed")
    if failed:
        print(f"Failed: {failed}")
    print(f"Results: {DB_PATH}")
    print(f"{'='*72}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
