#!/usr/bin/env python3
"""
Run ALL enabled FL experiments, each in its own subprocess (MLP/Opacus-hang-safe),
resumable via skip-if-already-done. Results -> results/federated_exp.db.

Usage:
    python3 experiments/run_fl_all.py            # resume: skip entries already in DB
    python3 experiments/run_fl_all.py --no-skip  # re-run everything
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
CONFIG = ROOT / "config" / "fl_experiments.yaml"
DB_PATH = ROOT / "results" / "federated_exp.db"
WORKER = ROOT / "experiments" / "run_one_fl.py"


def _already_done(exp_id: str) -> bool:
    if not DB_PATH.exists():
        return False
    conn = sqlite3.connect(DB_PATH)
    try:
        n = conn.execute(
            "SELECT COUNT(*) FROM experiment_results WHERE experiment_id = ?", (exp_id,)
        ).fetchone()[0]
    except sqlite3.OperationalError:
        n = 0
    finally:
        conn.close()
    return n > 0


def main():
    no_skip = "--no-skip" in sys.argv

    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    experiments = [e for e in cfg.get("fl_experiments", []) if e.get("enabled", True)]

    if not experiments:
        print("No enabled FL experiments found.")
        sys.exit(0)

    total = len(experiments)
    skipped, passed, failed = [], [], []
    print(f"\n{'='*70}")
    print(f"FL BATCH: {total} experiments (13 targets x 3 levels)")
    print(f"{'='*70}\n")

    for i, exp in enumerate(experiments, 1):
        exp_id = exp["id"]
        prefix = f"[{i:02d}/{total}] {exp_id}"

        if not no_skip and _already_done(exp_id):
            logger.info(f"{prefix} — SKIP (already in DB)")
            skipped.append(exp_id)
            continue

        logger.info(f"{prefix} — running (target={exp.get('target')}, level={exp.get('anonymisation_level')})")
        result = subprocess.run([sys.executable, str(WORKER), exp_id], cwd=str(ROOT))
        if result.returncode == 0:
            logger.info(f"{prefix} — OK")
            passed.append(exp_id)
        else:
            logger.error(f"{prefix} — FAILED (exit {result.returncode})")
            failed.append(exp_id)

    print(f"\n{'='*70}")
    print(f"DONE — {len(passed)} passed, {len(skipped)} skipped, {len(failed)} failed")
    if failed:
        print(f"Failed: {failed}")
    print(f"Results: {DB_PATH}")
    print(f"{'='*70}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
