#!/usr/bin/env python3
"""
Worker: run ONE FL experiment by id (subprocess-isolated, MLP-hang-safe).
Called by run_fl_all.py.

Usage:
    python3 experiments/run_one_fl.py <fl_experiment_id>
"""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from experiments.federated_runner import FederatedRunner

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 experiments/run_one_fl.py <fl_experiment_id>")
        sys.exit(1)

    exp_id = sys.argv[1]
    config_dir = Path(__file__).parent.parent / "config"
    results_dir = Path(__file__).parent.parent / "results"

    with open(config_dir / "fl_experiments.yaml") as f:
        cfg = yaml.safe_load(f)

    fl_settings = cfg.get("fl_settings", {})
    match = next((e for e in cfg.get("fl_experiments", []) if e["id"] == exp_id), None)
    if match is None:
        print(f"ERROR: FL experiment '{exp_id}' not found in fl_experiments.yaml")
        sys.exit(2)

    runner = FederatedRunner(config_dir=str(config_dir), results_dir=str(results_dir))
    result = runner._run_one(match, fl_settings)
    runner._save_results([result], fl_settings)
    print(f"\nDone: {exp_id} | AUC-ROC={result.auc_roc:.4f}")
