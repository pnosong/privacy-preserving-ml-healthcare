#!/usr/bin/env python3
"""
Worker script: run a single experiment by ID from multitarget_experiments.
Called by run_multitarget.py as a subprocess.

Usage:
    python3 experiments/run_one_experiment.py <experiment_id>
"""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from experiments.runner import ExperimentRunner

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 experiments/run_one_experiment.py <experiment_id>")
        sys.exit(1)

    target_id = sys.argv[1]

    config_dir = Path(__file__).parent.parent / "config"
    results_dir = Path(__file__).parent.parent / "results"

    with open(config_dir / "experiments.yaml") as f:
        full_config = yaml.safe_load(f)

    # Search all experiment blocks by id.
    all_exps = (full_config.get('multitarget_experiments', [])
                + full_config.get('disease_experiments', [])
                + full_config.get('operational_experiments', [])
                + full_config.get('experiments', []))
    match = next((e for e in all_exps if e['id'] == target_id), None)

    if match is None:
        print(f"ERROR: experiment '{target_id}' not found in YAML")
        sys.exit(2)

    runner = ExperimentRunner(config_dir=str(config_dir), results_dir=str(results_dir))

    results = runner.pipeline.run_experiment(match)
    if not isinstance(results, list):
        results = [results]

    runner._save_results(results)
    runner._print_summary(results)

    print(f"\nDone: {target_id}")
