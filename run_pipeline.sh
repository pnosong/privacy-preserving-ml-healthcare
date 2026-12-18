#!/usr/bin/env bash
#
# One-command pipeline: validate -> run centralised -> run federated -> analyse.
# Produces every artifact (both DBs + all notebook figures) from scratch.
#
# Usage:
#   ./run_pipeline.sh                 # validate + run (resumable) + analyse
#   ./run_pipeline.sh --fresh         # wipe DBs and rebuild everything
#   ./run_pipeline.sh --validate-only # just the CI validation gate
#   ./run_pipeline.sh --skip-fl       # centralised + analysis only
#   ./run_pipeline.sh --skip-run      # re-run notebooks only (no training)
#
# Any failure stops the pipeline (set -e). The validation gate runs first so a
# broken target/config is caught before any multi-hour training starts.

set -euo pipefail

cd "$(dirname "$0")"
PY=".venv/bin/python3"
FRESH=""
SKIP_FL=0
SKIP_RUN=0
VALIDATE_ONLY=0

for arg in "$@"; do
  case "$arg" in
    --fresh)         FRESH="--fresh" ;;
    --skip-fl)       SKIP_FL=1 ;;
    --skip-run)      SKIP_RUN=1 ;;
    --validate-only) VALIDATE_ONLY=1 ;;
    --smoke)         SMOKE=1 ;;
    *) echo "Unknown option: $arg"; exit 2 ;;
  esac
done
SMOKE="${SMOKE:-0}"

banner() { echo; echo "========================================================================"; echo ">>> $1"; echo "========================================================================"; }

# ---- 1. Validation gate (always) ----------------------------------------
banner "STEP 1/4 — VALIDATION GATE"
$PY experiments/validate.py
if [ "$VALIDATE_ONLY" -eq 1 ]; then echo "validate-only: done."; exit 0; fi

# ---- Smoke test: run ONE fast experiment end-to-end (code-health check) --
# Catches code-breaking changes in ~30s without committing to a full batch.
# Uses a temporary DB so it never touches the real results.
if [ "$SMOKE" -eq 1 ]; then
  banner "SMOKE TEST — one experiment end-to-end (readmission, logreg)"
  $PY - <<'PYEOF'
import sys, tempfile, os
sys.path.insert(0, ".")
import yaml
from experiments.runner import ExperimentRunner
cfg = yaml.safe_load(open("config/experiments.yaml"))
exp = next(e for e in cfg["experiments"] if e["id"] == "exp_001_logreg")
exp = dict(exp); exp["anonymisation_levels"] = ["none", "differential_privacy"]  # 2 levels only
tmp = tempfile.mkdtemp()
r = ExperimentRunner(config_dir="config", results_dir=tmp)
results = r.pipeline.run_experiment(exp)
aucs = [round(x.auc_roc, 3) for x in results]
assert all(0.5 < a < 1.0 for a in aucs), f"smoke AUCs look wrong: {aucs}"
print(f"SMOKE PASS — AUCs {aucs} (temp dir discarded)")
PYEOF
  echo "smoke: done."; exit 0
fi

# ---- 2. Centralised experiments -----------------------------------------
if [ "$SKIP_RUN" -eq 0 ]; then
  banner "STEP 2/4 — CENTRALISED EXPERIMENTS (312 rows)"
  $PY experiments/run_all.py $FRESH

  # ---- 3. Federated experiments -----------------------------------------
  if [ "$SKIP_FL" -eq 0 ]; then
    banner "STEP 3/4 — FEDERATED EXPERIMENTS (39 rows)"
    if [ -n "$FRESH" ]; then
      # For a clean FL rebuild, drop its tables first (run_fl_all has no --fresh).
      $PY - <<'PYEOF'
import sqlite3, pathlib
db = pathlib.Path("results/federated_exp.db")
if db.exists():
    c = sqlite3.connect(db)
    c.execute("DROP TABLE IF EXISTS experiment_results")
    c.execute("DROP TABLE IF EXISTS fl_round_logs")
    c.commit(); c.close()
    print("federated_exp.db tables dropped for fresh rebuild")
PYEOF
    fi
    $PY experiments/run_fl_all.py
  else
    banner "STEP 3/4 — FEDERATED (skipped: --skip-fl)"
  fi
else
  banner "STEP 2-3/4 — TRAINING (skipped: --skip-run)"
fi

# ---- 4. Analysis notebooks ----------------------------------------------
banner "STEP 4/4 — ANALYSIS NOTEBOOKS"
cd notebooks
for nb in 01_data_exploration 02_overview 03_headline 04_heatmap \
          05_privacy_utility 06_per_target_detail 07_federated; do
  echo "  executing $nb ..."
  ../$PY -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=600 "$nb.ipynb" >/dev/null 2>&1 \
    && echo "    OK" || { echo "    FAILED: $nb"; exit 1; }
done
cd ..

banner "PIPELINE COMPLETE"
echo "Artifacts:"
echo "  results/centralised_exp.db   (312 rows)"
echo "  results/federated_exp.db     (39 rows)"
echo "  results/*.png                (analysis figures)"
echo "  notebooks/*.ipynb            (executed with embedded charts)"
