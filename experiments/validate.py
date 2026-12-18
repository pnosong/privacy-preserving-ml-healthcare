#!/usr/bin/env python3
"""
Validation gate (CI-style) — run BEFORE a batch to catch problems cheaply.

Checks every registered target and every enabled experiment WITHOUT training,
so a bad target/config is caught in seconds instead of after a multi-hour run.

Checks performed
----------------
Per registered environment/target (via assemble()):
  * assembles without error
  * label is binary (only {0, 1})
  * prevalence is sane (not degenerate: 0 < prevalence < 1, and not extreme)
  * NO cross-target label leakage: no OTHER label_* / readmission_30d column
    sits in the feature matrix (the class of bug that caused AUC = 1.0)
  * declared quasi-identifiers actually exist in the assembled table
  * source_label_columns (if any) are excluded from features

Per experiment entry in the YAML configs:
  * referenced target has a registered spec
  * referenced model exists in models.yaml

Exit code 0 = all good (safe to run); 1 = problems found (fix before running).

Usage:
    python3 experiments/validate.py
"""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml

# Silence the noisy assembly logs; we only want validation output.
logging.disable(logging.INFO)

from src.data.environments import SPECS, assemble, get_spec

ROOT = Path(__file__).parent.parent
CONFIG_DIR = ROOT / "config"

# A prevalence outside this band is flagged (degenerate / likely a labelling bug).
PREVALENCE_MIN = 0.005   # < 0.5% positive -> probably broken or unusable
PREVALENCE_MAX = 0.995   # > 99.5% positive -> probably broken

GREEN, RED, YELLOW, RESET = "\033[92m", "\033[91m", "\033[93m", "\033[0m"


def _ok(msg):   print(f"  {GREEN}PASS{RESET}  {msg}")
def _fail(msg): print(f"  {RED}FAIL{RESET}  {msg}")
def _warn(msg): print(f"  {YELLOW}WARN{RESET}  {msg}")


def validate_targets():
    """Assemble every registered target and check for leakage / degeneracy."""
    print(f"\n{'='*72}\nVALIDATING {len(SPECS)} REGISTERED TARGETS\n{'='*72}")
    errors = 0
    for target in sorted(SPECS):
        spec = SPECS[target]
        try:
            env = assemble(target)
        except Exception as e:
            _fail(f"{target}: assembly raised {type(e).__name__}: {e}")
            errors += 1
            continue

        df = env.df
        label = target
        feat_cols = [c for c in df.columns if c not in ("subject_id", label)]

        # 1. binary label
        uniq = set(df[label].dropna().unique().tolist())
        if not uniq.issubset({0, 1}):
            _fail(f"{target}: label not binary (values={sorted(uniq)})")
            errors += 1
            continue

        # 2. sane prevalence
        prev = float(df[label].mean())
        if not (PREVALENCE_MIN < prev < PREVALENCE_MAX):
            _fail(f"{target}: degenerate prevalence {prev:.4f} (label likely broken)")
            errors += 1
            continue

        # 3. NO cross-target label leakage (the AUC=1.0 class of bug)
        leaking = [c for c in feat_cols
                   if (c == "readmission_30d" or c.startswith("label_"))]
        if leaking:
            _fail(f"{target}: LEAKAGE — other label columns in features: {leaking}")
            errors += 1
            continue

        # 4. source_label_columns excluded from features
        bad_src = [c for c in env.source_label_columns if c in feat_cols]
        if bad_src:
            _fail(f"{target}: label-source columns leak into features: {bad_src}")
            errors += 1
            continue

        # 5. declared QIs exist
        missing_qi = [q for q in env.quasi_ids if q not in df.columns]
        if missing_qi:
            _fail(f"{target}: declared quasi-ids missing from table: {missing_qi}")
            errors += 1
            continue

        _ok(f"{target:26s} env={spec.name:12s} prev={prev:.3f} feats={len(feat_cols)} "
            f"origin={spec.origin}")
    return errors


def validate_configs():
    """Check that every enabled experiment references a valid target + model."""
    print(f"\n{'='*72}\nVALIDATING EXPERIMENT CONFIGS\n{'='*72}")
    errors = 0

    models = yaml.safe_load(open(CONFIG_DIR / "models.yaml"))["models"]
    model_names = set(models.keys())

    for cfg_file, blocks in [
        ("experiments.yaml", ["experiments", "disease_experiments", "operational_experiments"]),
        ("fl_experiments.yaml", ["fl_experiments"]),
    ]:
        cfg = yaml.safe_load(open(CONFIG_DIR / cfg_file))
        n = 0
        for block in blocks:
            for e in cfg.get(block, []):
                if not e.get("enabled", True):
                    continue
                n += 1
                eid = e.get("id", "?")
                # target has a spec?
                if get_spec(e.get("target")) is None:
                    _fail(f"{cfg_file}:{eid} — target '{e.get('target')}' has no registered spec")
                    errors += 1
                # model exists?
                if e.get("model") not in model_names:
                    _fail(f"{cfg_file}:{eid} — model '{e.get('model')}' not in models.yaml")
                    errors += 1
        _ok(f"{cfg_file}: {n} enabled entries checked")
    return errors


def main():
    print("\nPIPELINE VALIDATION GATE")
    t_err = validate_targets()
    c_err = validate_configs()

    total = t_err + c_err
    print(f"\n{'='*72}")
    if total == 0:
        print(f"{GREEN}ALL CHECKS PASSED{RESET} — safe to run experiments.")
    else:
        print(f"{RED}{total} PROBLEM(S) FOUND{RESET} — fix before running (would waste compute).")
    print(f"{'='*72}\n")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
