"""
Delete the centralised experiments database so it is recreated fresh on the next run.
id will restart from 1 and the new schema (anon_params, dataset_name,
target_feature, reordered columns) will be applied automatically.

Usage:
    python3 reset_db.py
"""

from pathlib import Path

DB_PATH = Path("results/centralised_exp.db")

if DB_PATH.exists():
    DB_PATH.unlink()
    print(f"Deleted {DB_PATH}. The database will be recreated on the next run.")
else:
    print(f"{DB_PATH} does not exist — nothing to delete.")
