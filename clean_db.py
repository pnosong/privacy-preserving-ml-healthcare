"""
One-time DB maintenance script.

Removes:
  1. Duplicate rows — keeps the earliest (MIN id) per (experiment_id, anonymisation_level)
  2. Stale "standard" and "strong" rows — these used bundled anonymisation steps that have
     been replaced by the new granular cumulative levels (k_anonymity, l_diversity, etc.)

Usage:
  python3 clean_db.py            # dry-run: shows what would be deleted
  python3 clean_db.py --execute  # actually deletes the rows
"""

import argparse
import sqlite3
from pathlib import Path

DB_PATH = Path("results/centralised_exp.db")

STALE_LEVELS = ("standard", "strong")


def clean(db_path: Path, execute: bool):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # --- find duplicate rows (keep MIN id per experiment_id + anonymisation_level) ---
    cur.execute("""
        SELECT id, experiment_id, anonymisation_level, model_name, timestamp
        FROM experiment_results
        WHERE id NOT IN (
            SELECT MIN(id)
            FROM experiment_results
            GROUP BY experiment_id, anonymisation_level
        )
        ORDER BY id
    """)
    duplicates = cur.fetchall()

    # --- find stale bundled-level rows ---
    placeholders = ",".join("?" * len(STALE_LEVELS))
    cur.execute(f"""
        SELECT id, experiment_id, anonymisation_level, model_name, timestamp
        FROM experiment_results
        WHERE anonymisation_level IN ({placeholders})
        ORDER BY id
    """, STALE_LEVELS)
    stale = cur.fetchall()

    # Combine unique ids to delete
    to_delete = {row[0] for row in duplicates} | {row[0] for row in stale}

    print(f"\n{'DRY RUN' if not execute else 'EXECUTING'} — DB: {db_path}")
    print(f"\nDuplicate rows to remove ({len(duplicates)}):")
    for row in duplicates:
        print(f"  id={row[0]}  exp={row[1]}  level={row[2]}  model={row[3]}  ts={row[4]}")

    print(f"\nStale bundled-level rows to remove ({len(stale)}):")
    for row in stale:
        print(f"  id={row[0]}  exp={row[1]}  level={row[2]}  model={row[3]}  ts={row[4]}")

    print(f"\nTotal rows to delete: {len(to_delete)}")

    if not execute:
        print("\nRun with --execute to apply changes.")
        conn.close()
        return

    if to_delete:
        placeholders2 = ",".join("?" * len(to_delete))
        cur.execute(
            f"DELETE FROM experiment_results WHERE id IN ({placeholders2})",
            list(to_delete)
        )
        conn.commit()
        cur.execute("VACUUM")
        conn.commit()
        print(f"\nDeleted {len(to_delete)} rows and ran VACUUM.")
    else:
        print("\nNothing to delete.")

    # Show remaining rows
    cur.execute("SELECT id, experiment_id, anonymisation_level, model_name FROM experiment_results ORDER BY id")
    remaining = cur.fetchall()
    print(f"\nRemaining rows ({len(remaining)}):")
    for row in remaining:
        print(f"  id={row[0]}  exp={row[1]}  level={row[2]}  model={row[3]}")

    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean up centralised_exp.db")
    parser.add_argument("--execute", action="store_true", help="Actually delete rows (default: dry-run)")
    args = parser.parse_args()
    clean(DB_PATH, execute=args.execute)
