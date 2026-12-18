"""
Experiment runner and results tracker
"""

import pandas as pd
import yaml
import logging
from pathlib import Path
from typing import List, Dict, Any
import sqlite3
from datetime import datetime

from src.core.pipeline import Pipeline
from src.core.types import ExperimentResult

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Run all experiments from config and track results"""
    
    def __init__(self, config_dir: str, results_dir: str = "results"):
        """Initialize runner
        
        Args:
            config_dir: directory with YAML configs
            results_dir: directory to save results
        """
        self.config_dir = Path(config_dir)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        self.pipeline = Pipeline(config_dir)
        self.results = []
        
        # Initialize results database
        self.db_path = self.results_dir / "centralised_exp.db"
        self._init_db()
    
    # Data-environment provenance columns added for multi-schema experiments.
    # (name, SQL type) — applied both to fresh CREATE TABLE and as ALTER TABLE
    # migrations on an existing DB, so no data is lost when the schema grows.
    _PROVENANCE_COLUMNS = [
        ("target_origin",        "TEXT"),
        ("target_prevalence",    "REAL"),
        ("source_tables",        "TEXT"),
        ("feature_set",          "TEXT"),
        ("quasi_id_columns",     "TEXT"),
        ("class_weight_applied", "TEXT"),
        ("n_groups",             "INTEGER"),
        ("median_group_size",    "REAL"),
        ("pct_suppressed",       "REAL"),
    ]

    def _init_db(self):
        """Create results database, migrating new columns onto an existing DB.

        Fresh DBs get the full schema. Existing DBs are migrated in place via
        ALTER TABLE ADD COLUMN (idempotent) so historical rows are preserved and
        simply carry NULL for the new provenance fields.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiment_results (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id    TEXT,
                experiment_name  TEXT,
                dataset_name     TEXT,
                target_feature   TEXT,
                anonymisation_level TEXT,
                anon_k           INTEGER,
                anon_l           INTEGER,
                anon_t           REAL,
                anon_epsilon     REAL,
                model_name       TEXT,
                dataset_rows     INTEGER,
                dataset_features INTEGER,
                rows_removed     INTEGER,
                auc_roc          REAL,
                sensitivity      REAL,
                specificity      REAL,
                precision        REAL,
                f1_score         REAL,
                accuracy         REAL,
                loss_score       REAL,
                timestamp        TEXT,
                duration_seconds REAL,
                target_origin        TEXT,
                target_prevalence    REAL,
                source_tables        TEXT,
                feature_set          TEXT,
                quasi_id_columns     TEXT,
                class_weight_applied TEXT,
                n_groups             INTEGER,
                median_group_size    REAL,
                pct_suppressed       REAL,
                notes            TEXT
            )
        """)

        # Migrate: add any provenance columns missing from an older DB.
        existing = {row[1] for row in cursor.execute("PRAGMA table_info(experiment_results)")}
        for col_name, col_type in self._PROVENANCE_COLUMNS:
            if col_name not in existing:
                cursor.execute(f"ALTER TABLE experiment_results ADD COLUMN {col_name} {col_type}")
                logger.info(f"DB migration: added column {col_name} ({col_type})")

        conn.commit()
        conn.close()
        logger.info(f"Results database: {self.db_path}")
    
    def run_all(self, enabled_only: bool = True) -> pd.DataFrame:
        """Run all enabled experiments
        
        Args:
            enabled_only: only run experiments with enabled=True
        
        Returns:
            DataFrame with all results
        """
        # Load experiment config
        with open(self.config_dir / "experiments.yaml") as f:
            exp_config = yaml.safe_load(f)
        
        experiments = exp_config['experiments']
        if enabled_only:
            experiments = [e for e in experiments if e.get('enabled', True)]
        
        logger.info(f"Running {len(experiments)} experiments...")
        
        all_results = []
        for exp in experiments:
            try:
                results = self.pipeline.run_experiment(exp)
                if isinstance(results, list):
                    all_results.extend(results)
                else:
                    all_results.append(results)
            except Exception as e:
                logger.error(f"Error in experiment {exp['id']}: {e}")
                import traceback
                traceback.print_exc()
        
        # Save results
        self._save_results(all_results)
        
        # Print summary
        self._print_summary(all_results)
        
        return self._results_to_dataframe(all_results)
    
    def _save_results(self, results: List[ExperimentResult]):
        """Save results to database and CSV"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for result in results:
            cursor.execute("""
                INSERT INTO experiment_results
                (experiment_id, experiment_name, dataset_name, target_feature,
                 anonymisation_level, anon_k, anon_l, anon_t, anon_epsilon, model_name,
                 dataset_rows, dataset_features, rows_removed,
                 auc_roc, sensitivity, specificity, precision, f1_score, accuracy, loss_score,
                 timestamp, duration_seconds,
                 target_origin, target_prevalence, source_tables, feature_set,
                 quasi_id_columns, class_weight_applied,
                 n_groups, median_group_size, pct_suppressed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result.experiment_id,
                result.experiment_name,
                result.dataset_name,
                result.target_feature,
                result.anonymisation_level,
                result.anon_k,
                result.anon_l,
                result.anon_t,
                result.anon_epsilon,
                result.model_name,
                result.dataset_rows,
                result.dataset_features,
                result.rows_removed,
                result.auc_roc,
                result.sensitivity,
                result.specificity,
                result.precision,
                result.f1_score,
                result.accuracy,
                result.loss_score,
                result.timestamp,
                result.duration_seconds,
                result.target_origin,
                result.target_prevalence,
                result.source_tables,
                result.feature_set,
                result.quasi_id_columns,
                result.class_weight_applied,
                result.n_groups,
                result.median_group_size,
                result.pct_suppressed,
            ))

        conn.commit()
        conn.close()

        logger.info(f"Saved {len(results)} results to database")
    
    def _results_to_dataframe(self, results: List[ExperimentResult]) -> pd.DataFrame:
        """Convert results to DataFrame"""
        data = []
        for r in results:
            data.append({
                'experiment_id': r.experiment_id,
                'experiment_name': r.experiment_name,
                'dataset_name': r.dataset_name,
                'target_feature': r.target_feature,
                'anonymisation_level': r.anonymisation_level,
                'anon_k': r.anon_k,
                'anon_l': r.anon_l,
                'anon_t': r.anon_t,
                'anon_epsilon': r.anon_epsilon,
                'model': r.model_name,
                'rows': r.dataset_rows,
                'features': r.dataset_features,
                'rows_removed': r.rows_removed,
                'auc_roc': r.auc_roc,
                'sensitivity': r.sensitivity,
                'specificity': r.specificity,
                'precision': r.precision,
                'f1_score': r.f1_score,
                'accuracy': r.accuracy,
                'loss_score': r.loss_score,
            })
        
        return pd.DataFrame(data)
    
    def _print_summary(self, results: List[ExperimentResult]):
        """Print summary table"""
        df = self._results_to_dataframe(results)
        
        print("\n" + "="*100)
        print("EXPERIMENT RESULTS SUMMARY")
        print("="*100)
        print(df.to_string(index=False))
        print("="*100)
