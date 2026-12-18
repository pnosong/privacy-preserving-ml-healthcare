"""
Federated experiment runner.
Reads fl_experiments + fl_settings from config/fl_experiments.yaml,
runs FL simulations (spec-engine aligned), and saves results into
results/federated_exp.db (separate from the centralised centralised_exp.db).
"""

import pandas as pd
import yaml
import logging
import sqlite3
import time
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

from src.core.pipeline import Pipeline
from src.core.types import ExperimentResult
from src.data.preprocessor import Preprocessor
from src.data.environments import get_spec, assemble
from src.privacy.federated.simulation import run_federated

logger = logging.getLogger(__name__)


class FederatedRunner:
    """Run FL experiments and save results into the centralised centralised_exp.db."""

    def __init__(self, config_dir: str, results_dir: str = "results"):
        self.config_dir = Path(config_dir)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        # FL results live in their OWN database, separate from the centralised
        # centralised_exp.db (Option A): FL is a distinct sub-study with its own
        # schema (clients / rounds / convergence). Keeping it separate means the
        # centralised DB stays FL-free and a --fresh centralised rebuild can
        # never touch FL results.
        self.db_path = self.results_dir / "federated_exp.db"

        # Load configs (reuse Pipeline's loader for YAML)
        self._pipeline = Pipeline(config_dir)
        self.configs = self._pipeline.configs

        self._init_db()

    def _init_db(self):
        """Create the self-contained FL results DB (experiment_results + logs)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Full experiment_results table (FL columns included), self-contained so
        # this DB stands alone without depending on the centralised schema.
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
                fl_num_clients   INTEGER,
                fl_num_rounds    INTEGER,
                fl_local_epochs  INTEGER,
                fl_dp_noise_mult REAL,
                fl_epsilon_spent REAL,
                target_origin    TEXT,
                target_prevalence REAL,
                source_tables    TEXT,
                feature_set      TEXT,
                quasi_id_columns TEXT,
                notes            TEXT
            )
        """)

        # Per-round convergence log.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fl_round_logs (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id  TEXT,
                round          INTEGER,
                train_loss     REAL,
                timestamp      TEXT
            )
        """)

        conn.commit()
        conn.close()
        logger.info(f"FL DB ready: {self.db_path}")

    def run_all(self, enabled_only: bool = True) -> pd.DataFrame:
        """Run all enabled FL experiments from the separate FL config file."""
        with open(self.config_dir / "fl_experiments.yaml") as f:
            full_config = yaml.safe_load(f)

        fl_settings = full_config.get('fl_settings', {})
        fl_experiments = full_config.get('fl_experiments', [])

        if enabled_only:
            fl_experiments = [e for e in fl_experiments if e.get('enabled', True)]

        logger.info(f"Running {len(fl_experiments)} FL experiments with settings: {fl_settings}")

        all_results = []
        for exp in fl_experiments:
            try:
                result = self._run_one(exp, fl_settings)
                all_results.append(result)
            except Exception as e:
                logger.error(f"Error in FL experiment {exp['id']}: {e}")
                import traceback
                traceback.print_exc()

        self._save_results(all_results, fl_settings)
        self._print_summary(all_results)
        return self._results_to_dataframe(all_results)

    def _run_one(self, exp: Dict[str, Any], fl_settings: Dict[str, Any]) -> ExperimentResult:
        start_time = time.time()
        exp_id = exp['id']
        anon_level = exp['anonymisation_level']

        logger.info(f"\n{'='*80}")
        logger.info(f"FL EXPERIMENT: {exp_id} — {exp['name']}")
        logger.info(f"Anonymisation level: {anon_level}")
        logger.info(f"{'='*80}")

        target_col = exp['target']

        # --- Assemble the SAME per-target environment as centralised (spec engine) ---
        spec = get_spec(target_col)
        if spec is None:
            raise ValueError(f"No environment spec for target '{target_col}' — FL requires "
                             f"a spec-engine target (all 13 have one).")
        assembled = assemble(target_col)
        df = assembled.df
        quasi_ids = list(assembled.quasi_ids)
        direct_ids = ['subject_id']
        target_origin = spec.origin
        target_prevalence = assembled.prevalence
        source_tables = ",".join(spec.source_tables)
        feature_set = spec.name

        # Preprocess exactly like centralised: impute numeric (target excluded) +
        # outlier-cap. String QIs pass through, encoded below.
        preprocessor = Preprocessor(imputation_method='knn', outlier_percentiles=(1, 99))
        df = preprocessor.impute(df, target_col=target_col)
        df = preprocessor.handle_outliers(df)

        # --- Encode categorical QIs GLOBALLY, before partitioning (option 1) ---
        # One shared LabelEncoder per categorical column, fit on the FULL data, so
        # every partition + the test set map the same string to the same integer
        # (FedAvg needs consistent feature meaning across partitions).
        from sklearn.preprocessing import LabelEncoder
        for col in df.columns:
            if col not in (target_col, 'subject_id') and not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = LabelEncoder().fit_transform(df[col].astype(str))

        # Feature columns = everything except id + target (matches centralised).
        feature_cols = [c for c in df.columns if c not in ('subject_id', target_col)]

        mlp_model_cfg = self.configs['models']['models']['mlp']['params']

        anon_config = {
            'k': exp.get('anon_k', 15),
            'l': exp.get('anon_l', 2),
            't': exp.get('anon_t', 0.15),
            'epsilon': exp.get('anon_epsilon', 5.0),
        }

        # Merge test_size / random_state into fl_settings for simulation
        sim_settings = dict(fl_settings)
        sim_settings['test_size'] = exp.get('test_size', 0.2)
        sim_settings['random_state'] = exp.get('random_state', 42)

        metrics = run_federated(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            anon_level=anon_level,
            fl_settings=sim_settings,
            anon_config=anon_config,
            mlp_config=mlp_model_cfg,
            quasi_ids=quasi_ids,
            direct_ids=direct_ids,
            experiment_id=exp_id,
            db_path=str(self.db_path),
        )

        duration = time.time() - start_time
        eps_str = f" | epsilon={metrics.get('epsilon_spent'):.2f}" if metrics.get('epsilon_spent') else ""
        logger.info(f"FL experiment {exp_id} done in {duration:.1f}s | AUC-ROC={metrics['auc_roc']:.4f}{eps_str}")

        # Stash FL-specific extras in parameters for _save_results to read.
        exp = dict(exp)
        exp['_epsilon_spent'] = metrics.get('epsilon_spent')
        exp['_target_origin'] = target_origin
        exp['_target_prevalence'] = target_prevalence
        exp['_source_tables'] = source_tables
        exp['_feature_set'] = feature_set
        exp['_quasi_id_columns'] = ",".join(quasi_ids)

        return ExperimentResult(
            experiment_id=exp_id,
            experiment_name=exp['name'],
            dataset_name=exp.get('dataset', 'mimic'),
            target_feature=target_col,
            anonymisation_level=anon_level,
            anon_k=exp.get('anon_k', 15),
            anon_l=exp.get('anon_l', 2),
            anon_t=metrics.get('resolved_t', exp.get('anon_t', 0.15)),
            anon_epsilon=exp.get('anon_epsilon', 5.0),
            model_name='mlp',
            dataset_rows=len(df),
            dataset_features=len(feature_cols),
            rows_removed=0,
            auc_roc=metrics['auc_roc'],
            sensitivity=metrics['sensitivity'],
            specificity=metrics['specificity'],
            precision=metrics['precision'],
            f1_score=metrics['f1_score'],
            accuracy=metrics['accuracy'],
            loss_score=metrics['loss_score'],
            timestamp=datetime.now().isoformat(),
            duration_seconds=duration,
            target_origin=target_origin,
            target_prevalence=target_prevalence,
            source_tables=source_tables,
            feature_set=feature_set,
            quasi_id_columns=",".join(quasi_ids),
            parameters=exp,
        )

    def _save_results(self, results: List[ExperimentResult], fl_settings: Dict[str, Any]):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        use_dp_map = {
            'fl_tclose': False,
            'fl_dp': True,
        }

        for result in results:
            use_dp = use_dp_map.get(result.anonymisation_level, False)
            p = result.parameters or {}
            cursor.execute("""
                INSERT INTO experiment_results
                (experiment_id, experiment_name, dataset_name, target_feature,
                 anonymisation_level, anon_k, anon_l, anon_t, anon_epsilon, model_name,
                 dataset_rows, dataset_features, rows_removed,
                 auc_roc, sensitivity, specificity, precision, f1_score, accuracy, loss_score,
                 timestamp, duration_seconds,
                 fl_num_clients, fl_num_rounds, fl_local_epochs, fl_dp_noise_mult,
                 fl_epsilon_spent, target_origin, target_prevalence, source_tables,
                 feature_set, quasi_id_columns)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                fl_settings.get('num_clients', 3),
                fl_settings.get('num_rounds', 10),
                fl_settings.get('local_epochs', 5),
                None,  # fl_dp_noise_mult: superseded by Opacus (epsilon-calibrated)
                p.get('_epsilon_spent'),
                p.get('_target_origin'),
                p.get('_target_prevalence'),
                p.get('_source_tables'),
                p.get('_feature_set'),
                p.get('_quasi_id_columns'),
            ))

        conn.commit()
        conn.close()
        logger.info(f"Saved {len(results)} FL results to {self.db_path}")

    def _results_to_dataframe(self, results: List[ExperimentResult]) -> pd.DataFrame:
        return pd.DataFrame([{
            'experiment_id': r.experiment_id,
            'experiment_name': r.experiment_name,
            'anonymisation_level': r.anonymisation_level,
            'model': r.model_name,
            'auc_roc': r.auc_roc,
            'sensitivity': r.sensitivity,
            'specificity': r.specificity,
            'precision': r.precision,
            'f1_score': r.f1_score,
            'accuracy': r.accuracy,
            'loss_score': r.loss_score,
        } for r in results])

    def _print_summary(self, results: List[ExperimentResult]):
        df = self._results_to_dataframe(results)
        print("\n" + "="*100)
        print("FL EXPERIMENT RESULTS SUMMARY")
        print("="*100)
        print(df.to_string(index=False))
        print("="*100)
