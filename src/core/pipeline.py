"""
Main pipeline orchestrator
Chains all components together
"""

import pandas as pd
import yaml
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple
import time
from datetime import datetime

from src.data.preprocessor import Preprocessor
from src.data.environments import get_spec, assemble
from src.privacy.anonymisation_engine import resolve_params, apply_anonymisation
from src.privacy.identifier import IdentifierClassifier
from src.privacy.anonymisers.base import (
    PseudonyminationAnonymiser, KAnonymityAnonymiser,
    LDiversityAnonymiser, TClosenessAnonymiser,
    DifferentialPrivacyAnonymiser
)
from src.models.trainer import ModelTrainer
from src.core.types import ExperimentResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Pipeline:
    """Main privacy-ML pipeline"""
    
    def __init__(self, config_dir: str):
        """Initialize pipeline with config directory"""
        self.config_dir = Path(config_dir)
        self.configs = {}
        self._load_configs()
    
    def _load_configs(self):
        """Load all YAML configs"""
        for yaml_file in self.config_dir.glob("*.yaml"):
            with open(yaml_file) as f:
                self.configs[yaml_file.stem] = yaml.safe_load(f)
        logger.info(f"Loaded {len(self.configs)} config files")
    
    def run_experiment(self, exp_config: Dict[str, Any]) -> ExperimentResult:
        """Run a single experiment
        
        Args:
            exp_config: experiment configuration dict
        
        Returns:
            ExperimentResult with all metrics
        """
        start_time = time.time()
        logger.info(f"\n{'='*80}")
        logger.info(f"EXPERIMENT: {exp_config['id']} — {exp_config['name']}")
        logger.info(f"{'='*80}")
        
        target_col = exp_config['target']

        # ---- Assemble the per-target environment in memory (spec engine) ----
        # Each target pulls its own combination of MIMIC subsets, so the data
        # SCHEMA differs across targets. The table is built fresh here and never
        # persisted, so a label built for one target can never leak into another
        # target's features. Every target must have a registered environment spec.
        env_spec = get_spec(target_col)
        if env_spec is None:
            raise ValueError(
                f"No environment spec registered for target '{target_col}'. "
                f"Add one in src/data/environments.py (SPECS registry)."
            )
        logger.info(f"Using environment spec '{env_spec.name}' for target '{target_col}'")
        assembled = assemble(target_col)
        df = assembled.df
        rows_original = len(df)

        target_origin = env_spec.origin
        target_prevalence = assembled.prevalence
        source_tables = ",".join(env_spec.source_tables)
        feature_set = env_spec.name
        source_label_cols = assembled.source_label_columns

        # Preprocess (impute + outlier-cap); target excluded from both.
        preprocessor = Preprocessor(
            imputation_method=exp_config['preprocessing'].get('imputation', 'knn'),
            outlier_percentiles=tuple(exp_config['preprocessing'].get('outlier_percentiles', [1, 99]))
        )
        df = preprocessor.impute(df, target_col=target_col)
        df = preprocessor.handle_outliers(df)

        # Identifier schema comes from the spec: direct id + spec-declared QIs.
        schema = {
            'direct_identifiers': ['subject_id'],
            'quasi_identifiers': assembled.quasi_ids,
            'regular_features': [],  # everything else is treated as a feature
            'target': [target_col],
        }

        classifier = IdentifierClassifier(schema)
        classifier.print_summary(df)
        
        # Resolve anonymisation params once per experiment. Prevalence-relative
        # mode (ON by default) scales t to the target's base rate so privacy
        # pressure is comparable across targets of different prevalence; k, l and
        # epsilon stay constant (counts / formal budget, not rates). A YAML entry
        # can opt out with prevalence_relative: false.
        prevalence_relative = bool(exp_config.get('prevalence_relative', True))
        resolved = resolve_params(exp_config, target_prevalence, prevalence_relative)
        max_suppression = float(exp_config.get('max_suppression', 0.40))

        quasi_ids = classifier.get_quasi_ids()
        direct_ids = list(classifier.direct_ids)

        # 4. Apply anonymisation levels
        results = []

        for anon_level in exp_config['anonymisation_levels']:
            logger.info(f"\n{'─'*60}")
            logger.info(f"Anonymisation Level: {anon_level}")
            logger.info(f"{'─'*60}")

            df_anon, group_stats = apply_anonymisation(
                df, anon_level, quasi_ids, direct_ids, target_col,
                params=resolved, max_suppression=max_suppression,
            )

            rows_after = len(df_anon)
            rows_removed = rows_original - rows_after

            # Encode any categorical QIs (race/insurance/marital) to numeric,
            # AFTER anonymisation (the anonymiser needs original string values to
            # generalise, e.g. collapsing race by prefix). Models need numeric input.
            df_anon = self._encode_categoricals(df_anon, target_col)

            # 5. Train and evaluate
            X = classifier.get_features_for_training(
                df_anon,
                include_quasi_ids=(anon_level != "mimic-without-quasiid"),
                extra_exclude=source_label_cols,
            )
            y = classifier.get_target(df_anon)

            model_trainer = ModelTrainer(
                exp_config['model'],
                self.configs['models']['models'][exp_config['model']]['params']
            )

            model, X_train, X_test, y_train, y_test = model_trainer.train(
                X, y,
                test_size=exp_config['preprocessing'].get('test_size', 0.2),
                random_state=exp_config['preprocessing'].get('random_state', 42)
            )

            metrics = model_trainer.evaluate(X_test, y_test)
            model_trainer.print_summary(metrics)

            # 6. Create result
            result = ExperimentResult(
                experiment_id=exp_config['id'],
                experiment_name=exp_config['name'],
                dataset_name=exp_config.get('dataset', 'unknown'),
                target_feature=exp_config.get('target', 'unknown'),
                anonymisation_level=anon_level,
                anon_k=resolved['k'],
                anon_l=resolved['l'],
                anon_t=resolved['t'],
                anon_epsilon=resolved['epsilon'],
                model_name=exp_config['model'],
                dataset_rows=rows_after,
                dataset_features=X.shape[1],
                rows_removed=rows_removed,
                auc_roc=metrics['auc_roc'],
                sensitivity=metrics['sensitivity'],
                specificity=metrics['specificity'],
                precision=metrics['precision'],
                f1_score=metrics['f1_score'],
                accuracy=metrics['accuracy'],
                loss_score=metrics['loss_score'],
                timestamp=datetime.now().isoformat(),
                duration_seconds=time.time() - start_time,
                target_origin=target_origin,
                target_prevalence=target_prevalence,
                source_tables=source_tables,
                feature_set=feature_set,
                quasi_id_columns=",".join(quasi_ids),
                class_weight_applied=model_trainer.class_weight_applied,
                n_groups=group_stats.n_groups,
                median_group_size=group_stats.median_group_size,
                pct_suppressed=group_stats.pct_suppressed,
                parameters=exp_config,
            )

            results.append(result)

        return results

    def _encode_categoricals(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Label-encode any remaining string/object columns to numeric.

        Runs after anonymisation so the anonymiser can generalise on original
        categorical values. The target and subject_id are left untouched.
        """
        from sklearn.preprocessing import LabelEncoder
        out = df.copy()
        skip = {target_col, "subject_id"}
        # Encode every non-numeric column (covers object, pandas StringDtype, and
        # category), regardless of the specific dtype spelling.
        obj_cols = [
            c for c in out.columns
            if c not in skip and not pd.api.types.is_numeric_dtype(out[c])
        ]
        for c in obj_cols:
            out[c] = LabelEncoder().fit_transform(out[c].astype(str))
        if obj_cols:
            logger.info(f"Encoded {len(obj_cols)} categorical columns: {obj_cols}")
        return out
