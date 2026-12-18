"""
Shared setup for the analysis notebooks.

Import at the top of every analysis notebook:

    from _setup import *

Provides: DB path, anonymisation ordering/labels, the 13-target catalogue
(labels + origin), colour helpers, and the data loaders (load_data,
load_all_targets). Single source of truth so the five purpose-split notebooks
stay consistent.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Paths ------------------------------------------------------------------
DB_PATH = Path(__file__).parent.parent / "results" / "centralised_exp.db"
FIG_DIR = Path(__file__).parent.parent / "results"

# --- Anonymisation levels ---------------------------------------------------
ANON_ORDER = [
    'none', 'pseudonym_only', 'k_anonymity',
    'l_diversity', 't_closeness', 'differential_privacy',
]
ANON_LABELS = ['None', 'Pseudonym', 'K-Anon', 'L-Div', 'T-Close', 'Diff.Priv']
ANON_RANK = {level: i for i, level in enumerate(ANON_ORDER)}

# --- Metrics ----------------------------------------------------------------
METRICS = ['auc_roc', 'sensitivity', 'specificity', 'precision', 'f1_score', 'accuracy', 'loss_score']
METRIC_LABELS = {
    'auc_roc': 'AUC-ROC', 'sensitivity': 'Sensitivity', 'specificity': 'Specificity',
    'precision': 'Precision', 'f1_score': 'F1 Score', 'accuracy': 'Accuracy', 'loss_score': 'Log-Loss',
}

# --- Target catalogue (13 targets: 8 operational + 5 disease) ---------------
# Ordered by origin, then prevalence, for readable cross-target charts.
OPERATIONAL_TARGETS = [
    'label_mortality', 'label_hospice_or_death', 'label_icu_transfer', 'label_los_7d',
    'readmission_30d', 'label_nonhome_discharge', 'label_prolonged_stay', 'label_emergency_admission',
]
DISEASE_TARGETS = [
    'label_pneumonia', 'label_sepsis', 'label_heart_failure', 'label_aki', 'label_diabetes',
]
ALL_TARGETS = OPERATIONAL_TARGETS + DISEASE_TARGETS

TARGET_LABELS = {
    'label_mortality': 'Mortality', 'label_hospice_or_death': 'Hospice/Death',
    'label_icu_transfer': 'ICU Transfer', 'label_los_7d': 'LOS > 7d',
    'readmission_30d': '30d Readmission', 'label_nonhome_discharge': 'Non-Home Discharge',
    'label_prolonged_stay': 'Prolonged Stay', 'label_emergency_admission': 'Emergency Admission',
    'label_pneumonia': 'Pneumonia', 'label_sepsis': 'Sepsis', 'label_heart_failure': 'Heart Failure',
    'label_aki': 'Acute Kidney Injury', 'label_diabetes': 'Type-2 Diabetes',
}
TARGET_ORIGIN = {t: 'operational' for t in OPERATIONAL_TARGETS}
TARGET_ORIGIN.update({t: 'disease' for t in DISEASE_TARGETS})

plt.rcParams['figure.dpi'] = 120


# --- Loaders ----------------------------------------------------------------
def load_data(target: str) -> pd.DataFrame:
    """Latest-run centralised results for one target (one row per model x level)."""
    conn = sqlite3.connect(DB_PATH)
    query = """
        WITH deduped AS (
            SELECT * FROM experiment_results
            WHERE target_feature = :target
              AND id IN (
                SELECT MIN(id) FROM experiment_results
                WHERE target_feature = :target
                GROUP BY experiment_id, anonymisation_level
              )
        ),
        ranked AS (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY model_name, anonymisation_level ORDER BY timestamp DESC
            ) AS rn FROM deduped
        )
        SELECT experiment_id, target_feature, target_origin, target_prevalence,
               feature_set, source_tables, quasi_id_columns, class_weight_applied,
               n_groups, median_group_size, pct_suppressed,
               anonymisation_level, anon_k, anon_l, anon_t, anon_epsilon,
               model_name, dataset_rows, dataset_features, rows_removed,
               auc_roc, sensitivity, specificity, precision, f1_score, accuracy, loss_score
        FROM ranked WHERE rn = 1
    """
    df = pd.read_sql(query, conn, params={'target': target})
    conn.close()
    df = df[df['anonymisation_level'].isin(ANON_ORDER)].copy()
    df['anon_rank'] = df['anonymisation_level'].map(ANON_RANK)
    return df.sort_values(['model_name', 'anon_rank']).reset_index(drop=True)


def load_all_targets() -> pd.DataFrame:
    """Centralised results for every target present in the DB, in catalogue order."""
    conn = sqlite3.connect(DB_PATH)
    available = pd.read_sql(
        "SELECT DISTINCT target_feature FROM experiment_results", conn
    )['target_feature'].tolist()
    conn.close()
    frames = [load_data(t) for t in ALL_TARGETS if t in available]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def assign_colors(models):
    cmap = plt.colormaps['tab10']
    return {m: cmap(i / max(len(models), 1)) for i, m in enumerate(sorted(models))}


def present_targets(df_all: pd.DataFrame):
    """Targets present in df_all, in catalogue order (operational then disease)."""
    have = set(df_all['target_feature'].unique())
    return [t for t in ALL_TARGETS if t in have]
