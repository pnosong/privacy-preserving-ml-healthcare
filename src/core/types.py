"""
Type definitions for pipeline v2
Dataclasses for configurations and results
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


class AnonymisationLevel(Enum):
    """Anonymisation levels applied in sequence"""
    NONE = "none"
    PSEUDONYM = "pseudonym_only"
    KANON = "k_anonymity"
    LDIV = "l_diversity"
    TCLOSE = "t_closeness"
    DIFFPRIV = "differential_privacy"


@dataclass
class DatasetConfig:
    """Configuration for a dataset source"""
    name: str
    type: str
    files: Dict[str, str]
    output_dir: str
    description: str


@dataclass
class IdentifierSchema:
    """Column classification schema"""
    name: str
    description: str
    direct_identifiers: List[str]
    quasi_identifiers: List[str]
    regular_features: List[str]
    target: List[str]


@dataclass
class PreprocessingConfig:
    """Preprocessing parameters"""
    imputation: str = "knn"
    outlier_handling: bool = True
    outlier_percentiles: tuple = (1, 99)
    test_size: float = 0.2
    random_state: int = 42


@dataclass
class AnonymisationConfig:
    """Anonymisation parameters"""
    k: int = 15
    l: int = 2
    t: float = 0.15
    epsilon: float = 5.0


@dataclass
class ModelConfig:
    """Model parameters"""
    name: str
    library: str
    model_type: str
    params: Dict[str, Any]


@dataclass
class ExperimentConfig:
    """Complete experiment configuration"""
    id: str
    name: str
    description: Optional[str] = None
    dataset: str = "mimic"
    identifier_schema: str = "mimic-full"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    anonymisation: AnonymisationConfig = field(default_factory=AnonymisationConfig)
    model: str = "xgboost"
    target: str = "label_unknown"
    anonymisation_levels: List[str] = field(default_factory=lambda: ["none", "standard"])
    enabled: bool = True


@dataclass
class ExperimentResult:
    """Results from an experiment run"""
    experiment_id: str
    experiment_name: str
    dataset_name: str
    target_feature: str
    anonymisation_level: str
    anon_k: int
    anon_l: int
    anon_t: float
    anon_epsilon: float
    model_name: str
    dataset_rows: int
    dataset_features: int
    rows_removed: int

    # Evaluation metrics
    auc_roc: float
    sensitivity: float
    specificity: float
    precision: float
    f1_score: float
    accuracy: float
    loss_score: float

    # Metadata
    timestamp: str
    duration_seconds: float

    # --- Data-environment provenance (added for multi-schema experiments) ---
    # target_origin:   'operational' (patient-pathway) or 'disease' (ICD-based)
    # target_prevalence: TRUE positive rate on the full cohort BEFORE any
    #                    suppression (honest base rate, not post-anonymisation).
    # source_tables:   comma-separated MIMIC subsets used to build this run.
    # feature_set:     named schema/environment identifier (e.g. 'labs_core').
    # quasi_id_columns: comma-separated columns treated as quasi-identifiers.
    # class_weight_applied: imbalance strategy used ('balanced', 'none', ...).
    # n_groups / median_group_size / pct_suppressed: k-anonymity group stats
    #                    describing how the anonymisation behaved on this run.
    target_origin: Optional[str] = None
    target_prevalence: Optional[float] = None
    source_tables: Optional[str] = None
    feature_set: Optional[str] = None
    quasi_id_columns: Optional[str] = None
    class_weight_applied: Optional[str] = None
    n_groups: Optional[int] = None
    median_group_size: Optional[float] = None
    pct_suppressed: Optional[float] = None

    parameters: Dict[str, Any] = field(default_factory=dict)
    notes: Optional[str] = None
