"""
Base anonymisation class
"""

from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)


class Anonymiser(ABC):
    """Abstract base class for anonymisation methods"""
    
    def __init__(self, quasi_id_cols: List[str], name: str):
        """Initialize anonymiser
        
        Args:
            quasi_id_cols: list of quasi-identifier column names
            name: name of anonymisation method
        """
        self.quasi_id_cols = quasi_id_cols
        self.name = name
        self.rows_removed = 0
    
    @abstractmethod
    def anonymise(self, df: pd.DataFrame, params: Dict[str, Any] = None) -> pd.DataFrame:
        """Apply anonymisation
        
        Args:
            df: input dataframe
            params: method-specific parameters
        
        Returns:
            Anonymised dataframe
        """
        pass
    
    def report(self, df_before: pd.DataFrame, df_after: pd.DataFrame):
        """Print anonymisation report"""
        rows_removed = len(df_before) - len(df_after)
        pct = 100 * rows_removed / len(df_before) if len(df_before) > 0 else 0
        
        print(f"\n✅ {self.name}:")
        print(f"   Rows removed: {rows_removed:,} ({pct:.1f}%)")
        print(f"   Records: {len(df_before):,} → {len(df_after):,}")
        
        return rows_removed


class PseudonyminationAnonymiser(Anonymiser):
    """Replace direct identifiers with random codes"""
    
    def __init__(self, direct_id_cols: List[str]):
        super().__init__(quasi_id_cols=[], name="Pseudonymisation")
        self.direct_id_cols = direct_id_cols
        self.mapping = {}
    
    def anonymise(self, df: pd.DataFrame, params: Dict[str, Any] = None) -> pd.DataFrame:
        """Pseudonymize direct identifiers"""
        df_anon = df.copy()
        
        for col in self.direct_id_cols:
            if col in df_anon.columns:
                unique_ids = sorted(df_anon[col].unique())
                self.mapping[col] = {
                    old_id: f"ID_{i:06d}" 
                    for i, old_id in enumerate(unique_ids)
                }
                df_anon[col] = df_anon[col].map(self.mapping[col])
                logger.info(f"Pseudonymized {col}: {len(self.mapping[col])} unique values")
        
        return df_anon


class KAnonymityAnonymiser(Anonymiser):
    """Enforce k-anonymity by suppressing small groups"""
    
    def __init__(self, quasi_id_cols: List[str]):
        super().__init__(quasi_id_cols=quasi_id_cols, name="K-Anonymity")
    
    def anonymise(self, df: pd.DataFrame, params: Dict[str, Any] = None) -> pd.DataFrame:
        """Suppress groups smaller than k"""
        k = params.get('k', 15) if params else 15
        
        df_kanon = df.copy()
        group_counts = df_kanon.groupby(self.quasi_id_cols).size()
        small_groups = group_counts[group_counts < k]
        
        if len(small_groups) > 0:
            mask = df_kanon[self.quasi_id_cols].apply(tuple, axis=1).isin(small_groups.index)
            self.rows_removed = mask.sum()
            df_kanon = df_kanon[~mask]
            logger.info(f"K-anonymity (k={k}): Suppressed {len(small_groups)} groups")
        
        return df_kanon


class LDiversityAnonymiser(Anonymiser):
    """Enforce l-diversity by suppressing homogeneous groups"""
    
    def __init__(self, quasi_id_cols: List[str], sensitive_cols: List[str]):
        super().__init__(quasi_id_cols=quasi_id_cols, name="L-Diversity")
        self.sensitive_cols = sensitive_cols
    
    def anonymise(self, df: pd.DataFrame, params: Dict[str, Any] = None) -> pd.DataFrame:
        """Suppress groups with insufficient sensitive value diversity"""
        l = params.get('l', 2) if params else 2
        
        df_ldiv = df.copy()
        group_diversity = df_ldiv.groupby(self.quasi_id_cols)[self.sensitive_cols].nunique()
        low_div_groups = group_diversity[(group_diversity < l).any(axis=1)]
        
        if len(low_div_groups) > 0:
            mask = df_ldiv[self.quasi_id_cols].apply(tuple, axis=1).isin(low_div_groups.index)
            self.rows_removed = mask.sum()
            df_ldiv = df_ldiv[~mask]
            logger.info(f"L-diversity (l={l}): Suppressed {len(low_div_groups)} groups")
        
        return df_ldiv


class TClosenessAnonymiser(Anonymiser):
    """Enforce t-closeness by suppressing groups with deviant sensitive distributions"""
    
    def __init__(self, quasi_id_cols: List[str], sensitive_col: str):
        super().__init__(quasi_id_cols=quasi_id_cols, name="T-Closeness")
        self.sensitive_col = sensitive_col
    
    def anonymise(self, df: pd.DataFrame, params: Dict[str, Any] = None) -> pd.DataFrame:
        """Suppress groups whose outcome rates deviate from global rate"""
        t = params.get('t', 0.15) if params else 0.15
        
        df_tclose = df.copy()
        global_rate = df_tclose[self.sensitive_col].mean()
        group_rates = df_tclose.groupby(self.quasi_id_cols)[self.sensitive_col].mean()
        
        violating = group_rates[
            (group_rates < global_rate - t) | (group_rates > global_rate + t)
        ].index.tolist()
        
        if violating:
            mask = df_tclose[self.quasi_id_cols].apply(tuple, axis=1).isin(violating)
            self.rows_removed = mask.sum()
            df_tclose = df_tclose[~mask]
            logger.info(f"T-closeness (t={t}): Suppressed {len(violating)} groups")
        
        return df_tclose


class DifferentialPrivacyAnonymiser(Anonymiser):
    """Add Laplace noise to numeric features"""
    
    def __init__(self, exclude_cols: List[str]):
        super().__init__(quasi_id_cols=[], name="Differential Privacy")
        self.exclude_cols = set(exclude_cols)
    
    def anonymise(self, df: pd.DataFrame, params: Dict[str, Any] = None) -> pd.DataFrame:
        """Add Laplace noise to numeric columns"""
        import numpy as np
        
        epsilon = params.get('epsilon', 5.0) if params else 5.0
        seed = params.get('seed', 42) if params else 42
        
        df_dp = df.copy()
        np.random.seed(seed)
        
        # Identify numeric columns (excluding quasi-ids, direct-ids, target)
        numeric_cols = df_dp.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols if c not in self.exclude_cols]
        
        # Compute sensitivity (99th - 1st percentile range)
        for col in numeric_cols:
            sensitivity = df_dp[col].quantile(0.99) - df_dp[col].quantile(0.01)
            scale = sensitivity / epsilon if epsilon > 0 else sensitivity
            noise = np.random.laplace(loc=0, scale=scale, size=len(df_dp))
            df_dp[col] = df_dp[col] + noise
        
        logger.info(f"Differential Privacy (ε={epsilon}): Added noise to {len(numeric_cols)} numeric columns")
        
        return df_dp
