"""
Identifier classification and analysis
"""

import pandas as pd
from typing import Dict, List, Set
import logging

logger = logging.getLogger(__name__)


class IdentifierClassifier:
    """Classify and manage column types for privacy"""
    
    def __init__(self, schema: Dict):
        """Initialize with a schema dict
        
        Args:
            schema: Dict with keys:
                - direct_identifiers: list of column names
                - quasi_identifiers: list of column names
                - regular_features: list of column names
                - target: list of column names
        """
        self.schema = schema
        self.direct_ids = set(schema.get('direct_identifiers', []))
        self.quasi_ids = set(schema.get('quasi_identifiers', []))
        self.regular_features = set(schema.get('regular_features', []))
        self.target = set(schema.get('target', []))
        
        logger.info(f"Schema loaded:")
        logger.info(f"  Direct identifiers: {len(self.direct_ids)}")
        logger.info(f"  Quasi-identifiers: {len(self.quasi_ids)}")
        logger.info(f"  Regular features: {len(self.regular_features)}")
        logger.info(f"  Target: {len(self.target)}")
    
    def classify_dataframe(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Classify columns in dataframe"""
        classification = {
            'direct_id': [],
            'quasi_id': [],
            'regular': [],
            'target': [],
            'unknown': []
        }
        
        for col in df.columns:
            if col in self.direct_ids:
                classification['direct_id'].append(col)
            elif col in self.quasi_ids:
                classification['quasi_id'].append(col)
            elif col in self.regular_features:
                classification['regular'].append(col)
            elif col in self.target:
                classification['target'].append(col)
            else:
                classification['unknown'].append(col)
        
        return classification
    
    def get_features_for_training(self, df: pd.DataFrame,
                                  include_quasi_ids: bool = True,
                                  extra_exclude: List[str] = None) -> pd.DataFrame:
        """Extract features for model training

        Args:
            df: dataframe
            include_quasi_ids: if False, drops quasi-identifiers (tests if they're necessary)
            extra_exclude: additional columns to drop (e.g. columns a derived label
                was built from, which would otherwise leak the label into features)

        Returns:
            Features dataframe (without direct_ids, target, optionally without quasi_ids)
        """
        cols_to_drop = set(self.direct_ids) | set(self.target)

        # Leakage guard: drop every *other* known label/outcome column so that a
        # label built for one target can never be used as a feature for another.
        # Only the active target (self.target) is the label; all other outcome
        # columns present in the frame are removed.
        active = set(self.target)
        leaking_labels = {
            c for c in df.columns
            if (c == "readmission_30d" or c.startswith("label_")) and c not in active
        }
        if leaking_labels:
            logger.info(f"Leakage guard: dropping non-active label columns {sorted(leaking_labels)}")
        cols_to_drop |= leaking_labels

        if extra_exclude:
            present_extra = {c for c in extra_exclude if c in df.columns}
            if present_extra:
                logger.info(f"Leakage guard: dropping label-source columns {sorted(present_extra)}")
            cols_to_drop |= present_extra

        if not include_quasi_ids:
            cols_to_drop |= set(self.quasi_ids)
            logger.info("⚠️  Dropping quasi-identifiers (age, gender, year) - testing if necessary for prediction")

        X = df.drop(columns=list(cols_to_drop & set(df.columns)))
        logger.info(f"Features for training: {X.shape[1]} columns")

        return X
    
    def get_target(self, df: pd.DataFrame) -> pd.Series:
        """Extract target variable"""
        target_col = list(self.target)[0]  # Usually only one target
        return df[target_col]
    
    def get_quasi_ids(self) -> List[str]:
        """Get quasi-identifier columns"""
        return list(self.quasi_ids)
    
    def print_summary(self, df: pd.DataFrame):
        """Print classification summary"""
        classification = self.classify_dataframe(df)
        print("\n" + "="*60)
        print("COLUMN CLASSIFICATION SUMMARY")
        print("="*60)
        for col_type, cols in classification.items():
            if cols:
                print(f"\n{col_type.upper()} ({len(cols)}):")
                for col in cols[:10]:  # Show first 10
                    print(f"  - {col}")
                if len(cols) > 10:
                    print(f"  ... and {len(cols)-10} more")
