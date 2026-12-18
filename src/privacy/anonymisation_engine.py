"""
Anonymisation engine with generalisation-before-suppression and group statistics.

This wraps the cumulative anonymisation stack (pseudonym -> k-anon -> l-div ->
t-close -> DP) and adds three thesis-relevant capabilities:

1. Generalisation before suppression (#7b).
   k-anonymity normally deletes any quasi-identifier (QI) group smaller than k.
   With many QIs, groups become tiny and suppression explodes. Instead we first
   COARSEN the QIs (widen age bins, collapse high-cardinality race categories)
   step by step until the projected suppression falls under a guardrail, and only
   then suppress the few groups that still violate k. This keeps utility loss
   bounded even as more QIs are added, and is the textbook Sweeney/Samarati
   approach to k-anonymity.

2. A suppression-rate guardrail as an explicit, reportable criterion (#7b).
   If suppression at the current generalisation would exceed `max_suppression`,
   coarsen one more level and retry (until fully generalised).

3. Group statistics per run (#7b).
   n_groups, median_group_size, pct_suppressed are returned so the notebook /
   thesis can SHOW that privacy was real (groups were not near-unique) and that
   utility loss was bounded.

Prevalence-relative parameters (#11) are computed in `resolve_params` so that a
target with 5% prevalence and one with 20% experience comparable privacy pressure
rather than a constant t that means very different things at different base rates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.privacy.anonymisers.base import (
    PseudonyminationAnonymiser, KAnonymityAnonymiser,
    LDiversityAnonymiser, TClosenessAnonymiser,
    DifferentialPrivacyAnonymiser,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Group statistics
# ---------------------------------------------------------------------------

@dataclass
class GroupStats:
    n_groups: Optional[int] = None
    median_group_size: Optional[float] = None
    pct_suppressed: Optional[float] = None


def _group_stats(df: pd.DataFrame, quasi_ids: List[str],
                 rows_before: int) -> GroupStats:
    """Compute QI-group statistics on the (already anonymised) frame."""
    if not quasi_ids or df.empty:
        return GroupStats()
    sizes = df.groupby(quasi_ids).size()
    pct_supp = 100.0 * (rows_before - len(df)) / rows_before if rows_before else 0.0
    return GroupStats(
        n_groups=int(len(sizes)),
        median_group_size=float(sizes.median()),
        pct_suppressed=float(round(pct_supp, 2)),
    )


# ---------------------------------------------------------------------------
# Generalisation hierarchies (coarsen QIs step by step)
# ---------------------------------------------------------------------------

# race -> 5 coarse buckets (33 raw categories over-suppress otherwise)
_RACE_BUCKETS = {
    "WHITE": "White", "BLACK": "Black", "HISPANIC": "Hispanic",
    "ASIAN": "Asian",
}

def _coarsen_race(series: pd.Series) -> pd.Series:
    def bucket(v):
        s = str(v).upper()
        for key, label in _RACE_BUCKETS.items():
            if s.startswith(key) or key in s:
                return label
        return "Other/Unknown"
    return series.map(bucket)


def _coarsen_numeric_bin(series: pd.Series, factor: int) -> pd.Series:
    """Widen an already-binned numeric QI by merging every `factor` bins."""
    return (series // factor) * factor


def _apply_generalisation(df: pd.DataFrame, quasi_ids: List[str],
                          level: int) -> pd.DataFrame:
    """Apply generalisation `level` (0 = none) to the QI columns in place-copy.

    level 0: raw QIs.
    level 1: collapse race to 5 buckets.
    level 2: + widen age bins x2.
    level 3: + widen age bins x4 and drop year granularity (merge year groups x2).
    Higher levels keep widening age until groups are large enough.
    """
    if level <= 0:
        return df
    out = df.copy()

    if "race" in quasi_ids and "race" in out.columns:
        out["race"] = _coarsen_race(out["race"])

    if level >= 2 and "anchor_age_bin" in out.columns:
        out["anchor_age_bin"] = _coarsen_numeric_bin(out["anchor_age_bin"], 2)

    if level >= 3:
        if "anchor_age_bin" in out.columns:
            out["anchor_age_bin"] = _coarsen_numeric_bin(out["anchor_age_bin"], 4)
        if "anchor_year_group" in out.columns:
            out["anchor_year_group"] = _coarsen_numeric_bin(out["anchor_year_group"], 2)

    if level >= 4 and "anchor_age_bin" in out.columns:
        # collapse age entirely into wide (~40yr) bands
        out["anchor_age_bin"] = _coarsen_numeric_bin(out["anchor_age_bin"], 8)

    return out


def _projected_suppression(df: pd.DataFrame, quasi_ids: List[str], k: int) -> float:
    """Fraction of rows that k-anonymity WOULD suppress at this generalisation."""
    if not quasi_ids:
        return 0.0
    sizes = df.groupby(quasi_ids).size()
    small = sizes[sizes < k]
    if small.empty:
        return 0.0
    # Fraction of rows that fall in violating (< k) groups.
    mask = df[quasi_ids].apply(tuple, axis=1).isin(set(small.index))
    return float(mask.mean())


def generalise_until_safe(df: pd.DataFrame, quasi_ids: List[str], k: int,
                          max_suppression: float = 0.40,
                          max_level: int = 4) -> Tuple[pd.DataFrame, int, float]:
    """Coarsen QIs until projected suppression <= max_suppression (or max_level).

    Returns (generalised_df, level_used, projected_suppression_at_that_level).
    """
    present = [q for q in quasi_ids if q in df.columns]
    if not present:
        return df, 0, 0.0

    for level in range(0, max_level + 1):
        gdf = _apply_generalisation(df, present, level)
        proj = _projected_suppression(gdf, present, k)
        if proj <= max_suppression:
            if level > 0:
                logger.info(f"Generalisation level {level}: projected suppression "
                            f"{proj*100:.1f}% <= {max_suppression*100:.0f}% guardrail")
            return gdf, level, proj

    # Fully generalised and still over the guardrail — accept the widest.
    gdf = _apply_generalisation(df, present, max_level)
    proj = _projected_suppression(gdf, present, k)
    logger.info(f"Generalisation maxed at level {max_level}: projected suppression "
                f"{proj*100:.1f}% (still above guardrail)")
    return gdf, max_level, proj


# ---------------------------------------------------------------------------
# Prevalence-relative parameters (#11)
# ---------------------------------------------------------------------------

def resolve_params(exp_config: Dict, prevalence: Optional[float],
                   prevalence_relative: bool) -> Dict[str, float]:
    """Resolve k, l, t, epsilon for this run.

    When prevalence_relative is True, t is scaled to the base rate so that the
    per-group outcome-distribution tolerance means the same thing across targets
    of different prevalence:  t_eff = clip(t_frac * prevalence, t_min, t_max).
    k, l, epsilon remain as configured (k/l are counts, epsilon is a fixed
    privacy budget by definition).
    """
    k = int(exp_config.get('k', 15))
    l = int(exp_config.get('l', 2))
    t = float(exp_config.get('t', 0.15))
    epsilon = float(exp_config.get('epsilon', 5.0))

    if prevalence_relative and prevalence is not None and prevalence > 0:
        t_frac = float(exp_config.get('t_frac', 1.0))   # fraction of prevalence
        t_min = float(exp_config.get('t_min', 0.02))
        t_max = float(exp_config.get('t_max', 0.25))
        t = float(np.clip(t_frac * prevalence, t_min, t_max))

    return {'k': k, 'l': l, 't': t, 'epsilon': epsilon}


# ---------------------------------------------------------------------------
# Main entry: apply cumulative anonymisation to a level, with stats
# ---------------------------------------------------------------------------

_PSEUDONYM_LEVELS = {"pseudonym_only", "k_anonymity", "l_diversity", "t_closeness", "differential_privacy"}
_KANON_LEVELS = {"k_anonymity", "l_diversity", "t_closeness", "differential_privacy"}
_LDIV_LEVELS = {"l_diversity", "t_closeness", "differential_privacy"}
_TCLOSE_LEVELS = {"t_closeness", "differential_privacy"}
_DP_LEVELS = {"differential_privacy"}


def apply_anonymisation(df: pd.DataFrame, level: str, quasi_ids: List[str],
                        direct_ids: List[str], target_col: str,
                        params: Dict[str, float],
                        max_suppression: float = 0.40) -> Tuple[pd.DataFrame, GroupStats]:
    """Apply cumulative anonymisation to `level`; return (df_anon, group_stats).

    Generalisation-before-suppression is applied at the k-anonymity step (and
    carried through the l-div / t-close steps, which operate on the generalised
    QIs). Group stats are computed after the k-anon-family suppression.
    """
    if level == "none":
        return df, GroupStats()

    df_anon = df.copy()
    present_qis = [q for q in quasi_ids if q in df_anon.columns]
    rows_before = len(df_anon)
    stats = GroupStats()

    # Step 1: pseudonymise direct IDs
    if level in _PSEUDONYM_LEVELS and direct_ids:
        df_anon = PseudonyminationAnonymiser(direct_ids).anonymise(df_anon)

    # Step 2: generalise QIs, then k-anonymity suppression
    if level in _KANON_LEVELS and present_qis:
        df_anon, gen_level, _ = generalise_until_safe(
            df_anon, present_qis, params['k'], max_suppression=max_suppression
        )
        df_anon = KAnonymityAnonymiser(present_qis).anonymise(df_anon, {'k': params['k']})

    # Step 3: l-diversity (on generalised QIs)
    if level in _LDIV_LEVELS and present_qis:
        df_anon = LDiversityAnonymiser(present_qis, [target_col]).anonymise(
            df_anon, {'l': params['l']})

    # Step 4: t-closeness (prevalence-relative t already resolved in params)
    if level in _TCLOSE_LEVELS and present_qis:
        df_anon = TClosenessAnonymiser(present_qis, target_col).anonymise(
            df_anon, {'t': params['t']})

    # Group stats after the suppression family (before DP, which removes no rows)
    if present_qis and level in _KANON_LEVELS:
        stats = _group_stats(df_anon, present_qis, rows_before)

    # Step 5: differential privacy noise on numeric features
    if level in _DP_LEVELS:
        exclude = set(present_qis) | set(direct_ids) | {target_col}
        df_anon = DifferentialPrivacyAnonymiser(exclude).anonymise(
            df_anon, {'epsilon': params['epsilon']})

    return df_anon, stats
