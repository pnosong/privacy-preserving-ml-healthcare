"""
FL simulation entry point.
Orchestrates data partitioning, local anonymisation, and Flower simulation.
Returns the same metrics dict as ModelTrainer.evaluate().
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, List, Tuple
from datetime import datetime
import sqlite3

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, confusion_matrix,
    precision_score, f1_score, accuracy_score, log_loss
)

import flwr as fl
from flwr.common import NDArrays

from src.privacy.anonymisation_engine import apply_anonymisation, resolve_params
from src.privacy.federated.client import MIMICFLClient

logger = logging.getLogger(__name__)


def _apply_local_anonymisation(
    df: pd.DataFrame,
    anon_level: str,
    quasi_ids: List[str],
    direct_ids: List[str],
    resolved_params: Dict[str, float],
    target_col: str,
) -> pd.DataFrame:
    """
    Apply anonymisation LOCALLY on one partition, using the SAME engine as the
    centralised pipeline (generalise-before-suppress).

    The engine's 't_closeness' level is CUMULATIVE — it runs the full stack
    pseudonym -> k-anonymity -> l-diversity -> t-closeness (not t-closeness
    alone), exactly as in the centralised runs. So:

        fl_none   -> no anonymisation
        fl_tclose -> full cumulative k-anon + l-div + t-close stack (local)
        fl_dp     -> same data-level stack as fl_tclose; the gradient-level DP
                     (Opacus) is added during TRAINING in client.py, not here.

    `resolved_params` (k, l, t, epsilon) is resolved ONCE from the GLOBAL
    training-set prevalence (option 1) and passed in, so `t` is prevalence-
    relative and identical across partitions AND identical to the centralised
    run — making the FL-vs-centralised comparison fair.
    """
    if anon_level == 'fl_none':
        return df.copy()
    return _apply_local_anonymisation_impl(
        df, quasi_ids, direct_ids, resolved_params, target_col
    )


# Deterministic category orderings for QI columns whose generalisation produces
# STRING buckets. A FIXED ordering guarantees the same category -> same integer
# in every partition (FedAvg needs consistent feature encoding across clients).
_RACE_ORDER = ['Asian', 'Black', 'Hispanic', 'Other/Unknown', 'White']


def _encode_generalised_categoricals(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Encode any non-numeric feature columns to int with a deterministic map.

    Generalisation (race -> 5 buckets, etc.) re-introduces string categories
    after the QIs were globally int-encoded. We map them back to integers using
    a fixed ordering (partition-independent), so all clients agree.
    """
    out = df.copy()
    for col in feature_cols:
        if col not in out.columns:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            continue
        vals = out[col].astype(str)
        if col == 'race':
            order = _RACE_ORDER
        else:
            order = sorted(vals.unique())
        mapping = {c: i for i, c in enumerate(order)}
        # Any unseen category -> last index (safe fallback).
        out[col] = vals.map(lambda v: mapping.get(v, len(order))).astype(float)
    return out


def _apply_local_anonymisation_impl(
    df: pd.DataFrame,
    quasi_ids: List[str],
    direct_ids: List[str],
    resolved_params: Dict[str, float],
    target_col: str,
) -> pd.DataFrame:

    # 't_closeness' => pseudonym + k-anon + l-div + t-close (cumulative).
    df_anon, _stats = apply_anonymisation(
        df, 't_closeness', quasi_ids, direct_ids, target_col,
        params=resolved_params,
        max_suppression=resolved_params.get('max_suppression', 0.40),
    )
    return df_anon


def run_federated(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    anon_level: str,
    fl_settings: Dict[str, Any],
    anon_config: Dict[str, Any],
    mlp_config: Dict[str, Any],
    quasi_ids: List[str],
    direct_ids: List[str],
    experiment_id: str,
    db_path: str,
) -> Dict[str, float]:
    """
    Run one FL simulation and return evaluation metrics.

    Args:
        df: full preprocessed DataFrame (before train/test split)
        feature_cols: columns to use as features
        target_col: target column name
        anon_level: 'fl_tclose' or 'fl_dp'
        fl_settings: num_clients, num_rounds, local_epochs, fraction_fit, dp_noise_multiplier
        anon_config: anon_k, anon_l, anon_t, anon_epsilon
        mlp_config: hidden_dims, dropout, lr, batch_size
        quasi_ids: quasi-identifier columns
        direct_ids: direct identifier columns
        experiment_id: for logging round losses to fl_round_logs table
        db_path: path to experiments.db

    Returns:
        metrics dict with keys: auc_roc, sensitivity, specificity, precision,
                                 f1_score, accuracy, loss_score
    """
    num_clients = fl_settings.get('num_clients', 3)
    num_rounds = fl_settings.get('num_rounds', 10)
    local_epochs = fl_settings.get('local_epochs', 5)
    fraction_fit = fl_settings.get('fraction_fit', 1.0)
    use_dp = (anon_level == 'fl_dp')
    dp_max_grad_norm = fl_settings.get('dp_max_grad_norm', 1.0)
    dp_target_epsilon = fl_settings.get('dp_target_epsilon', 5.0)

    logger.info(f"FL simulation: {num_clients} clients, {num_rounds} rounds, "
                f"local_epochs={local_epochs}, dp={use_dp}")

    # --- 1. Hold out global test set (same 20% logic as centralised) ---
    test_size = fl_settings.get('test_size', 0.2)
    random_state = fl_settings.get('random_state', 42)

    X_all = df[feature_cols]
    y_all = df[target_col]

    X_trainval, X_test_global, y_trainval, y_test_global = train_test_split(
        X_all, y_all, test_size=test_size, random_state=random_state, stratify=y_all
    )

    # Resolve anonymisation params ONCE from the GLOBAL training-set prevalence
    # (option 1): t is prevalence-relative and identical across partitions AND
    # identical to the centralised run, so any FL-vs-centralised utility gap is
    # attributable to federation, not to a different privacy parameter.
    global_prevalence = float(y_trainval.mean())
    resolved_params = resolve_params(
        anon_config, global_prevalence, prevalence_relative=True
    )
    resolved_params['max_suppression'] = anon_config.get('max_suppression', 0.40)
    logger.info(f"FL anon params (from global prevalence {global_prevalence:.4f}): "
                f"k={resolved_params['k']} l={resolved_params['l']} "
                f"t={resolved_params['t']:.4f} eps={resolved_params['epsilon']}")

    # Cost-sensitive weight for BCE loss (matches centralised MLP): n_neg/n_pos
    # on the global training set, applied identically in every client.
    n_pos = int((y_trainval == 1).sum())
    n_neg = int((y_trainval == 0).sum())
    pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    # Scale features (MLP needs scaling)
    scaler = StandardScaler()
    X_trainval_sc = scaler.fit_transform(X_trainval)
    X_test_global_sc = scaler.transform(X_test_global)
    y_test_np = y_test_global.values.astype(np.float32)

    # --- 2. Split trainval into N IID partitions ---
    partition_size = len(X_trainval_sc) // num_clients
    partitions_X, partitions_y = [], []

    # Build a DataFrame for anonymisation (needs column names + target)
    trainval_df = pd.DataFrame(X_trainval_sc, columns=feature_cols)
    trainval_df[target_col] = y_trainval.values

    # Re-attach unscaled QI/direct-id columns from original df for anonymisation
    # (anonymisers need original categorical values, not scaled numbers)
    orig_trainval = df.loc[X_trainval.index].reset_index(drop=True)

    np.random.seed(random_state)
    idx = np.random.permutation(len(orig_trainval))

    for i in range(num_clients):
        start = i * partition_size
        end = start + partition_size if i < num_clients - 1 else len(orig_trainval)
        part_idx = idx[start:end]
        part_df = orig_trainval.iloc[part_idx].reset_index(drop=True)

        # Apply local anonymisation on original values (params resolved globally)
        try:
            part_anon = _apply_local_anonymisation(
                part_df, anon_level, quasi_ids, direct_ids, resolved_params, target_col
            )
        except Exception as e:
            logger.warning(f"Client {i} anonymisation warning: {e} — using unanonymised partition")
            part_anon = part_df

        # Generalisation (inside anonymisation) can turn already-encoded QIs back
        # into STRING categories (e.g. race -> 'Other/Unknown'). Re-encode any
        # such columns to numeric with a DETERMINISTIC, partition-independent
        # mapping so every client encodes the same category to the same integer
        # (FedAvg needs consistent feature meaning), then cast to float.
        part_anon = _encode_generalised_categoricals(part_anon, feature_cols)

        X_part = part_anon[feature_cols].values.astype(np.float32)
        y_part = part_anon[target_col].values.astype(np.float32)

        # Scale using global scaler (fitted on full trainval)
        X_part_sc = scaler.transform(X_part) if X_part.shape[0] > 0 else X_part

        partitions_X.append(X_part_sc.astype(np.float32))
        partitions_y.append(y_part)

    logger.info(f"Partition sizes: {[len(p) for p in partitions_X]}")

    # --- 3. Build client function ---
    def client_fn(cid: str) -> fl.client.Client:
        i = int(cid)
        return MIMICFLClient(
            client_id=i,
            X_train=partitions_X[i],
            y_train=partitions_y[i],
            X_test=X_test_global_sc.astype(np.float32),
            y_test=y_test_np,
            mlp_config=mlp_config,
            local_epochs=local_epochs,
            use_dp=use_dp,
            dp_max_grad_norm=dp_max_grad_norm,
            dp_target_epsilon=dp_target_epsilon,
            num_rounds=num_rounds,
            pos_weight=pos_weight,
        ).to_client()

    # --- 4. Track per-round loss ---
    round_losses: List[Tuple[int, float]] = []
    eps_tracker = {'max': 0.0}  # highest per-client cumulative epsilon seen
    final_params_holder = {'params': None}  # last-round aggregated global weights

    def fit_metrics_aggregation_fn(metrics_list):
        # metrics_list: list of (num_examples, metrics_dict) tuples
        total = sum(n for n, _ in metrics_list)
        agg_loss = sum(n * m.get('train_loss', 0.0) for n, m in metrics_list) / total if total > 0 else 0.0
        return {"train_loss": agg_loss}

    # Custom strategy to intercept round metrics
    class _TrackingFedAvg(fl.server.strategy.FedAvg):
        def aggregate_fit(self, server_round, results, failures):
            agg = super().aggregate_fit(server_round, results, failures)
            # agg is (aggregated_parameters, metrics). Persist the aggregated
            # global weights each round so the LAST round's weights are used for
            # final evaluation (FedAvg does not expose them via .parameters).
            agg_params = agg[0] if isinstance(agg, tuple) else agg
            if agg_params is not None:
                final_params_holder['params'] = agg_params
            if results:
                total = sum(r.num_examples for _, r in results)
                weighted_loss = sum(
                    r.num_examples * r.metrics.get('train_loss', 0.0)
                    for _, r in results
                ) / total if total > 0 else 0.0
                round_losses.append((server_round, weighted_loss))
                # Track the per-client epsilon reported this round (DP runs only).
                eps_this = max((r.metrics.get('epsilon', 0.0) for _, r in results), default=0.0)
                eps_tracker['max'] = max(eps_tracker['max'], float(eps_this))
                logger.info(f"  Round {server_round}/{num_rounds}  train_loss={weighted_loss:.4f}")
            return agg

    strategy = _TrackingFedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=0.0,  # skip per-round evaluation for speed
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
    )

    # --- 5. Run simulation ---
    fl.common.logger.configure(identifier="FL", filename=None)
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0},
    )

    # --- 6. Log round losses to DB ---
    _save_round_logs(db_path, experiment_id, round_losses)

    # --- 7. Extract final global weights and evaluate on held-out test set ---
    # history.metrics_distributed or parameters_res not directly accessible;
    # re-extract from the last aggregated parameters via a dummy client
    # use_dp must MATCH the run so the eval net has the same architecture
    # (GroupNorm for DP, BatchNorm otherwise) to load the final global weights.
    dummy_client = MIMICFLClient(
        client_id=0,
        X_train=partitions_X[0],
        y_train=partitions_y[0],
        X_test=X_test_global_sc.astype(np.float32),
        y_test=y_test_np,
        mlp_config=mlp_config,
        local_epochs=1,
        use_dp=use_dp,
        pos_weight=pos_weight,
    )

    # Use the last-round aggregated global weights captured in aggregate_fit.
    # (FedAvg does NOT expose them via a .parameters attribute — relying on that
    # silently evaluated an untrained model.)
    final_params = None
    if final_params_holder['params'] is not None:
        final_params = fl.common.parameters_to_ndarrays(final_params_holder['params'])

    dummy_client._net = dummy_client._build_net(partitions_X[0].shape[1])
    if final_params is not None:
        dummy_client.set_parameters(final_params)
        logger.info(f"Loaded final global weights ({len(final_params)} tensors) for evaluation")
    else:
        logger.error("No aggregated global parameters captured — evaluation will be invalid")

    metrics = _evaluate_global_model(
        dummy_client, X_test_global_sc.astype(np.float32), y_test_np
    )
    # Surface the resolved (prevalence-relative) t and, for DP runs, the true
    # per-client epsilon spent (RDP-accounted, cumulative across rounds).
    metrics['resolved_t'] = float(resolved_params['t'])
    metrics['epsilon_spent'] = float(eps_tracker['max']) if use_dp else None
    return metrics


def _evaluate_global_model(client: MIMICFLClient, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """Evaluate the global model on the held-out test set."""
    import torch

    client._net.eval()
    with torch.no_grad():
        logits = client._net(torch.tensor(X_test)).squeeze(1)
        proba = torch.sigmoid(logits).numpy()

    y_pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        'auc_roc': float(auc),
        'sensitivity': float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'f1_score': float(f1_score(y_test, y_pred, zero_division=0)),
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'loss_score': float(log_loss(y_test, proba)),
    }


def _save_round_logs(db_path: str, experiment_id: str, round_losses: List[Tuple[int, float]]):
    """Insert per-round train_loss into fl_round_logs table."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    ts = datetime.now().isoformat()
    for rnd, loss in round_losses:
        cursor.execute(
            "INSERT INTO fl_round_logs (experiment_id, round, train_loss, timestamp) VALUES (?, ?, ?, ?)",
            (experiment_id, rnd, loss, ts)
        )
    conn.commit()
    conn.close()
    logger.info(f"Saved {len(round_losses)} round logs for {experiment_id}")
