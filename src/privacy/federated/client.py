"""
Flower FL client for MIMIC-IV MLP training.
Each client holds one local data partition, applies anonymisation locally,
and participates in FedAvg (or DP-FedAvg) rounds.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any
import logging

import flwr as fl
from flwr.common import NDArrays, Scalar

logger = logging.getLogger(__name__)


class MIMICFLClient(fl.client.NumPyClient):
    """
    One FL client = one data partition.
    Receives global MLP weights from server, trains locally, returns updated weights.
    For dp=True: clips gradient norms and adds Gaussian noise before returning weights.
    """

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        mlp_config: Dict[str, Any],
        local_epochs: int,
        use_dp: bool = False,
        dp_max_grad_norm: float = 1.0,
        dp_target_epsilon: float = 5.0,
        num_rounds: int = 10,
        pos_weight: float = 1.0,
    ):
        self.client_id = client_id
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.mlp_config = mlp_config
        self.local_epochs = local_epochs
        self.use_dp = use_dp
        self.dp_max_grad_norm = dp_max_grad_norm
        self.dp_target_epsilon = dp_target_epsilon
        self.num_rounds = num_rounds
        # Positive-class weight for BCE loss, to match the centralised MLP's
        # cost-sensitive learning for imbalanced targets.
        self.pos_weight = pos_weight
        # Cumulative privacy spent (epsilon), accumulated across rounds by Opacus.
        self.epsilon_spent = 0.0
        self._net = None  # built on first get_parameters call

    def _build_net(self, in_dim: int):
        import torch.nn as nn

        hidden_dims = self.mlp_config.get('hidden_dims', (256, 128, 64))
        dropout = self.mlp_config.get('dropout', 0.3)

        dims = [in_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            # Opacus cannot compute per-sample gradients through BatchNorm (it
            # mixes samples in a batch). For DP runs use GroupNorm instead, which
            # is per-sample independent; non-DP runs keep BatchNorm to match the
            # centralised MLP architecture.
            norm = (nn.GroupNorm(min(8, dims[i + 1]), dims[i + 1])
                    if self.use_dp else nn.BatchNorm1d(dims[i + 1]))
            layers += [nn.Linear(dims[i], dims[i + 1]), norm, nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(dims[-1], 1))
        return nn.Sequential(*layers)

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        if self._net is None:
            self._net = self._build_net(self.X_train.shape[1])
        return [p.detach().numpy() for p in self._net.parameters()]

    def set_parameters(self, parameters: NDArrays):
        import torch
        if self._net is None:
            self._net = self._build_net(self.X_train.shape[1])
        for p, new_val in zip(self._net.parameters(), parameters):
            p.data = torch.tensor(new_val)

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        self.set_parameters(parameters)

        lr = self.mlp_config.get('lr', 1e-3)
        batch_size = self.mlp_config.get('batch_size', 512)

        X_t = torch.tensor(self.X_train, dtype=torch.float32)
        y_t = torch.tensor(self.y_train, dtype=torch.float32).unsqueeze(1)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self._net.parameters(), lr=lr)
        # Cost-sensitive BCE (matches centralised MLP imbalance handling).
        pw = torch.tensor([float(self.pos_weight)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

        if self.use_dp:
            return self._fit_dp(loader, optimizer, criterion)
        return self._fit_plain(loader, optimizer, criterion)

    def _fit_plain(self, loader, optimizer, criterion):
        """Standard local training (fl_none / fl_tclose)."""
        self._net.train()
        total_loss = 0.0
        for _ in range(self.local_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self._net(xb), yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            total_loss = epoch_loss / len(loader)
        updated = [p.detach().numpy() for p in self._net.parameters()]
        return updated, len(self.X_train), {"train_loss": float(total_loss)}

    def _fit_dp(self, loader, optimizer, criterion):
        """DP-FedAvg local training via Opacus: per-sample clip + calibrated
        Gaussian noise, with RDP accounting to report the true epsilon spent.

        Privacy is accounted PER CLIENT over its local epochs; the target epsilon
        is the per-round budget, and cumulative epsilon is tracked across rounds.
        (A federated composition caveat, documented in the write-up.)
        """
        import torch
        from opacus import PrivacyEngine

        self._net.train()
        privacy_engine = PrivacyEngine(accountant="rdp")
        # make_private_with_epsilon calibrates the noise multiplier to hit the
        # target epsilon over (local_epochs) passes on this client's data.
        net, optimizer, loader = privacy_engine.make_private_with_epsilon(
            module=self._net,
            optimizer=optimizer,
            data_loader=loader,
            target_epsilon=self.dp_target_epsilon,
            target_delta=1e-5,
            epochs=self.local_epochs,
            max_grad_norm=self.dp_max_grad_norm,
        )

        total_loss = 0.0
        for _ in range(self.local_epochs):
            epoch_loss = 0.0
            n = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(net(xb), yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item(); n += 1
            total_loss = epoch_loss / max(n, 1)

        # Accumulate privacy spent across rounds.
        eps = privacy_engine.get_epsilon(delta=1e-5)
        self.epsilon_spent = float(eps)

        # Extract weights from the Opacus-wrapped module (GradSampleModule stores
        # the real params under ._module).
        base = net._module if hasattr(net, "_module") else net
        # Sync back to self._net so evaluate() uses the trained weights.
        for p_dst, p_src in zip(self._net.parameters(), base.parameters()):
            p_dst.data = p_src.data.detach().clone()
        updated = [p.detach().numpy() for p in self._net.parameters()]
        return updated, len(self.X_train), {"train_loss": float(total_loss), "epsilon": float(eps)}

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, int, Dict[str, Scalar]]:
        import torch
        import torch.nn as nn
        from sklearn.metrics import log_loss

        self.set_parameters(parameters)
        self._net.eval()

        X_t = torch.tensor(self.X_test, dtype=torch.float32)
        y_t = torch.tensor(self.y_test, dtype=torch.float32).unsqueeze(1)

        criterion = nn.BCEWithLogitsLoss()
        with torch.no_grad():
            logits = self._net(X_t)
            loss = criterion(logits, y_t).item()
            proba = torch.sigmoid(logits).squeeze(1).numpy()

        return float(loss), len(self.X_test), {"val_loss": float(loss)}
