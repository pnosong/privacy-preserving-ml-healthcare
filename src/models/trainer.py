"""
Model trainer and evaluator
Supports: xgboost, logistic_regression, random_forest, mlp, tabnet
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, confusion_matrix,
    precision_score, f1_score, accuracy_score, log_loss
)
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, Any, Optional
import logging

logger = logging.getLogger(__name__)

# Models that need feature scaling
_NEEDS_SCALING = {'logistic_regression', 'mlp', 'tabnet'}


class ModelTrainer:
    """Train and evaluate models"""

    def __init__(self, model_name: str, model_config: Dict[str, Any],
                 balance_classes: bool = True):
        self.model_name = model_name
        self.model_config = model_config
        # Cost-sensitive learning for imbalanced targets. Applied identically
        # across all anonymisation levels so it is never a confounder, and it
        # touches only the loss weighting (not the data) so it stays orthogonal
        # to the anonymisation pipeline (unlike resampling / SMOTE).
        self.balance_classes = balance_classes
        self.class_weight_applied = "none"
        self.model = None
        self.scaler: Optional[StandardScaler] = None
        self._build_model()

    def _build_model(self):
        cfg = dict(self.model_config)  # copy so we can inject weighting safely

        if self.model_name == 'xgboost':
            from xgboost import XGBClassifier
            # scale_pos_weight is data-dependent -> set later in train().
            self.model = XGBClassifier(**cfg)

        elif self.model_name == 'logistic_regression':
            from sklearn.linear_model import LogisticRegression
            if self.balance_classes:
                cfg.setdefault('class_weight', 'balanced')
                self.class_weight_applied = "balanced"
            self.model = LogisticRegression(**cfg)

        elif self.model_name == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier
            if self.balance_classes:
                cfg.setdefault('class_weight', 'balanced')
                self.class_weight_applied = "balanced"
            self.model = RandomForestClassifier(**cfg)

        elif self.model_name == 'mlp':
            self.model = _MLPClassifierWrapper(**cfg)

        elif self.model_name == 'tabnet':
            self.model = _TabNetWrapper(**cfg)

        else:
            raise ValueError(f"Unknown model: {self.model_name}")

    def train(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2,
              random_state: int = 42) -> Tuple[Any, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Train model and return train/test split."""
        logger.info(f"Splitting data: train {100-test_size*100:.0f}%, test {test_size*100:.0f}%")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        if self.model_name in _NEEDS_SCALING:
            self.scaler = StandardScaler()
            X_train = pd.DataFrame(
                self.scaler.fit_transform(X_train),
                columns=X_train.columns, index=X_train.index
            )
            X_test = pd.DataFrame(
                self.scaler.transform(X_test),
                columns=X_test.columns, index=X_test.index
            )

        # Data-dependent class weighting computed on the TRAIN split only.
        # ratio = n_negative / n_positive  (>1 when positives are the minority).
        if self.balance_classes:
            n_pos = int((y_train == 1).sum())
            n_neg = int((y_train == 0).sum())
            pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

            if self.model_name == 'xgboost':
                self.model.set_params(scale_pos_weight=pos_weight)
                self.class_weight_applied = f"scale_pos_weight={pos_weight:.2f}"
            elif self.model_name == 'mlp':
                self.model.pos_weight = pos_weight
                self.class_weight_applied = f"pos_weight={pos_weight:.2f}"

        logger.info(f"Training {self.model_name}... (class_weight={self.class_weight_applied})")
        self.model.fit(X_train, y_train)
        logger.info("Training complete")

        return self.model, X_train, X_test, y_train, y_test

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Evaluate model on test set."""
        logger.info("Evaluating model...")

        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]

        auc_roc = roc_auc_score(y_test, y_pred_proba)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        precision = precision_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        accuracy = accuracy_score(y_test, y_pred)
        loss = log_loss(y_test, y_pred_proba)

        metrics = {
            'auc_roc': auc_roc,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision,
            'f1_score': f1,
            'accuracy': accuracy,
            'loss_score': loss,
        }

        logger.info("Results:")
        logger.info(f"  AUC-ROC:     {auc_roc:.4f}")
        logger.info(f"  Sensitivity: {sensitivity:.4f}")
        logger.info(f"  Specificity: {specificity:.4f}")
        logger.info(f"  Precision:   {precision:.4f}")
        logger.info(f"  F1-Score:    {f1:.4f}")
        logger.info(f"  Accuracy:    {accuracy:.4f}")
        logger.info(f"  Log-Loss:    {loss:.4f}")

        return metrics

    def print_summary(self, metrics: Dict[str, float]):
        print("\n" + "=" * 60)
        print(f"MODEL: {self.model_name.upper()}")
        print("=" * 60)
        print(f"AUC-ROC:     {metrics['auc_roc']:.4f}")
        print(f"Sensitivity: {metrics['sensitivity']:.4f}  (catch rate for readmitted patients)")
        print(f"Specificity: {metrics['specificity']:.4f}  (catch rate for non-readmitted)")
        print(f"Precision:   {metrics['precision']:.4f}")
        print(f"F1-Score:    {metrics['f1_score']:.4f}")
        print(f"Accuracy:    {metrics['accuracy']:.4f}")
        print(f"Log-Loss:    {metrics['loss_score']:.4f}")
        print("=" * 60)


# ---------------------------------------------------------------------------
# MLP wrapper (PyTorch) — sklearn-compatible interface
# ---------------------------------------------------------------------------

class _MLPClassifierWrapper:
    """
    3-layer MLP with BatchNorm + Dropout trained with BCEWithLogitsLoss.
    Exposes fit / predict / predict_proba to match sklearn API.
    """

    def __init__(self, hidden_dims=(256, 128, 64), dropout=0.3,
                 lr=1e-3, epochs=50, batch_size=512, random_state=42,
                 pos_weight=1.0):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        # Positive-class weight for BCE loss (n_neg/n_pos); set by ModelTrainer.
        self.pos_weight = pos_weight
        self._net = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_np = X.values.astype(np.float32)
        y_np = y.values.astype(np.float32)

        in_dim = X_np.shape[1]
        dims = [in_dim] + list(self.hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers += [
                nn.Linear(dims[i], dims[i + 1]),
                nn.BatchNorm1d(dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            ]
        layers.append(nn.Linear(dims[-1], 1))
        self._net = nn.Sequential(*layers)

        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        # Weight the positive class in the loss (cost-sensitive learning) so the
        # minority (positive) class is not ignored for low-prevalence targets.
        pw = torch.tensor([float(self.pos_weight)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

        dataset = TensorDataset(
            torch.tensor(X_np), torch.tensor(y_np).unsqueeze(1)
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._net.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self._net(xb), yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                logger.info(f"  MLP epoch {epoch+1}/{self.epochs}  loss={epoch_loss/len(loader):.4f}")

        self._net.eval()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        import torch
        self._net.eval()
        with torch.no_grad():
            logits = self._net(torch.tensor(X.values.astype(np.float32))).squeeze(1)
            proba = torch.sigmoid(logits).numpy()
        return np.column_stack([1 - proba, proba])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# TabNet wrapper — thin adapter around pytorch-tabnet
# ---------------------------------------------------------------------------

class _TabNetWrapper:
    """
    Wraps TabNetClassifier (pytorch-tabnet) with sklearn-compatible interface.
    """

    def __init__(self, n_d=32, n_a=32, n_steps=3, gamma=1.3,
                 n_independent=2, n_shared=2,
                 momentum=0.02, epsilon=1e-15,
                 max_epochs=100, patience=15, batch_size=1024,
                 virtual_batch_size=128, random_state=42):
        self.params = dict(
            n_d=n_d, n_a=n_a, n_steps=n_steps, gamma=gamma,
            n_independent=n_independent, n_shared=n_shared,
            momentum=momentum, epsilon=epsilon,
            seed=random_state,
            verbose=0,
        )
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.virtual_batch_size = virtual_batch_size
        self._clf = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        from pytorch_tabnet.tab_model import TabNetClassifier

        self._clf = TabNetClassifier(**self.params)
        self._clf.fit(
            X.values.astype(np.float32),
            y.values.astype(int),
            max_epochs=self.max_epochs,
            patience=self.patience,
            batch_size=self.batch_size,
            virtual_batch_size=self.virtual_batch_size,
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._clf.predict_proba(X.values.astype(np.float32))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._clf.predict(X.values.astype(np.float32))
