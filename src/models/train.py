"""XGBoost match outcome model — training and evaluation."""

import os

import joblib
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

from ..features.builder import MODEL_FEATURES

DEFAULT_MODEL_PATH = "models/xgb_atp.joblib"

XGB_PARAMS = dict(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    gamma=1.0,
    reg_lambda=2.0,
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1,
)


def train_model(
    df: pd.DataFrame,
    model_path: str = DEFAULT_MODEL_PATH,
    complete_only: bool = True,
) -> xgb.XGBClassifier:
    """Train an XGBoost binary classifier on symmetrised match data."""
    if complete_only and "is_complete" in df.columns:
        df = df[df["is_complete"]]

    df = df.dropna(subset=MODEL_FEATURES)
    X, y = df[MODEL_FEATURES], df["target"]

    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X, y, verbose=False)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}  ({len(df):,} training samples)")
    return model


def evaluate(model: xgb.XGBClassifier, df: pd.DataFrame) -> dict:
    """Return accuracy, log-loss and Brier score on df."""
    df = df.dropna(subset=MODEL_FEATURES)
    X, y = df[MODEL_FEATURES], df["target"]
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "n": len(y),
        "accuracy": accuracy_score(y, preds),
        "log_loss": log_loss(y, probs),
        "brier_score": brier_score_loss(y, probs),
    }
