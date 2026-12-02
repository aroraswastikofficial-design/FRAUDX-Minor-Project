"""FRAUDX Lite: credit card fraud detection with synthetic-fraud augmentation.

Everything the app needs lives here: demo data, one leakage-free preprocessing
pipeline, training-set augmentation, model training and evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
TIME_COL, TARGET, CARD_COL = "trans_date_trans_time", "is_fraud", "cc_num"
REQUIRED = [TIME_COL, CARD_COL, "merchant", "category", "amt", "gender", "state",
            "city_pop", "Region", "job_category", "age", TARGET]

NUM_COLS = ["amt", "city_pop", "age", "hour"]
CAT_COLS = ["category", "merchant", "state", "Region", "job_category",
            "day_period", "month", "day_name"]
READY_COLS = ["gender", "is_weekend"]

STATE_REGION = {"CA": "West", "WA": "West", "TX": "South", "FL": "South",
                "NY": "Northeast", "PA": "Northeast", "IL": "Midwest",
                "OH": "Midwest", "GA": "South", "MI": "Midwest"}
CATEGORIES = ["grocery_pos", "gas_transport", "shopping_net", "shopping_pos",
              "misc_net", "entertainment", "food_dining", "travel",
              "health_fitness", "home"]
JOBS = ["Healthcare", "Education", "Legal", "Engineering", "Finance",
        "Arts", "Trades", "Public service"]


# ----------------------------------------------------------------- demo data
def make_demo_data(n: int = 20000, fraud_rate: float = 0.02, seed: int = SEED) -> pd.DataFrame:
    """Simulated transactions with the same schema as the project dataset."""
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < fraud_rate
    nf = int(fraud.sum())

    cat_w_legit = np.ones(len(CATEGORIES)) / len(CATEGORIES)
    cat_w_fraud = np.array([.18, .14, .22, .06, .22, .03, .03, .05, .03, .04])
    category = np.where(
        fraud,
        rng.choice(CATEGORIES, n, p=cat_w_fraud / cat_w_fraud.sum()),
        rng.choice(CATEGORIES, n, p=cat_w_legit))

    amt = np.where(fraud, rng.lognormal(5.6, 0.6, n), rng.lognormal(3.5, 0.9, n)).round(2)

    day = rng.integers(0, 365, n)
    legit_hour = np.clip(rng.normal(14, 4.5, n), 0, 23).astype(int)
    night = rng.random(n) < 0.7
    fraud_hour = np.where(night, rng.choice([22, 23, 0, 1, 2, 3], n), rng.integers(0, 24, n))
    hour = np.where(fraud, fraud_hour, legit_hour)
    ts = (pd.Timestamp("2019-01-01") + pd.to_timedelta(day, unit="D")
          + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(rng.integers(0, 60, n), unit="m"))

    states = rng.choice(list(STATE_REGION), n)
    return pd.DataFrame({
        TIME_COL: ts,
        CARD_COL: rng.integers(4_000_000_000, 4_000_000_300, n),
        "merchant": [f"fraud_Merchant_{k}" for k in rng.integers(0, 150, n)],
        "category": category,
        "amt": amt,
        "gender": rng.integers(0, 2, n),
        "state": states,
        "city_pop": rng.lognormal(10, 1.2, n).astype(int),
        "Region": [STATE_REGION[s] for s in states],
        "job_category": rng.choice(JOBS, n),
        "age": np.clip(np.where(fraud, rng.normal(52, 18, n), rng.normal(45, 15, n)), 18, 90).astype(int),
        TARGET: fraud.astype(int),
    })


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check the schema, keep adults only and return a clean copy."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[TARGET].nunique() < 2:
        raise ValueError("The is_fraud column must contain both classes (0 and 1).")
    out = df[df["age"] >= 18].copy()
    out[TIME_COL] = pd.to_datetime(out[TIME_COL])
    return out.reset_index(drop=True)


# ------------------------------------------------------------- preprocessing
def _day_period(h: int) -> str:
    return "Night" if h < 6 else "Morning" if h < 12 else "Afternoon" if h < 18 else "Evening"


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    ts = pd.to_datetime(X[TIME_COL])
    X["hour"] = ts.dt.hour
    X["month"] = ts.dt.month_name()
    X["day_name"] = ts.dt.day_name()
    X["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)
    X["day_period"] = X["hour"].map(_day_period)
    return X


def make_preprocessor() -> Pipeline:
    """One pipeline: feature building + scaling + one-hot. Fitted on train only."""
    cols = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                              sparse_output=False), CAT_COLS),
        ("ready", "passthrough", READY_COLS),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)), ("columns", cols)])


# -------------------------------------------------------------- augmentation
def augment_train(train: pd.DataFrame, method: str = "jitter", target_ratio: float = 0.4,
                  seed: int = SEED, ctgan_epochs: int = 50) -> pd.DataFrame:
    """Add synthetic fraud rows to the TRAINING part only.

    method: 'none' | 'jitter' (fast, no extra libraries) | 'ctgan' (needs `sdv`).
    target_ratio: desired fraud share after augmentation (0.4 = 40 %).
    """
    if method == "none":
        return train
    rng = np.random.default_rng(seed)
    fr, lg = train[train[TARGET] == 1], train[train[TARGET] == 0]
    need = int(target_ratio / (1 - target_ratio) * len(lg)) - len(fr)
    if need <= 0 or len(fr) < 5:
        return train

    if method == "ctgan":
        try:
            from sdv.metadata import SingleTableMetadata
            from sdv.single_table import CTGANSynthesizer
        except ImportError as e:  # pragma: no cover
            raise ImportError("CTGAN needs the optional package: pip install sdv") from e
        data = fr.drop(columns=[CARD_COL, TARGET]).reset_index(drop=True)
        meta = SingleTableMetadata()
        meta.detect_from_dataframe(data)
        for c in ["merchant", "category", "state", "Region", "job_category", "gender"]:
            meta.update_column(c, sdtype="categorical")
        synth = CTGANSynthesizer(meta, epochs=ctgan_epochs, batch_size=100, embedding_dim=128)
        synth.fit(data)
        syn = synth.sample(need)
        syn[CARD_COL] = rng.choice(fr[CARD_COL].to_numpy(), need)
        syn[TARGET] = 1
    elif method == "jitter":
        syn = fr.sample(need, replace=True, random_state=seed).reset_index(drop=True)
        syn["amt"] = (syn["amt"] * np.exp(rng.normal(0, 0.15, need))).round(2)
        syn["city_pop"] = (syn["city_pop"] * np.exp(rng.normal(0, 0.10, need))).astype(int)
        syn["age"] = np.clip(syn["age"] + rng.integers(-2, 3, need), 18, None)
        syn[TIME_COL] = pd.to_datetime(syn[TIME_COL]) + pd.to_timedelta(
            rng.normal(0, 90, need), unit="m")
        for c in ["merchant", "category"]:  # occasionally borrow another fraud row's value
            swap = rng.random(need) < 0.10
            syn.loc[swap, c] = rng.choice(fr[c].to_numpy(), int(swap.sum()))
    else:
        raise ValueError(f"Unknown augmentation method: {method}")

    out = pd.concat([train, syn[train.columns]], ignore_index=True)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


# ------------------------------------------------------------------- models
def build_model(name: str):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=SEED)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                             eval_metric="logloss", n_jobs=-1, random_state=SEED)
    if name == "Neural Network":
        return MLPClassifier(hidden_layer_sizes=(128, 64, 32), early_stopping=True,
                             max_iter=60, random_state=SEED)
    raise ValueError(name)


MODEL_NAMES = ["Logistic Regression", "XGBoost", "Neural Network"]


def metrics_row(name, y_true, y_pred, y_score) -> dict:
    return {
        "Model": name,
        "Fraud Precision": precision_score(y_true, y_pred, zero_division=0),
        "Fraud Recall": recall_score(y_true, y_pred, zero_division=0),
        "Fraud F1": f1_score(y_true, y_pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "ROC AUC": roc_auc_score(y_true, y_score),
        "PR AUC": average_precision_score(y_true, y_score),
    }


def run_experiment(df: pd.DataFrame, augmentation: str = "none", models=None,
                   test_size: float = 0.3, target_ratio: float = 0.4, seed: int = SEED,
                   ctgan_epochs: int = 50) -> dict:
    """Split first, augment the training part only, test on real rows only."""
    models = models or MODEL_NAMES
    train, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    n_before = train[TARGET].value_counts().to_dict()
    train = augment_train(train, augmentation, target_ratio, seed, ctgan_epochs)
    n_after = train[TARGET].value_counts().to_dict()

    Xtr, ytr = train.drop(columns=[TARGET]), train[TARGET]
    Xte, yte = test.drop(columns=[TARGET]), test[TARGET]

    rows, confs, rocs, fitted = [], {}, {}, {}
    for name in models:
        pipe = Pipeline([("prep", make_preprocessor()), ("model", build_model(name))])
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append(metrics_row(name, yte, pred, proba))
        confs[name] = confusion_matrix(yte, pred, labels=[0, 1])
        fpr, tpr, _ = roc_curve(yte, proba)
        rocs[name] = (fpr, tpr)
        fitted[name] = pipe

    return {"results": pd.DataFrame(rows), "confusion": confs, "roc": rocs, "models": fitted,
            "train_counts_before": n_before, "train_counts_after": n_after,
            "test_counts": yte.value_counts().to_dict()}


def score_transaction(pipe: Pipeline, record: dict) -> float:
    """Fraud probability of one raw transaction (dict with the raw columns)."""
    row = pd.DataFrame([record])
    return float(pipe.predict_proba(row)[:, 1][0])
