import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return core.validate(core.make_demo_data(6000, 0.03, seed=1))


def test_schema_validation_rejects_missing_column(df):
    with pytest.raises(ValueError):
        core.validate(df.drop(columns=["amt"]))


def test_adults_only():
    raw = core.make_demo_data(500, 0.05)
    raw.loc[:10, "age"] = 15
    assert (core.validate(raw)["age"] >= 18).all()


def test_preprocessor_fits_on_train_only(df):
    tr, te = df.iloc[:4000], df.iloc[4000:]
    prep = core.make_preprocessor()
    a = prep.fit_transform(tr.drop(columns=[core.TARGET]), tr[core.TARGET])
    b = prep.transform(te.drop(columns=[core.TARGET]))
    assert a.shape[1] == b.shape[1]
    assert not np.isnan(b).any()
    assert abs(a[:, 0].mean()) < 1e-6  # scaled amt has zero mean on train


def test_unseen_category_does_not_crash(df):
    prep = core.make_preprocessor().fit(df.drop(columns=[core.TARGET]), df[core.TARGET])
    new = df.drop(columns=[core.TARGET]).head(5).copy()
    new["merchant"], new["Region"] = "NEW_MERCHANT", "Atlantis"
    assert prep.transform(new).shape[0] == 5


def test_augmentation_touches_train_only_and_hits_ratio(df):
    tr = df.iloc[:4000]
    out = core.augment_train(tr, "jitter", target_ratio=0.4)
    assert abs(out[core.TARGET].mean() - 0.4) < 0.01
    assert len(out) > len(tr)
    assert core.augment_train(tr, "none") is tr


def test_experiment_test_set_is_real_only(df):
    exp = core.run_experiment(df, "jitter", ["Logistic Regression", "XGBoost"])
    assert sum(exp["test_counts"].values()) == int(len(df) * 0.3)
    assert exp["test_counts"][1] == pytest.approx(df[core.TARGET].sum() * 0.3, abs=2)
    assert set(exp["results"]["Model"]) == {"Logistic Regression", "XGBoost"}


def test_augmentation_improves_recall_on_demo(df):
    base = core.run_experiment(df, "none", ["Logistic Regression"])["results"]
    aug = core.run_experiment(df, "jitter", ["Logistic Regression"])["results"]
    assert aug["Fraud Recall"].iloc[0] >= base["Fraud Recall"].iloc[0]


def test_score_single_transaction(df):
    exp = core.run_experiment(df, "jitter", ["XGBoost"])
    rec = df.drop(columns=[core.TARGET]).iloc[0].to_dict()
    p = core.score_transaction(exp["models"]["XGBoost"], rec)
    assert 0.0 <= p <= 1.0
