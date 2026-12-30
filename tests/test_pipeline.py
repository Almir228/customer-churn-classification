"""Tests for churn dataset generation, feature engineering, and CV model performance."""

from __future__ import annotations

import pytest
from src.generate_dataset import generate_churn_dataset
from src.train_evaluate import engineer_features, evaluate_models


@pytest.fixture(scope="module")
def churn_eval(tmp_path_factory):
    path = tmp_path_factory.mktemp("churn") / "customers_churn.csv"
    df = generate_churn_dataset(output_path=path, n_samples=4000, seed=42)
    return df, evaluate_models(df)


def test_engineered_features_present(churn_eval):
    df, _ = churn_eval
    feat = engineer_features(df)
    for col in ("orders_drop_ratio", "tickets_per_order", "revenue_last_90d", "is_inactive_45d"):
        assert col in feat.columns
        assert feat[col].notna().all()


def test_model_quality_and_ranking(churn_eval):
    _, out = churn_eval
    lr = out["metrics"]["LogisticRegression"]
    dt = out["metrics"]["DecisionTree"]
    assert lr["cv_roc_auc_mean"] > 0.80
    assert dt["cv_roc_auc_mean"] > 0.72
    assert lr["oof_f1_opt"] > 0.55
    assert lr["cv_roc_auc_mean"] > dt["cv_roc_auc_mean"]


def test_top_churn_drivers_interpretable(churn_eval):
    _, out = churn_eval
    top5 = set(out["lr_importance"].head(5)["feature"])
    assert len(top5 & {"days_since_last_order", "support_tickets_90d", "app_sessions_30d", "orders_drop_ratio"}) >= 2
