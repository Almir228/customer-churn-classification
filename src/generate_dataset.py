"""Generate synthetic customer behavior dataset for churn classification."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "customers_churn.csv"


def generate_churn_dataset(output_path: Path = DATA_PATH, n_samples: int = 8000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tenure_months = rng.integers(1, 48, size=n_samples)
    segment = rng.choice(["standard", "loyalty", "premium"], size=n_samples, p=[0.52, 0.33, 0.15])
    region_tier = rng.choice(["tier1", "tier2", "tier3"], size=n_samples, p=[0.45, 0.35, 0.20])
    has_loyalty_card = (segment != "standard").astype(int)

    orders_prev_90d = rng.poisson(lam=np.where(segment == "premium", 6.5, np.where(segment == "loyalty", 4.2, 2.6)))
    activity_shock = rng.normal(loc=0.0, scale=0.45, size=n_samples)
    orders_last_90d = np.maximum(0, np.round(orders_prev_90d * np.exp(activity_shock)).astype(int))

    days_since_last_order = np.where(
        orders_last_90d == 0,
        rng.integers(55, 130, size=n_samples),
        np.clip(rng.exponential(scale=22, size=n_samples).astype(int), 1, 90),
    )

    avg_order_value = np.round(
        rng.lognormal(mean=np.where(segment == "premium", 8.8, 8.0), sigma=0.42, size=n_samples),
        -1,
    )
    support_tickets_90d = rng.poisson(lam=0.55, size=n_samples)
    payment_failures_90d = rng.poisson(lam=0.22, size=n_samples)
    app_sessions_30d = np.maximum(
        0,
        np.round(
            rng.gamma(shape=2.2, scale=4.5, size=n_samples)
            - 0.08 * days_since_last_order
            + 1.5 * has_loyalty_card
        ).astype(int),
    )
    email_open_rate = np.round(np.clip(rng.beta(2.2, 4.5, size=n_samples), 0.0, 1.0), 3)

    # Underlying churn probability driven by interpretable business signals
    orders_drop = (orders_prev_90d - orders_last_90d) / np.maximum(orders_prev_90d, 1)
    logit = (
        -0.95
        + 0.042 * (days_since_last_order - 25)
        + 0.78 * support_tickets_90d
        + 0.72 * payment_failures_90d
        + 1.15 * orders_drop
        - 0.095 * app_sessions_30d
        - 0.025 * tenure_months
        - 0.55 * has_loyalty_card
        - 0.80 * email_open_rate
        + rng.normal(0, 0.55, size=n_samples)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_samples) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CL{i:06d}" for i in range(1, n_samples + 1)],
            "tenure_months": tenure_months,
            "segment": segment,
            "region_tier": region_tier,
            "has_loyalty_card": has_loyalty_card,
            "orders_prev_90d": orders_prev_90d,
            "orders_last_90d": orders_last_90d,
            "days_since_last_order": days_since_last_order,
            "avg_order_value": avg_order_value,
            "support_tickets_90d": support_tickets_90d,
            "payment_failures_90d": payment_failures_90d,
            "app_sessions_30d": app_sessions_30d,
            "email_open_rate": email_open_rate,
            "churn": churn,
        }
    )

    # Introduce small realistic missingness (~2%) in email_open_rate and avg_order_value
    for col in ("email_open_rate", "avg_order_value"):
        miss_idx = rng.choice(n_samples, size=int(n_samples * 0.02), replace=False)
        df.loc[miss_idx, col] = np.nan

    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    data = generate_churn_dataset()
    print(f"Generated {len(data)} rows, churn rate = {data['churn'].mean():.2%}")
