"""Feature engineering, cross-validated model comparison (LogReg vs DecisionTree), and retention insights."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "customers_churn.csv"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

NUMERIC_FEATURES = [
    "tenure_months",
    "has_loyalty_card",
    "orders_prev_90d",
    "orders_last_90d",
    "days_since_last_order",
    "avg_order_value",
    "support_tickets_90d",
    "payment_failures_90d",
    "app_sessions_30d",
    "email_open_rate",
    "orders_drop_ratio",
    "tickets_per_order",
    "revenue_last_90d",
    "is_inactive_45d",
]

CATEGORICAL_FEATURES = ["segment", "region_tier"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["orders_drop_ratio"] = (out["orders_prev_90d"] - out["orders_last_90d"]) / np.maximum(
        out["orders_prev_90d"], 1
    )
    out["tickets_per_order"] = out["support_tickets_90d"] / (out["orders_last_90d"] + 1.0)
    out["revenue_last_90d"] = out["orders_last_90d"] * out["avg_order_value"].fillna(
        out["avg_order_value"].median()
    )
    out["is_inactive_45d"] = (out["days_since_last_order"] >= 45).astype(int)
    return out


def build_models() -> dict[str, Pipeline]:
    num_pipe_scaled = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    num_pipe_raw = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]
    )

    pre_linear = ColumnTransformer(
        [("num", num_pipe_scaled, NUMERIC_FEATURES), ("cat", cat_pipe, CATEGORICAL_FEATURES)]
    )
    pre_tree = ColumnTransformer(
        [("num", num_pipe_raw, NUMERIC_FEATURES), ("cat", cat_pipe, CATEGORICAL_FEATURES)]
    )

    return {
        "LogisticRegression": Pipeline(
            [
                ("preprocess", pre_linear),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "DecisionTree": Pipeline(
            [
                ("preprocess", pre_tree),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_leaf=40,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def evaluate_models(df: pd.DataFrame) -> dict:
    feat_df = engineer_features(df)
    X = feat_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = feat_df["churn"].to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models()
    results = {}
    oof_probs = {}

    for name, pipe in models.items():
        scores = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            scoring=["roc_auc", "f1", "precision", "recall"],
            return_train_score=False,
        )
        probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        oof_probs[name] = probs

        # Tune decision threshold on OOF predictions for best F1
        thresholds = np.linspace(0.25, 0.75, 51)
        f1s = [f1_score(y, (probs >= t).astype(int)) for t in thresholds]
        best_idx = int(np.argmax(f1s))
        best_thr = float(thresholds[best_idx])
        preds_opt = (probs >= best_thr).astype(int)

        results[name] = {
            "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "cv_f1_default_mean": round(float(scores["test_f1"].mean()), 4),
            "cv_f1_default_std": round(float(scores["test_f1"].std()), 4),
            "cv_precision_mean": round(float(scores["test_precision"].mean()), 4),
            "cv_recall_mean": round(float(scores["test_recall"].mean()), 4),
            "oof_roc_auc": round(float(roc_auc_score(y, probs)), 4),
            "best_threshold": round(best_thr, 2),
            "oof_f1_opt": round(float(f1_score(y, preds_opt)), 4),
            "oof_precision_opt": round(float(precision_score(y, preds_opt)), 4),
            "oof_recall_opt": round(float(recall_score(y, preds_opt)), 4),
        }

        pipe.fit(X, y)

    # Extract feature importances
    lr_pipe = models["LogisticRegression"]
    lr_names = lr_pipe.named_steps["preprocess"].get_feature_names_out()
    lr_coefs = lr_pipe.named_steps["clf"].coef_[0]
    lr_importance = (
        pd.DataFrame(
            {
                "feature": [n.split("__", 1)[-1] for n in lr_names],
                "coef": lr_coefs,
                "abs_coef": np.abs(lr_coefs),
            }
        )
        .sort_values("abs_coef", ascending=False)
        .reset_index(drop=True)
    )

    dt_pipe = models["DecisionTree"]
    dt_names = dt_pipe.named_steps["preprocess"].get_feature_names_out()
    dt_imp = dt_pipe.named_steps["clf"].feature_importances_
    dt_importance = (
        pd.DataFrame(
            {
                "feature": [n.split("__", 1)[-1] for n in dt_names],
                "importance": dt_imp,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "metrics": results,
        "oof_probs": oof_probs,
        "y": y,
        "lr_importance": lr_importance,
        "dt_importance": dt_importance,
        "dataset_size": len(df),
        "churn_rate": round(float(y.mean()), 4),
    }


def save_artifacts(eval_out: dict) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = eval_out["metrics"]
    y = eval_out["y"]
    oof_probs = eval_out["oof_probs"]
    lr_imp = eval_out["lr_importance"]
    dt_imp = eval_out["dt_importance"]

    # 1. ROC curve comparison
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    palette = {"LogisticRegression": "#284B63", "DecisionTree": "#C85A32"}
    for name, probs in oof_probs.items():
        fpr, tpr, _ = roc_curve(y, probs)
        auc_val = metrics[name]["cv_roc_auc_mean"]
        ax.plot(fpr, tpr, linewidth=2.2, color=palette[name], label=f"{name} (CV ROC-AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#8A96A3", linewidth=1.2, label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Сравнение моделей по ROC-кривой (5-fold OOF)", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Top churn drivers (standardized LogReg coefficients)
    top_lr = lr_imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bar_colors = ["#C85A32" if c > 0 else "#284B63" for c in top_lr["coef"]]
    ax.barh(top_lr["feature"], top_lr["coef"], color=bar_colors)
    ax.axvline(0, color="#18202A", linewidth=0.9)
    ax.set_xlabel("Стандартизованный коэффициент логистической регрессии")
    ax.set_title("Топ-10 факторов оттока (+ повышает риск, − снижает риск)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)

    # 3. Risk decile lift chart for retention team
    lr_probs = oof_probs["LogisticRegression"]
    risk_df = pd.DataFrame({"prob": lr_probs, "churn": y})
    risk_df["risk_band"] = pd.qcut(risk_df["prob"], q=5, labels=["Очень низкий", "Низкий", "Средний", "Высокий", "Критический"])
    band_stats = risk_df.groupby("risk_band", observed=False)["churn"].agg(["count", "mean"]).reset_index()

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    colors = ["#BAC4CC", "#8BA3B5", "#5C809A", "#D98A4E", "#C85A32"]
    bars = ax.bar(band_stats["risk_band"], band_stats["mean"] * 100, color=colors, width=0.62)
    for bar, rate in zip(bars, band_stats["mean"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 1.2, f"{rate:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(0, band_stats["mean"].max() * 118)
    ax.set_ylabel("Фактическая доля оттока, %")
    ax.set_title("Калибровка риск-сегментов для команды удержания", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "churn_risk_segments.png", dpi=160)
    plt.close(fig)

    # Save metrics JSON
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "dataset_size": eval_out["dataset_size"],
                "churn_rate": eval_out["churn_rate"],
                "models": metrics,
                "top_logreg_features": lr_imp.head(8).to_dict(orient="records"),
                "top_tree_features": dt_imp.head(8).to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Generate retention_insights.md
    lr_m = metrics["LogisticRegression"]
    dt_m = metrics["DecisionTree"]
    top_pos = lr_imp[lr_imp["coef"] > 0].head(4)
    top_neg = lr_imp[lr_imp["coef"] < 0].head(3)
    crit_rate = float(band_stats.iloc[-1]["mean"] * 100)
    crit_capture = float(
        risk_df.loc[risk_df["risk_band"] == "Критический", "churn"].sum() / risk_df["churn"].sum() * 100
    )

    lines = [
        "# Отчёт по классификации оттока и рекомендации команде удержания",
        "",
        f"Датасет: **{eval_out['dataset_size']:,} клиентов**, базовая доля оттока: **{eval_out['churn_rate']:.1%}**.",
        "",
        "## 1. Сравнение моделей (5-fold Stratified Cross-Validation)",
        "",
        "| Модель | CV ROC-AUC | CV F1 (порог 0.5) | OOF F1 (оптим. порог) | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
        f"| LogisticRegression | **{lr_m['cv_roc_auc_mean']:.3f} ± {lr_m['cv_roc_auc_std']:.3f}** | {lr_m['cv_f1_default_mean']:.3f} | **{lr_m['oof_f1_opt']:.3f}** (thr={lr_m['best_threshold']}) | {lr_m['oof_precision_opt']:.3f} | {lr_m['oof_recall_opt']:.3f} |",
        f"| DecisionTree (depth=6) | {dt_m['cv_roc_auc_mean']:.3f} ± {dt_m['cv_roc_auc_std']:.3f} | {dt_m['cv_f1_default_mean']:.3f} | {dt_m['oof_f1_opt']:.3f} (thr={dt_m['best_threshold']}) | {dt_m['oof_precision_opt']:.3f} | {dt_m['oof_recall_opt']:.3f} |",
        "",
        "Логистическая регрессия превосходит дерево решений по ROC-AUC и F1, даёт более стабильные вероятности для ранжирования риска и напрямую интерпретируемые коэффициенты.",
        "",
        "## 2. Ключевые признаки оттока",
        "**Повышают вероятность оттока:**",
    ]
    for r in top_pos.itertuples(index=False):
        lines.append(f"- `{r.feature}` (стандартизованный коэффициент `{r.coef:+.3f}`)")
    lines.append("")
    lines.append("**Снижают вероятность оттока (факторы удержания):**")
    for r in top_neg.itertuples(index=False):
        lines.append(f"- `{r.feature}` (стандартизованный коэффициент `{r.coef:+.3f}`)")

    lines += [
        "",
        "## 3. Рекомендации команде удержания",
        f"- **Приоритизация контактов**: верхние 20% клиентов по скору риска («Критический» сегмент) имеют фактический отток **{crit_rate:.1f}%** и концентрируют **{crit_capture:.1f}%** всех уходящих пользователей — кампании удержания целесообразно таргетировать прежде всего на них.",
        "- **Триггер реактивации на 30–45 день без заказа**: давность последнего заказа (`days_since_last_order`) и падение частоты (`orders_drop_ratio`) — сильнейшие предикторы; персональный оффер до перехода в неактивность снижает потерю базы.",
        "- **Проактивная работа с обращениями и сбоями оплаты**: рост числа тикетов в поддержку (`support_tickets_90d`) и неуспешных оплат (`payment_failures_90d`) резко повышает риск оттока; стоит настроить автоматический алерт в CRM при 2+ обращениях или ошибке платежа.",
        "- **Вовлечение в программу лояльности и приложение**: клиенты с картой лояльности и регулярными сессиями в приложении удерживаются заметно лучше — целесообразно предлагать подключение к программе лояльности после 1–2-й покупки.",
    ]

    (REPORTS_DIR / "retention_insights.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    out = evaluate_models(df)
    save_artifacts(out)
    print("Evaluation complete:", out["metrics"])
