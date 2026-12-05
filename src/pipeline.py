"""Feature construction and time-aware evaluation for the Olist delivery-risk study."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "late"
NUMERIC_FEATURES = [
    "items_count", "distinct_products", "distinct_sellers", "price_total",
    "price_mean", "price_max", "freight_total", "freight_mean",
    "freight_to_price_ratio", "shipping_days_min", "shipping_days_mean",
    "shipping_days_max", "product_weight_sum", "product_weight_mean",
    "product_volume_sum", "product_volume_mean", "product_photos_mean",
    "category_count", "estimated_delivery_days", "purchase_weekend",
]
PROMISE_FEATURES = [
    "estimated_delivery_days", "shipping_days_min",
    "shipping_days_mean", "shipping_days_max",
]
CATEGORICAL_FEATURES = [
    "customer_state", "category_primary", "seller_state_primary",
    "purchase_month", "purchase_day_of_week", "purchase_hour",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class ExperimentResult:
    split_summary: pd.DataFrame
    validation_comparison: pd.DataFrame
    test_metrics: pd.DataFrame
    risk_deciles: pd.DataFrame
    selected_model_name: str
    selected_threshold: float
    y_test: pd.Series
    test_probability: np.ndarray


def _dominant_category(items: pd.DataFrame, column: str, output_name: str) -> pd.Series:
    """Return the most frequent label per order, breaking ties alphabetically."""
    counts = (
        items.groupby(["order_id", column], dropna=False, observed=True)
        .size().rename("count").reset_index()
    )
    counts[column] = counts[column].fillna("unknown").astype(str)
    top = counts.sort_values(
        ["order_id", "count", column], ascending=[True, False, True]
    ).drop_duplicates("order_id")
    return top.set_index("order_id")[column].rename(output_name)


def build_order_table(data_dir: str | Path) -> pd.DataFrame:
    """Build one row per completed delivery using checkout-time predictors only.

    The target is observed lateness among delivered orders. Canceled, unavailable,
    and not-yet-delivered orders have no observed delivery outcome and are excluded.
    """
    root = Path(data_dir)
    orders = pd.read_csv(
        root / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp", "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    delivered = orders.loc[
        orders["order_status"].eq("delivered")
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
        & orders["order_purchase_timestamp"].notna(),
        ["order_id", "customer_id", "order_purchase_timestamp",
         "order_delivered_customer_date", "order_estimated_delivery_date"],
    ].copy()
    if delivered["order_id"].duplicated().any():
        raise ValueError("Orders table contains duplicate order_id values.")

    customers = pd.read_csv(
        root / "olist_customers_dataset.csv",
        usecols=["customer_id", "customer_state"],
    )
    delivered = delivered.merge(
        customers, on="customer_id", how="left", validate="many_to_one"
    )

    items = pd.read_csv(
        root / "olist_order_items_dataset.csv",
        parse_dates=["shipping_limit_date"],
    )
    products = pd.read_csv(root / "olist_products_dataset.csv")
    translations = pd.read_csv(root / "product_category_name_translation.csv")
    products = products.merge(
        translations, on="product_category_name", how="left", validate="many_to_one"
    )
    sellers = pd.read_csv(
        root / "olist_sellers_dataset.csv",
        usecols=["seller_id", "seller_state"],
    )
    items = items.merge(
        products, on="product_id", how="left", validate="many_to_one"
    ).merge(sellers, on="seller_id", how="left", validate="many_to_one")
    items = items.merge(
        delivered[["order_id", "order_purchase_timestamp"]],
        on="order_id", how="inner", validate="many_to_one",
    )
    items["product_category_name_english"] = (
        items["product_category_name_english"].fillna("unknown")
    )
    items["seller_state"] = items["seller_state"].fillna("unknown")
    items["shipping_days"] = (
        (items["shipping_limit_date"] - items["order_purchase_timestamp"])
        .dt.total_seconds() / 86_400
    )
    dimensions = ["product_length_cm", "product_height_cm", "product_width_cm"]
    items["product_volume_cm3"] = items[dimensions].prod(axis=1, min_count=3)

    grouped = items.sort_values(["order_id", "order_item_id"]).groupby(
        "order_id", sort=False, observed=True
    )
    feature_table = grouped.agg(
        items_count=("order_item_id", "size"),
        distinct_products=("product_id", "nunique"),
        distinct_sellers=("seller_id", "nunique"),
        price_total=("price", "sum"),
        price_mean=("price", "mean"),
        price_max=("price", "max"),
        freight_total=("freight_value", "sum"),
        freight_mean=("freight_value", "mean"),
        shipping_days_min=("shipping_days", "min"),
        shipping_days_mean=("shipping_days", "mean"),
        shipping_days_max=("shipping_days", "max"),
        product_weight_mean=("product_weight_g", "mean"),
        product_volume_mean=("product_volume_cm3", "mean"),
        product_photos_mean=("product_photos_qty", "mean"),
        category_count=("product_category_name_english", "nunique"),
    )
    feature_table["product_weight_sum"] = grouped["product_weight_g"].sum(min_count=1)
    feature_table["product_volume_sum"] = grouped["product_volume_cm3"].sum(min_count=1)
    feature_table = feature_table.join(
        _dominant_category(items, "product_category_name_english", "category_primary")
    ).join(_dominant_category(items, "seller_state", "seller_state_primary"))
    feature_table = feature_table.reset_index()

    table = delivered.merge(
        feature_table, on="order_id", how="inner", validate="one_to_one"
    )
    if len(table) != len(delivered):
        raise ValueError("Some delivered orders have no usable order-item features.")
    table["estimated_delivery_days"] = (
        (table["order_estimated_delivery_date"] - table["order_purchase_timestamp"])
        .dt.total_seconds() / 86_400
    )
    purchase = table["order_purchase_timestamp"]
    table["purchase_month"] = purchase.dt.month.astype("string")
    table["purchase_day_of_week"] = purchase.dt.dayofweek.astype("string")
    table["purchase_hour"] = purchase.dt.hour.astype("string")
    table["purchase_weekend"] = purchase.dt.dayofweek.ge(5).astype("int8")
    table["freight_to_price_ratio"] = (
        table["freight_total"] / table["price_total"].clip(lower=1)
    )
    table[TARGET] = table["order_delivered_customer_date"].gt(
        table["order_estimated_delivery_date"]
    ).astype("int8")
    return table.sort_values("order_purchase_timestamp").reset_index(drop=True)


def _preprocessor(dense: bool = False) -> ColumnTransformer:
    one_hot = OneHotEncoder(
        handle_unknown="ignore", sparse_output=not dense,
    )
    numeric_steps = [SimpleImputer(strategy="median")]
    if not dense:
        numeric_steps.append(StandardScaler())
    numeric = make_pipeline(*numeric_steps)
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"), one_hot,
    )
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC_FEATURES),
         ("categorical", categorical, CATEGORICAL_FEATURES)],
        remainder="drop",
        sparse_threshold=0 if dense else 0.3,
    )


def _f1_threshold(y_true: pd.Series, probability: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if len(thresholds) == 0:
        return 0.5, 0.0
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], denom,
        out=np.zeros_like(denom), where=denom != 0,
    )
    index = int(np.argmax(f1))
    return float(thresholds[index]), float(f1[index])


def _score(y_true: pd.Series, probability: np.ndarray) -> dict[str, float]:
    return {
        "average_precision": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "brier_score": float(brier_score_loss(y_true, probability)),
    }


def run_experiment(data_dir: str | Path, output_dir: str | Path) -> ExperimentResult:
    """Fit candidates on an early period, select on validation, evaluate once on test."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    table = build_order_table(data_dir)
    train_mask = table["order_purchase_timestamp"] < pd.Timestamp("2018-04-01")
    validation_mask = (
        (table["order_purchase_timestamp"] >= pd.Timestamp("2018-04-01"))
        & (table["order_purchase_timestamp"] < pd.Timestamp("2018-07-01"))
    )
    test_mask = table["order_purchase_timestamp"] >= pd.Timestamp("2018-07-01")
    partitions = {
        "train": table.loc[train_mask].copy(),
        "validation": table.loc[validation_mask].copy(),
        "test": table.loc[test_mask].copy(),
    }
    if any(part.empty for part in partitions.values()):
        raise ValueError("At least one chronological split is empty.")

    split_rows = []
    for name, part in partitions.items():
        split_rows.append({
            "split": name,
            "rows": len(part),
            "late_rate": float(part[TARGET].mean()),
            "purchase_start": part["order_purchase_timestamp"].min().isoformat(),
            "purchase_end": part["order_purchase_timestamp"].max().isoformat(),
        })
    split_summary = pd.DataFrame(split_rows)
    split_summary.to_csv(output / "split_summary.csv", index=False)

    X_train = partitions["train"][FEATURES]
    y_train = partitions["train"][TARGET]
    X_val = partitions["validation"][FEATURES]
    y_val = partitions["validation"][TARGET]
    X_test = partitions["test"][FEATURES]
    y_test = partitions["test"][TARGET]

    candidates: list[tuple[str, Pipeline]] = []
    promise_only = Pipeline([
        ("preprocess", ColumnTransformer([
            ("promise", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), PROMISE_FEATURES),
        ], remainder="drop")),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000)),
    ])
    candidates.append(("PromiseOnly_Logistic", promise_only))
    for c_value in (0.1, 1.0, 10.0):
        model = Pipeline([
            ("preprocess", _preprocessor()),
            ("classifier", LogisticRegression(C=c_value, max_iter=1000)),
        ])
        candidates.append((f"LogisticRegression_C={c_value:g}", model))
    for leaf_count in (15, 31):
        model = Pipeline([
            ("preprocess", _preprocessor(dense=True)),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=0.08, max_iter=120, max_leaf_nodes=leaf_count,
                min_samples_leaf=40, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=10, random_state=42,
            )),
        ])
        candidates.append((f"HistGradientBoosting_leaves={leaf_count}", model))

    prevalence = float(y_train.mean())
    comparison_rows = [{
        "model": "Prior baseline",
        **_score(y_val, np.full(len(y_val), prevalence)),
        "threshold_for_max_validation_f1": np.nan,
        "validation_f1_at_threshold": np.nan,
    }]
    fitted: dict[str, Pipeline] = {}
    validation_probabilities: dict[str, np.ndarray] = {}
    for name, model in candidates:
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_val)[:, 1]
        threshold, best_f1 = _f1_threshold(y_val, probability)
        comparison_rows.append({
            "model": name,
            **_score(y_val, probability),
            "threshold_for_max_validation_f1": threshold,
            "validation_f1_at_threshold": best_f1,
        })
        fitted[name] = model
        validation_probabilities[name] = probability

    validation_comparison = pd.DataFrame(comparison_rows).sort_values(
        "average_precision", ascending=False
    ).reset_index(drop=True)
    validation_comparison.to_csv(output / "validation_model_comparison.csv", index=False)
    selected_model_name = validation_comparison.loc[
        validation_comparison["model"].ne("Prior baseline"), "model"
    ].iloc[0]
    selected_model = fitted[selected_model_name]
    if selected_model_name.startswith(("LogisticRegression", "PromiseOnly_Logistic")):
        names = selected_model.named_steps["preprocess"].get_feature_names_out()
        coefficients = selected_model.named_steps["classifier"].coef_[0]
        effects = pd.DataFrame({"feature": names, "coefficient": coefficients})
        effects["absolute_coefficient"] = effects["coefficient"].abs()
        effects.sort_values("absolute_coefficient", ascending=False).head(30).to_csv(
            output / "logistic_top_coefficients.csv", index=False
        )
    selected_val_probability = validation_probabilities[selected_model_name]
    selected_threshold, _ = _f1_threshold(y_val, selected_val_probability)
    test_probability = selected_model.predict_proba(X_test)[:, 1]

    baseline_probability = np.full(len(y_test), prevalence)
    baseline_metrics = _score(y_test, baseline_probability)
    baseline_metrics.update({
        "model": "Prior baseline",
        "threshold": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "top_10pct_precision": np.nan,
        "top_10pct_recall": np.nan,
        "top_10pct_lift": np.nan,
    })
    test_metrics = [baseline_metrics]
    selected_metrics = _score(y_test, test_probability)
    predicted = test_probability >= selected_threshold
    top_count = max(1, int(np.ceil(0.10 * len(y_test))))
    top_indices = np.argsort(test_probability)[-top_count:]
    top_precision = float(y_test.iloc[top_indices].mean())
    top_recall = float(y_test.iloc[top_indices].sum() / max(1, y_test.sum()))
    selected_metrics.update({
        "model": selected_model_name,
        "threshold": selected_threshold,
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "top_10pct_precision": top_precision,
        "top_10pct_recall": top_recall,
        "top_10pct_lift": top_precision / float(y_test.mean()),
    })
    test_metrics.append(selected_metrics)
    test_metrics = pd.DataFrame(test_metrics)
    test_metrics.to_csv(output / "test_metrics.csv", index=False)

    decile = pd.qcut(
        pd.Series(test_probability).rank(method="first"), q=10,
        labels=False, duplicates="drop",
    )
    risk = pd.DataFrame({
        "risk_decile": decile.astype(int) + 1,
        "late": y_test.reset_index(drop=True),
        "predicted_probability": test_probability,
    }).groupby("risk_decile", as_index=False).agg(
        orders=("late", "size"),
        observed_late_rate=("late", "mean"),
        mean_predicted_probability=("predicted_probability", "mean"),
    ).sort_values("risk_decile", ascending=False)
    risk.to_csv(output / "test_risk_deciles.csv", index=False)

    try:
        import joblib
        artifact_dir = output.parent / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": selected_model,
            "threshold": selected_threshold,
            "features": FEATURES,
            "target": TARGET,
            "selected_model_name": selected_model_name,
        }, artifact_dir / "delivery_risk_model.joblib")
    except ImportError:
        pass

    return ExperimentResult(
        split_summary=split_summary,
        validation_comparison=validation_comparison,
        test_metrics=test_metrics,
        risk_deciles=risk,
        selected_model_name=selected_model_name,
        selected_threshold=selected_threshold,
        y_test=y_test.reset_index(drop=True),
        test_probability=test_probability,
    )
