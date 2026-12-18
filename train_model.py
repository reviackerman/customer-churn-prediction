import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_rf_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

DECISION_THRESHOLD = 0.50

OTHER_NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges"]
TOTAL_CHARGES_FEATURE = ["TotalCharges"]
NUMERIC_FEATURES = OTHER_NUMERIC_FEATURES + TOTAL_CHARGES_FEATURE
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_dataset(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load and clean the Telco Customer Churn dataset.

    Empty TotalCharges values correspond to tenure=0 (new customers not billed yet),
    so they are filled with 0.0 instead of median.
    """
    raw_df = pd.read_csv(csv_path)
    df = raw_df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y = (df["Churn"] == "Yes").astype(int)
    X = df[ALL_FEATURES].copy()
    return X, y, raw_df


def compute_metrics_from_probs(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, Any]:
    """Compute binary classification metrics using a fixed probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm,
    }


def compute_metrics(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, Any]:
    """Predict probabilities with model and compute classification metrics."""
    y_prob = model.predict_proba(X)[:, 1]
    return compute_metrics_from_probs(y, y_prob, threshold=threshold)


def build_pipeline(params: dict[str, Any]) -> Pipeline:
    """Build preprocessing + Random Forest classification pipeline."""
    other_num_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    total_charges_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="constant", fill_value=0.0))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", other_num_transformer, OTHER_NUMERIC_FEATURES),
            ("total_charges", total_charges_transformer, TOTAL_CHARGES_FEATURE),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    clf = RandomForestClassifier(random_state=42, n_jobs=-1, **params)
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def run_stratified_cv(
    params: dict[str, Any],
    X_cv: pd.DataFrame,
    y_cv: pd.Series,
    n_splits: int = 5,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, Any]:
    """Run StratifiedKFold cross-validation on Train + Validation combined."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_metrics: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_cv, y_cv), start=1):
        X_f_train, X_f_val = X_cv.iloc[train_idx], X_cv.iloc[val_idx]
        y_f_train, y_f_val = y_cv.iloc[train_idx], y_cv.iloc[val_idx]

        pipe = build_pipeline(params)
        pipe.fit(X_f_train, y_f_train)
        m = compute_metrics(pipe, X_f_val, y_f_val, threshold=threshold)
        m["fold"] = fold_idx
        fold_metrics.append(m)

    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    summary: dict[str, Any] = {
        "n_splits": n_splits,
        "total_samples": int(len(X_cv)),
        "threshold": threshold,
        "folds": fold_metrics,
        "mean": {},
        "std": {},
    }
    for k in metric_keys:
        vals = [fm[k] for fm in fold_metrics]
        summary["mean"][k] = round(float(np.mean(vals)), 4)
        summary["std"][k] = round(float(np.std(vals, ddof=1)), 4)
    return summary


def extract_top_features(pipeline: Pipeline, top_n: int = 10) -> list[dict[str, Any]]:
    """Aggregate feature importances from one-hot encoded and numeric features."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = clf.feature_importances_

    pairs = sorted(
        zip(feature_names, importances),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]
    return [
        {
            "feature": (
                name.replace("num__", "")
                .replace("total_charges__", "")
                .replace("cat__", "")
            ),
            "importance": round(float(imp), 4),
        }
        for name, imp in pairs
    ]


def train_and_evaluate(csv_path: Path = DATA_PATH) -> dict[str, Any]:
    """Split 80/10/10, tune on Validation, run 5-fold CV on Train+Val, evaluate Test."""
    X, y, raw_df = load_dataset(csv_path)

    # Split 80% Train, 20% Temp (stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    # Split 20% Temp evenly -> 10% Validation, 10% Test (stratified)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    candidate_params = [
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 3, "class_weight": None},
        {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3, "class_weight": {0: 1.0, 1: 1.8}},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5, "class_weight": {0: 1.0, 1: 2.0}},
        {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3, "class_weight": {0: 1.0, 1: 2.2}},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5, "class_weight": "balanced_subsample"},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 8, "class_weight": "balanced"},
    ]

    best_pipeline: Pipeline | None = None
    best_params: dict[str, Any] = {}
    best_score: tuple[float, float] = (-1.0, -1.0)
    val_trials: list[dict[str, Any]] = []

    for params in candidate_params:
        pipe = build_pipeline(params)
        pipe.fit(X_train, y_train)
        val_m = compute_metrics(pipe, X_val, y_val, threshold=DECISION_THRESHOLD)
        val_trials.append({"params": params, "val_metrics": val_m})
        # With fixed threshold 0.50, select by Validation F1 (tie-break on PR-AUC)
        score = (val_m["f1"], val_m["pr_auc"])
        if score > best_score:
            best_score = score
            best_pipeline = pipe
            best_params = params

    assert best_pipeline is not None

    # 5-fold StratifiedKFold CV on Train + Validation (6,338 samples)
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)
    cv_summary = run_stratified_cv(
        best_params, X_train_val, y_train_val, n_splits=5, threshold=DECISION_THRESHOLD
    )

    train_metrics = compute_metrics(best_pipeline, X_train, y_train, threshold=DECISION_THRESHOLD)
    val_metrics = compute_metrics(best_pipeline, X_val, y_val, threshold=DECISION_THRESHOLD)
    test_metrics = compute_metrics(best_pipeline, X_test, y_test, threshold=DECISION_THRESHOLD)

    test_probs = best_pipeline.predict_proba(X_test)[:, 1]
    churn_pos_idx = int(np.argmax(test_probs))
    churn_neg_idx = int(np.argmin(test_probs))

    def row_to_dict(idx_pos: int) -> dict[str, Any]:
        row = X_test.iloc[idx_pos].to_dict()
        cleaned: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                cleaned[k] = 0.0
            elif isinstance(v, (np.integer, int)):
                cleaned[k] = int(v)
            elif isinstance(v, (np.floating, float)):
                cleaned[k] = round(float(v), 2)
            else:
                cleaned[k] = str(v)
        cleaned["actual_churn"] = "Yes" if int(y_test.iloc[idx_pos]) == 1 else "No"
        return cleaned

    total_rows = len(X)
    metadata: dict[str, Any] = {
        "dataset": {
            "name": "blastchar/telco-customer-churn",
            "total_rows": total_rows,
            "total_features": len(ALL_FEATURES),
            "churn_yes": int(y.sum()),
            "churn_no": int((1 - y).sum()),
            "churn_rate": round(float(y.mean()), 4),
            "missing_total_charges": int(raw_df["TotalCharges"].str.strip().eq("").sum()),
            "total_charges_fill_value": 0.0,
        },
        "splits": {
            "train": {
                "rows": len(X_train),
                "ratio": round(len(X_train) / total_rows, 4),
                "churn_rate": round(float(y_train.mean()), 4),
            },
            "validation": {
                "rows": len(X_val),
                "ratio": round(len(X_val) / total_rows, 4),
                "churn_rate": round(float(y_val.mean()), 4),
            },
            "test": {
                "rows": len(X_test),
                "ratio": round(len(X_test) / total_rows, 4),
                "churn_rate": round(float(y_test.mean()), 4),
            },
        },
        "decision_threshold": DECISION_THRESHOLD,
        "best_params": best_params,
        "metrics": {
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
        },
        "cv_train_val": cv_summary,
        "validation_trials": val_trials,
        "top_features": extract_top_features(best_pipeline, top_n=10),
        "samples": {
            "high_risk": row_to_dict(churn_pos_idx),
            "low_risk": row_to_dict(churn_neg_idx),
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    summary = train_and_evaluate()
    print("Decision threshold:", summary["decision_threshold"])
    print("Best params:", summary["best_params"])
    print("Validation metrics:", summary["metrics"]["validation"])
    print("5-Fold CV (Train+Val 6338) mean:", summary["cv_train_val"]["mean"])
    print("5-Fold CV (Train+Val 6338) std:", summary["cv_train_val"]["std"])
    print("Test metrics:", summary["metrics"]["test"])
