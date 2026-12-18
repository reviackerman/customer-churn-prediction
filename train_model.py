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
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_rf_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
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
    """Load and clean the Telco Customer Churn dataset."""
    raw_df = pd.read_csv(csv_path)
    df = raw_df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = (df["Churn"] == "Yes").astype(int)
    X = df[ALL_FEATURES].copy()
    return X, y, raw_df


def compute_metrics(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Compute standard binary classification metrics and confusion matrix."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    cm = confusion_matrix(y, y_pred).tolist()
    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 4),
        "confusion_matrix": cm,
    }


def build_pipeline(params: dict[str, Any]) -> Pipeline:
    """Build preprocessing + Random Forest classification pipeline."""
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    clf = RandomForestClassifier(random_state=42, n_jobs=-1, **params)
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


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
            "feature": name.replace("num__", "").replace("cat__", ""),
            "importance": round(float(imp), 4),
        }
        for name, imp in pairs
    ]


def train_and_evaluate(csv_path: Path = DATA_PATH) -> dict[str, Any]:
    """Split 80/10/10, tune Random Forest on Validation, evaluate on Test, and save artifacts."""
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
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 3, "class_weight": None},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5, "class_weight": None},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 3, "class_weight": "balanced"},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5, "class_weight": "balanced"},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 4, "class_weight": None},
    ]

    best_pipeline: Pipeline | None = None
    best_params: dict[str, Any] = {}
    best_val_auc = -1.0
    val_trials: list[dict[str, Any]] = []

    for params in candidate_params:
        pipe = build_pipeline(params)
        pipe.fit(X_train, y_train)
        val_m = compute_metrics(pipe, X_val, y_val)
        val_trials.append({"params": params, "val_metrics": val_m})
        if val_m["roc_auc"] > best_val_auc:
            best_val_auc = val_m["roc_auc"]
            best_pipeline = pipe
            best_params = params

    assert best_pipeline is not None

    train_metrics = compute_metrics(best_pipeline, X_train, y_train)
    val_metrics = compute_metrics(best_pipeline, X_val, y_val)
    test_metrics = compute_metrics(best_pipeline, X_test, y_test)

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
        "best_params": best_params,
        "metrics": {
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
        },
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
    print("Dataset:", summary["dataset"])
    print("Splits:", summary["splits"])
    print("Best params:", summary["best_params"])
    print("Validation metrics:", summary["metrics"]["validation"])
    print("Test metrics:", summary["metrics"]["test"])
