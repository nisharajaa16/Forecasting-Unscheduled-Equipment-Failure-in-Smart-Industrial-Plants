import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)

# ==========================================
# 1. PATHS & CONFIGURATION
# ==========================================
RAW_DATA_PATH = "Iot_Operations.csv"
ARTIFACT_DIR = Path("machine_learning/artifacts/production")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "unscheduled_failure_within_7d"
DROP_COLS = ["asset_id", "observation_date", TARGET]

# ==========================================
# 2. LOAD & CREATE DOMAIN FEATURES
# ==========================================
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()

    # Date parsing & time features
    df["observation_date"] = pd.to_datetime(df["observation_date"], errors="coerce")
    df = df.sort_values("observation_date")

    df["year"] = df["observation_date"].dt.year
    df["month"] = df["observation_date"].dt.month
    df["day_of_week"] = df["observation_date"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Sensor interaction features
    df["temp_diff"] = df["motor_winding_temp_c"] - df["bearing_temp_c"]
    df["vibration_load"] = df["vibration_rms_mm_s"] * (df["avg_load_pct_last_7d"] / 100)
    df["electrical_stress"] = df["motor_current_amps"] * (df["current_imbalance_pct"] / 100)
    df["has_alerts"] = (df["num_sensor_alerts_last_7d"] > 0).astype(int)

    return df

df = pd.read_csv(RAW_DATA_PATH)
df = build_features(df)

X = df.drop(columns=DROP_COLS, errors="ignore")
y = df[TARGET]

# Chronological Train/Test split (prevents data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ==========================================
# 3. BUILD PREPROCESSING + MODEL PIPELINE
# ==========================================
numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object", "category", "str"]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ],
    remainder="drop"
)

# Full End-to-End Pipeline
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=8,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42
    ))
])

# ==========================================
# 4. TRAIN, EVALUATE & TUNE THRESHOLD
# ==========================================
print("Training full pipeline...")
pipeline.fit(X_train, y_train)

probs = pipeline.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, probs)
print(f"Test ROC-AUC: {roc_auc:.4f}")

# Find optimal F1 threshold
best_thresh = 0.50
best_f1 = 0.0

print("\n=== Threshold Comparison ===")
print(f"{'Threshold':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
for thresh in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    preds = (probs >= thresh).astype(int)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    print(f"{thresh:<10.2f} {acc:<10.4f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f}")

    if f1 > best_f1:
        best_f1 = f1
        best_thresh = thresh

final_preds = (probs >= best_thresh).astype(int)
print(f"\n=== Final Pipeline Report (Threshold = {best_thresh:.2f}) ===")
print(classification_report(y_test, final_preds))

# ==========================================
# 5. EXPORT PRODUCTION ARTIFACTS
# ==========================================
joblib.dump(pipeline, ARTIFACT_DIR / "best_model_pipeline.joblib")

with open(ARTIFACT_DIR / "feature_schema.json", "w") as f:
    json.dump({
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "all_input_features": numeric_features + categorical_features
    }, f, indent=2)

with open(ARTIFACT_DIR / "risk_thresholds.json", "w") as f:
    json.dump({
        "optimal_f1_threshold": best_thresh,
        "high_risk": 0.60,
        "medium_risk": best_thresh
    }, f, indent=2)

with open(ARTIFACT_DIR / "model_metrics.json", "w") as f:
    json.dump({
        "model": "HistGradientBoostingClassifier",
        "roc_auc": round(float(roc_auc), 4),
        "accuracy": round(float(accuracy_score(y_test, final_preds)), 4),
        "precision": round(float(precision_score(y_test, final_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, final_preds, zero_division=0)), 4),
        "f1_score": round(float(best_f1), 4),
    }, f, indent=2)

print(f"\nSaved all production artifacts to: {ARTIFACT_DIR}")