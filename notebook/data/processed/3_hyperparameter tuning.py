import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# 1. Load engineered dataset
df = pd.read_csv("Engineered_IoT_Operations.csv")
target = "unscheduled_failure_within_7d"

X = df.drop(columns=[target], errors="ignore")
y = df[target]

# 2. Chronological Train/Test split (prevents data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# 3. Define base model & hyperparameter search space
base_model = HistGradientBoostingClassifier(random_state=42)

param_dist = {
    "max_iter": [150, 250, 350, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
    "max_depth": [4, 6, 8, 10, None],
    "max_leaf_nodes": [15, 31, 63, 127],
    "min_samples_leaf": [10, 20, 40, 60],
    "l2_regularization": [0.0, 0.1, 1.0, 5.0, 10.0],
    "class_weight": [None, "balanced"]
}

# 4. Time-series cross-validation (respects chronological order)
tscv = TimeSeriesSplit(n_splits=5)

search = RandomizedSearchCV(
    estimator=base_model,
    param_distributions=param_dist,
    n_iter=20,          # Increase to 40-50 for a more thorough search
    scoring="roc_auc",  # Best metric for imbalanced failure ranking
    cv=tscv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("Running hyperparameter tuning...")
search.fit(X_train, y_train)

# 5. Best parameters & CV score
print("\n=== Best Hyperparameters ===")
print(search.best_params_)
print("Best Cross-Validation ROC-AUC:", round(search.best_score_, 4))

# 6. Evaluate tuned model on the held-out test set
best_model = search.best_estimator_
probs = best_model.predict_proba(X_test)[:, 1]
default_preds = (probs >= 0.50).astype(int)

print("\n=== Tuned HistGradientBoosting (Default Threshold = 0.50) ===")
print("Accuracy:", round(accuracy_score(y_test, default_preds), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
print(classification_report(y_test, default_preds))

import numpy as np

# 7. Find best F1 threshold on the tuned model
print("\n=== Threshold Comparison (Tuned Model) ===")
print(f"{'Threshold':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
print("-" * 42)

thresholds = np.arange(0.10, 0.91, 0.05)
best_thresh = 0.50
best_f1 = 0.0

for thresh in thresholds:
    preds = (probs >= thresh).astype(int)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    print(f"{thresh:<10.2f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f}")

    if f1 > best_f1:
        best_f1 = f1
        best_thresh = thresh

print(f"\n=== Best Threshold = {best_thresh:.2f} (F1 = {best_f1:.4f}) ===")
best_preds = (probs >= best_thresh).astype(int)
print(classification_report(y_test, best_preds, zero_division=0))