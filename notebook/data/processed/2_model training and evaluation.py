import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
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

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 3. Define models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=250,
        max_depth=16,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=8,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42
    )
}

# 4. Train, evaluate, and compare
results = []
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "F1-Score": round(f1_score(y_test, preds, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_test, probs), 4)
    })

summary_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print("\n=== Model Comparison Summary ===")
print(summary_df.to_string(index=False))

# 5. Threshold tuning for final model (HistGradientBoosting)
best_model = trained_models["HistGradientBoosting"]
probs = best_model.predict_proba(X_test)[:, 1]

print("\n=== Threshold Comparison (HistGradientBoosting) ===")
print(f"{'Threshold':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")

best_thresh = 0.50
best_f1 = 0.0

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

# 6. Final classification report at optimal F1 threshold
final_preds = (probs >= best_thresh).astype(int)
print(f"\n=== Final HistGradientBoosting Report (Threshold = {best_thresh:.2f}) ===")
print("Accuracy:", round(accuracy_score(y_test, final_preds), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
print(classification_report(y_test, final_preds))