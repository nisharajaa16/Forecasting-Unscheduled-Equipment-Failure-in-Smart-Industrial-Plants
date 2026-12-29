import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load your cleaned dataset
df = pd.read_csv("C:/Users/MP/Desktop/Forecasting Unscheduled Equipment Failure in Smart Industrial Plants/notebook/data/processed/cleaned_IoT_Operations.csv")
print("After Loading Cleaned Dataset:", df.shape)

# 2. Convert & sort chronologically (important for time-based forecasting)
df["observation_date"] = pd.to_datetime(
    df["observation_date"], errors="coerce"
)
df = df.sort_values("observation_date")

# 3. Create time-based features
df["year"] = df["observation_date"].dt.year
df["month"] = df["observation_date"].dt.month
df["day_of_week"] = df["observation_date"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# 4. Create domain-specific sensor features
df["temp_diff"] = df["motor_winding_temp_c"] - df["bearing_temp_c"]
df["vibration_load"] = df["vibration_rms_mm_s"] * (df["avg_load_pct_last_7d"] / 100)
df["electrical_stress"] = df["motor_current_amps"] * (df["current_imbalance_pct"] / 100)
df["has_alerts"] = (df["num_sensor_alerts_last_7d"] > 0).astype(int)

print("After Feature Creation:", df.shape)

# 5. Separate features (X) and target (y)
target = "unscheduled_failure_within_7d"
X = df.drop(
    columns=["asset_id", "observation_date", target],
    errors="ignore"
)
y = df[target]

print("Before Encoding:", X.shape)

# 6. One-hot encode categorical columns
categorical_columns = X.select_dtypes(
    include=["object", "category"]
).columns
print("Categorical Columns:", list(categorical_columns))

X = pd.get_dummies(
    X,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)
X = X.fillna(X.median(numeric_only=True))

print("After Encoding:", X.shape)

# 7. Chronological Train/Test split (no shuffling)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)
print("\nTraining Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# 8. Save engineered dataset for your model training scripts
engineered_df = pd.concat([X, y], axis=1)
engineered_df.to_csv("Engineered_IoT_Operations.csv", index=False)

print("\nSaved as: Engineered_IoT_Operations.csv")
print("Feature Engineering and Data Splitting Completed!")