
import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# File paths
DATA_PATH = "dataset/student_data.csv"
MODEL_DIR = "models"
REPORT_DIR = "reports"

# Features and target
FEATURES = [
    "study_hours",
    "attendance",
    "previous_marks",
    "assignment_score",
    "sleep_hours"
]

TARGET = "final_marks"

# Create directories if they don't exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Validate that all required columns exist
required_columns = FEATURES + [TARGET]

missing_columns = [
    c for c in required_columns if c not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Remove incomplete and duplicate rows
df = df[required_columns].dropna().drop_duplicates()

if df.empty:
    raise ValueError("Dataset is empty after cleaning.")

# Separate features and target
X = df[FEATURES]
y = df[TARGET]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=150,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\n--- Model Evaluation ---")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.3f}")

# Save trained model and feature order
joblib.dump(
    model,
    f"{MODEL_DIR}/student_model.pkl"
)

joblib.dump(
    FEATURES,
    f"{MODEL_DIR}/model_features.pkl"
)

# Save evaluation metrics
metrics = {
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2": float(r2),
    "test_rows": int(len(y_test))
}

with open(
    f"{MODEL_DIR}/evaluation_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# Actual versus predicted plot
plt.figure(figsize=(7, 6))

sns.scatterplot(
    x=y_test,
    y=predictions
)

plt.plot(
    [0, 100],
    [0, 100],
    linestyle="--"
)

plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Marks")

plt.xlim(0, 100)
plt.ylim(0, 100)

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/actual_vs_predicted.png",
    dpi=150
)

plt.close()

# Feature importance plot
importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=importance,
    x="importance",
    y="feature"
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/feature_importance.png",
    dpi=150
)

plt.close()

# Final output
print("\nModel, feature names and metrics saved successfully!")

print("\nFeature Importance:")
print(importance.to_string(index=False))
