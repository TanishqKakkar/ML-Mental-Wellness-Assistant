# =========================================================
# PHASE 4: MODEL TRAINING (FINAL FIXED VERSION)
# =========================================================

import pickle
import pandas as pd
import os
import numpy as np

from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Classification metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Regression metrics
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

import matplotlib.pyplot as plt
import seaborn as sns

print("🔴 PHASE 4: MODEL TRAINING STARTED")

# -----------------------------
# STEP 1: LOAD FEATURES
# -----------------------------
X_path = "data/X_final.pkl"

if not os.path.exists(X_path):
    raise FileNotFoundError("❌ Run Phase 3 first")

with open(X_path, "rb") as f:
    X = pickle.load(f)

print("✅ Features loaded")


# -----------------------------
# STEP 2: LOAD TARGETS
# -----------------------------
y_state = pd.read_csv("data/y_state.csv").values.ravel()
y_intensity = pd.read_csv("data/y_intensity.csv").values.ravel()

print("✅ Targets loaded")


# -----------------------------
# STEP 3: ENCODE EMOTION LABELS
# -----------------------------
le_state = LabelEncoder()
y_state_encoded = le_state.fit_transform(y_state)

# Save encoder for future use
os.makedirs("model", exist_ok=True)
with open("model/state_label_encoder.pkl", "wb") as f:
    pickle.dump(le_state, f)

print("✅ Emotion labels encoded and saved")


# -----------------------------
# STEP 4: TRAIN-TEST SPLIT
# -----------------------------
X_train, X_test, y_state_train, y_state_test = train_test_split(
    X, y_state_encoded, test_size=0.2, random_state=42
)

_, _, y_int_train, y_int_test = train_test_split(
    X, y_intensity, test_size=0.2, random_state=42
)

print("✅ Data split completed")


# =========================================================
# 🧠 EMOTION MODEL (CLASSIFICATION)
# =========================================================
print("\n🧠 Training Emotion Model...")

state_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric='mlogloss'
)

state_model.fit(X_train, y_state_train)

# Predictions
y_pred_state = state_model.predict(X_test)

# Accuracy
acc = accuracy_score(y_state_test, y_pred_state)
print(f"\n✅ Emotion Model Accuracy: {acc:.4f}")


# -----------------------------
# DETAILED METRICS
# -----------------------------
print("\n📊 Emotion Model Detailed Metrics:\n")

print("Classification Report:\n")
print(classification_report(y_state_test, y_pred_state))

print("Confusion Matrix:\n")
cm = confusion_matrix(y_state_test, y_pred_state)
print(cm)


# -----------------------------
# CONFUSION MATRIX VISUALIZATION
# -----------------------------
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title("Confusion Matrix - Emotion Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# =========================================================
# 🔥 INTENSITY MODEL (REGRESSION)
# =========================================================
print("\n🔥 Training Intensity Model...")

intensity_model = XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1
)

intensity_model.fit(X_train, y_int_train)

# Predictions
y_pred_int = intensity_model.predict(X_test)

# -----------------------------
# REGRESSION METRICS
# -----------------------------
mse = mean_squared_error(y_int_test, y_pred_int)
mae = mean_absolute_error(y_int_test, y_pred_int)
rmse = np.sqrt(mse)
r2 = r2_score(y_int_test, y_pred_int)

print("\n📊 Intensity Model Metrics:\n")

print(f"MSE  (Mean Squared Error): {mse:.4f}")
print(f"MAE  (Mean Absolute Error): {mae:.4f}")
print(f"RMSE (Root Mean Squared Error): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")


# =========================================================
# STEP 6: SAVE MODELS
# =========================================================
with open("model/state_model.pkl", "wb") as f:
    pickle.dump(state_model, f)

with open("model/intensity_model.pkl", "wb") as f:
    pickle.dump(intensity_model, f)

print("\n💾 Models saved successfully")


# =========================================================
# FINAL SUMMARY
# =========================================================
print("\n🎯 PHASE 4 COMPLETED SUCCESSFULLY")

print("""
✔ Emotion model trained (classification)
✔ Intensity model trained (regression)
✔ Label encoding fixed
✔ Multiple evaluation metrics added
✔ Models + encoder saved
✔ Ready for prediction & deployment
""")