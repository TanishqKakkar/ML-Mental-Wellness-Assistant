# =========================================================
# PHASE 4: MODEL TRAINING (RANDOM FOREST VERSION)
# =========================================================

import pickle
import pandas as pd
import os
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

print("🌳 RANDOM FOREST MODEL TRAINING STARTED")

# -----------------------------
# LOAD DATA
# -----------------------------
with open("data/X_final.pkl", "rb") as f:
    X = pickle.load(f)

y_state = pd.read_csv("data/y_state.csv").values.ravel()
y_intensity = pd.read_csv("data/y_intensity.csv").values.ravel()

print("✅ Data Loaded")

os.makedirs("model", exist_ok=True)

# =========================================================
# 🧠 EMOTION MODEL (RANDOM FOREST)
# =========================================================

print("\n🧠 Training Emotion Model (Random Forest)...")

# Encode labels
le_state = LabelEncoder()
y_state_encoded = le_state.fit_transform(y_state)

with open("model/rf_state_label_encoder.pkl", "wb") as f:
    pickle.dump(le_state, f)

# Stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_state_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_state_encoded
)

# Model
rf_state_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    n_jobs=-1
)

rf_state_model.fit(X_train, y_train)

# Predictions
y_pred = rf_state_model.predict(X_test)

print("\n✅ Emotion Model Results (RF):")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Emotion (RF)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# =========================================================
# 🔥 INTENSITY MODEL (RF + BINNING)
# =========================================================

print("\n🔥 Training Intensity Model (Random Forest)...")

# Convert intensity into 3 classes
def convert_intensity(x):
    if x <= 2:
        return 0   # LOW
    elif x == 3:
        return 1   # MEDIUM
    else:
        return 2   # HIGH

y_intensity_binned = np.array([convert_intensity(x) for x in y_intensity])

# Encode
le_int = LabelEncoder()
y_int_encoded = le_int.fit_transform(y_intensity_binned)

with open("model/rf_intensity_label_encoder.pkl", "wb") as f:
    pickle.dump(le_int, f)

# Stratified split
X_train_int, X_test_int, y_train_int, y_test_int = train_test_split(
    X,
    y_int_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_int_encoded
)

# Model
rf_intensity_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    n_jobs=-1
)

rf_intensity_model.fit(X_train_int, y_train_int)

# Predictions
y_pred_int = rf_intensity_model.predict(X_test_int)

print("\n✅ Intensity Model Results (RF):")
print("Accuracy:", accuracy_score(y_test_int, y_pred_int))

print("\nClassification Report:\n")
print(classification_report(y_test_int, y_pred_int))

cm_int = confusion_matrix(y_test_int, y_pred_int)

plt.figure(figsize=(6,5))
sns.heatmap(cm_int, annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - Intensity (RF)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# =========================================================
# SAVE MODELS
# =========================================================

with open("model/rf_state_model.pkl", "wb") as f:
    pickle.dump(rf_state_model, f)

with open("model/rf_intensity_model.pkl", "wb") as f:
    pickle.dump(rf_intensity_model, f)

print("\n💾 Random Forest Models saved successfully")


# =========================================================
# FINAL SUMMARY
# =========================================================
print("\n🎯 RANDOM FOREST TRAINING COMPLETED")

print("""
✔ Emotion model trained using Random Forest
✔ Intensity model trained with binning
✔ Good for comparison with XGBoost
✔ Helps justify model choice
""")