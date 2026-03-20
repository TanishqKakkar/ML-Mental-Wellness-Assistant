# =========================================================
# PHASE 3: FEATURE BUILDING (UPDATED VERSION)
# =========================================================

import pandas as pd
import pickle
import os
import numpy as np
from scipy.sparse import hstack, csr_matrix

print("🟣 PHASE 3: FEATURE BUILDING STARTED")

# -----------------------------
# STEP 1: LOAD DATA
# -----------------------------
DATA_PATH = "data/processed_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("❌ Run Phase 1 first")

df = pd.read_csv(DATA_PATH)

print("✅ Data Loaded")
print("Shape:", df.shape)


# -----------------------------
# STEP 2: LOAD TF-IDF MODEL
# -----------------------------
TFIDF_PATH = "model/tfidf.pkl"

if not os.path.exists(TFIDF_PATH):
    raise FileNotFoundError("❌ Run Phase 2 first")

tfidf = pickle.load(open(TFIDF_PATH, "rb"))

print("✅ TF-IDF model loaded")


# -----------------------------
# STEP 3: ADD TEXT LENGTH FEATURE
# -----------------------------
print("\n🧠 Adding text_length feature...")

df["journal_text"] = df["journal_text"].fillna("")
df["text_length"] = df["journal_text"].apply(len)

print("✅ text_length added")


# -----------------------------
# STEP 4: TRANSFORM TEXT
# -----------------------------
TEXT_COLUMN = "journal_text"

X_text = tfidf.transform(df[TEXT_COLUMN])

print("✅ Text transformed")
print("Text shape:", X_text.shape)


# -----------------------------
# STEP 5: SELECT METADATA FEATURES
# -----------------------------
meta_cols = [
    'sleep_hours',
    'energy_level',
    'stress_level',
    'ambience_type',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'text_length'   # 🔥 NEW FEATURE
]

# Keep only available columns
meta_cols = [col for col in meta_cols if col in df.columns]

X_meta = df[meta_cols].values

print("✅ Metadata extracted")
print("Metadata shape:", X_meta.shape)


# -----------------------------
# STEP 6: CONVERT TO SPARSE
# -----------------------------
X_meta_sparse = csr_matrix(X_meta)


# -----------------------------
# STEP 7: COMBINE FEATURES
# -----------------------------
X_final = hstack([X_text, X_meta_sparse])

print("✅ Features combined")
print("Final shape:", X_final.shape)


# -----------------------------
# STEP 8: PREPARE TARGETS
# -----------------------------
y_state = df['emotional_state']
y_intensity = df['intensity']

print("✅ Targets prepared")


# -----------------------------
# STEP 9: SAVE OUTPUT
# -----------------------------
os.makedirs("data", exist_ok=True)

# Save targets
y_state.to_csv("data/y_state.csv", index=False)
y_intensity.to_csv("data/y_intensity.csv", index=False)

# Save features
with open("data/X_final.pkl", "wb") as f:
    pickle.dump(X_final, f)

print("💾 Features and targets saved")


# -----------------------------
# FINAL
# -----------------------------
print("\n🎯 UPDATED PHASE 3 COMPLETED")

print("""
✔ TF-IDF features created
✔ Metadata features included
✔ text_length feature added
✔ Final feature matrix created
✔ Ready for improved model training
""")