# =========================================================
# PHASE 1: DATA LOADING & PREPROCESSING
# =========================================================

import pandas as pd
import os
import pickle
from sklearn.preprocessing import LabelEncoder

print("🟢 PHASE 1: DATA PREPROCESSING STARTED")

# -----------------------------
# STEP 1: LOAD DATASET
# -----------------------------
DATA_PATH = r"D:\Arvyax Technologies\Sample_arvyax_reflective_dataset.xlsx - Dataset_120.csv"   # update if needed

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("❌ Dataset not found")

df = pd.read_csv(DATA_PATH)

print("✅ Dataset Loaded Successfully")
print("Shape:", df.shape)

print("\n🔍 First 5 Rows:")
print(df.head())


# -----------------------------
# STEP 2: DROP ID COLUMN
# -----------------------------
# IMPORTANT: ID has no predictive value

if 'id' in df.columns:
    df = df.drop(columns=['id'])
    print("\n🗑 Dropped 'id' column")


# -----------------------------
# STEP 3: CHECK MISSING VALUES
# -----------------------------
print("\n🔍 Missing Values Before Cleaning:")
print(df.isnull().sum())


# -----------------------------
# STEP 4: HANDLE MISSING VALUES
# -----------------------------
print("\n🛠 Handling Missing Values...")

df.fillna({
    'sleep_hours': df['sleep_hours'].median(),
    'energy_level': df['energy_level'].median(),
    'stress_level': df['stress_level'].median(),

    'previous_day_mood': 'neutral',
    'face_emotion_hint': 'unknown',
    'ambience_type': 'unknown',
    'time_of_day': 'unknown'
}, inplace=True)

# For text column (important)
if 'journal_text' in df.columns:
    df['journal_text'] = df['journal_text'].fillna("")

print("✅ Missing Values Handled")

print("\n🔍 Missing Values After Cleaning:")
print(df.isnull().sum())


# -----------------------------
# STEP 5: ENCODE CATEGORICAL FEATURES
# -----------------------------
print("\n🔄 Encoding Categorical Features...")

cat_cols = [
    'ambience_type',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint'
]

encoders = {}

for col in cat_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

print("✅ Encoding Completed")


# -----------------------------
# STEP 6: VERIFY DATA
# -----------------------------
print("\n🔍 Processed Data Sample:")
print(df.head())


# -----------------------------
# STEP 7: SAVE PROCESSED DATA
# -----------------------------
os.makedirs("data", exist_ok=True)

processed_path = "data/processed_data.csv"
df.to_csv(processed_path, index=False)

print(f"\n💾 Processed Data Saved → {processed_path}")


# -----------------------------
# STEP 8: SAVE ENCODERS
# -----------------------------
os.makedirs("model", exist_ok=True)

encoder_path = "model/dataset_encoders.pkl"

with open(encoder_path, "wb") as f:
    pickle.dump(encoders, f)

print(f"💾 Encoders Saved → {encoder_path}")


# -----------------------------
# STEP 9: FINAL SUMMARY
# -----------------------------
print("\n🎯 PHASE 1 COMPLETED SUCCESSFULLY")

print("""
✔ ID column removed
✔ Missing values handled
✔ Categorical features encoded
✔ Clean dataset ready
✔ Encoders saved for future use
""")