# =========================================================
# PHASE 2: TEXT PROCESSING (TF-IDF)
# =========================================================

import pandas as pd
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

print("🔵 PHASE 2: TEXT PROCESSING STARTED")

# -----------------------------
# STEP 1: LOAD PROCESSED DATA
# -----------------------------
DATA_PATH = "data/processed_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("❌ Run Phase 1 first")

df = pd.read_csv(DATA_PATH)

print("✅ Data Loaded")
print("Shape:", df.shape)


# -----------------------------
# STEP 2: PREPARE TEXT COLUMN
# -----------------------------
TEXT_COLUMN = "journal_text"

if TEXT_COLUMN not in df.columns:
    raise ValueError("❌ journal_text column not found")

# Ensure no nulls
df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("")

print("✅ Text column ready")


# -----------------------------
# STEP 3: CREATE TF-IDF VECTORIZER
# -----------------------------
print("\n🛠 Creating TF-IDF vectorizer...")

tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1,2),
    stop_words='english',
    min_df=2,
    max_df=0.9
)


# -----------------------------
# STEP 4: FIT + TRANSFORM TEXT
# -----------------------------
print("🔄 Transforming text...")

X_text = tfidf.fit_transform(df[TEXT_COLUMN])

print("✅ Text vectorization complete")
print("Text feature shape:", X_text.shape)


# -----------------------------
# STEP 5: SAVE TF-IDF MODEL
# -----------------------------
os.makedirs("model", exist_ok=True)

tfidf_path = "model/tfidf.pkl"

with open(tfidf_path, "wb") as f:
    pickle.dump(tfidf, f)

print(f"💾 TF-IDF model saved → {tfidf_path}")


# -----------------------------
# STEP 6: SAVE FEATURE NAMES
# -----------------------------
feature_names = tfidf.get_feature_names_out()

feature_path = "model/tfidf_features.pkl"

with open(feature_path, "wb") as f:
    pickle.dump(feature_names, f)

print(f"💾 Feature names saved → {feature_path}")


# -----------------------------
# STEP 7: FINAL SUMMARY
# -----------------------------
print("\n🎯 PHASE 2 COMPLETED SUCCESSFULLY")

print(f"""
✔ Text converted into TF-IDF vectors
✔ Total features created: {len(feature_names)}
✔ TF-IDF model saved for prediction
✔ Feature names saved for analysis
""")