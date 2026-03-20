# =========================================================
# PHASE 7: ERROR ANALYSIS
# =========================================================

import pandas as pd
import pickle
import numpy as np
from scipy.sparse import hstack, csr_matrix

print("🧠 ERROR ANALYSIS STARTED")

# -----------------------------
# LOAD MODELS
# -----------------------------
state_model = pickle.load(open("model/state_model.pkl", "rb"))
tfidf = pickle.load(open("model/tfidf.pkl", "rb"))
le_state = pickle.load(open("model/state_label_encoder.pkl", "rb"))
encoders = pickle.load(open("model/dataset_encoders.pkl", "rb"))

# -----------------------------
# LOAD DATA (WITH LABELS)
# -----------------------------
df = pd.read_csv("data/processed_data.csv")

# -----------------------------
# PREPROCESS
# -----------------------------
df['journal_text'] = df['journal_text'].fillna("")

def safe_transform(encoder, values):
    """
    Safely transform values, handle unseen labels
    """
    classes = set(encoder.classes_)
    
    transformed = []
    
    for v in values:
        if str(v) in classes:
            transformed.append(encoder.transform([str(v)])[0])
        else:
            # unseen value → assign default (0)
            transformed.append(0)
    
    return transformed


for col, encoder in encoders.items():
    if col in df.columns:
        df[col] = safe_transform(encoder, df[col].astype(str))

df["text_length"] = df["journal_text"].apply(len)

# -----------------------------
# FEATURES
# -----------------------------
X_text = tfidf.transform(df["journal_text"])

meta_cols = [
    'sleep_hours',
    'energy_level',
    'stress_level',
    'ambience_type',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'text_length'
]

meta_cols = [col for col in meta_cols if col in df.columns]

X_meta = csr_matrix(df[meta_cols].values)
X_final = hstack([X_text, X_meta])

# -----------------------------
# PREDICTIONS
# -----------------------------
probs = state_model.predict_proba(X_final)
preds = state_model.predict(X_final)

pred_labels = le_state.inverse_transform(preds)

# -----------------------------
# BUILD RESULT TABLE
# -----------------------------
results = []

for i in range(len(df)):

    confidence = np.max(probs[i])

    results.append({
        "text": df.iloc[i]["journal_text"],
        "actual": df.iloc[i]["emotional_state"],
        "predicted": pred_labels[i],
        "confidence": round(confidence, 3)
    })

res_df = pd.DataFrame(results)

# -----------------------------
# FILTER WRONG PREDICTIONS
# -----------------------------
errors = res_df[res_df["actual"] != res_df["predicted"]]

print("\n❌ Total Errors:", len(errors))

# Save errors
errors.to_csv("error_cases.csv", index=False)

print("📁 Saved → error_cases.csv")


# -----------------------------
# SHOW SAMPLE ERRORS
# -----------------------------
print("\n🔍 Sample Errors:\n")

print(errors.head(10))