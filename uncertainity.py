# =========================================================
# PHASE 6: UNCERTAINTY MODELING
# =========================================================

import pickle
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix

print("🧠 PHASE 6: UNCERTAINTY MODELING STARTED")

# -----------------------------
# LOAD MODELS
# -----------------------------
state_model = pickle.load(open("model/state_model.pkl", "rb"))
intensity_model = pickle.load(open("model/intensity_model.pkl", "rb"))

tfidf = pickle.load(open("model/tfidf.pkl", "rb"))

le_state = pickle.load(open("model/state_label_encoder.pkl", "rb"))
le_int = pickle.load(open("model/intensity_label_encoder.pkl", "rb"))

encoders = pickle.load(open("model/dataset_encoders.pkl", "rb"))

print("✅ Models Loaded")


# -----------------------------
# UNCERTAINTY FUNCTION
# -----------------------------
def get_uncertainty(probs, threshold=0.6):
    """
    Returns confidence and uncertainty flag
    """
    confidence = float(np.max(probs))
    uncertain_flag = 1 if confidence < threshold else 0
    return confidence, uncertain_flag


# -----------------------------
# LOAD TEST DATA
# -----------------------------
df = pd.read_csv("arvyax_test_inputs_120.xlsx - Sheet1.csv")

print("✅ Test Data Loaded")


# -----------------------------
# PREPROCESSING
# -----------------------------
df.fillna({
    'sleep_hours': df['sleep_hours'].median(),
    'energy_level': df['energy_level'].median(),
    'stress_level': df['stress_level'].median(),
    'previous_day_mood': 'neutral',
    'face_emotion_hint': 'unknown',
    'ambience_type': 'unknown',
    'time_of_day': 'unknown'
}, inplace=True)

df['journal_text'] = df['journal_text'].fillna("")

# Encode categorical features
for col, encoder in encoders.items():
    if col in df.columns:
        df[col] = encoder.transform(df[col].astype(str))

# Add text length
df["text_length"] = df["journal_text"].apply(len)


# -----------------------------
# FEATURE BUILDING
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
print("🔮 Making predictions...")

# Emotion probabilities
state_probs = state_model.predict_proba(X_final)
state_preds = state_model.predict(X_final)

# Intensity predictions
int_preds = intensity_model.predict(X_final)

# Decode
state_labels = le_state.inverse_transform(state_preds)
int_labels = le_int.inverse_transform(int_preds)


# -----------------------------
# APPLY UNCERTAINTY
# -----------------------------
results = []

for i in range(len(df)):

    confidence, uncertain_flag = get_uncertainty(state_probs[i])

    results.append({
        "id": df.iloc[i]["id"],
        "predicted_state": state_labels[i],
        "predicted_intensity": int_labels[i],
        "confidence": round(confidence, 3),
        "uncertain_flag": uncertain_flag
    })


# -----------------------------
# SAVE OUTPUT
# -----------------------------
output_df = pd.DataFrame(results)

output_df.to_csv("uncertainty_output.csv", index=False)

print("\n🎯 Uncertainty results saved → uncertainty_output.csv")


# -----------------------------
# SUMMARY
# -----------------------------
print("""
✔ Confidence score computed
✔ Uncertain predictions flagged
✔ System now aware of its limitations
✔ Ready for real-world deployment
""")