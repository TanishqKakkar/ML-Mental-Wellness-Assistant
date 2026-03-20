# =========================================================
# PHASE 5: DECISION ENGINE (FULL VERSION)
# =========================================================

import pickle
import pandas as pd
import numpy as np

# -----------------------------
# LOAD MODELS (OPTIONAL USE)
# -----------------------------
# Uncomment if you want full pipeline integration

# state_model = pickle.load(open("model/state_model.pkl", "rb"))
# intensity_model = pickle.load(open("model/intensity_model.pkl", "rb"))
# tfidf = pickle.load(open("model/tfidf.pkl", "rb"))
# le_state = pickle.load(open("model/state_label_encoder.pkl", "rb"))
# le_int = pickle.load(open("model/intensity_label_encoder.pkl", "rb"))


# =========================================================
# STEP 1: DECISION LOGIC
# =========================================================

def decide_action(emotion, intensity, stress, energy, time_of_day):
    """
    Returns:
    what_to_do, when_to_do
    """

    # -----------------------------
    # HIGH STRESS (PRIORITY)
    # -----------------------------
    if stress >= 7:
        if intensity >= 2:
            return "breathing", "now"
        else:
            return "grounding", "within_15_min"

    # -----------------------------
    # LOW ENERGY
    # -----------------------------
    if energy <= 3:
        if time_of_day in ["morning", "afternoon"]:
            return "light_planning", "now"
        else:
            return "rest", "tonight"

    # -----------------------------
    # NEGATIVE / UNSTABLE EMOTIONS
    # -----------------------------
    if emotion in ["overwhelmed", "restless", "mixed"]:
        if intensity >= 2:
            return "journaling", "now"
        else:
            return "movement", "within_15_min"

    # -----------------------------
    # POSITIVE / FOCUSED STATE
    # -----------------------------
    if emotion in ["focused", "calm"]:
        if energy >= 6:
            return "deep_work", "now"
        else:
            return "light_planning", "within_15_min"

    # -----------------------------
    # MODERATE / NEUTRAL CASE
    # -----------------------------
    if emotion in ["neutral"]:
        return "pause", "within_15_min"

    # -----------------------------
    # DEFAULT FALLBACK
    # -----------------------------
    return "grounding", "within_15_min"


# =========================================================
# STEP 2: SUPPORTIVE MESSAGE (BONUS)
# =========================================================

def generate_message(emotion, action, intensity):
    """
    Generate human-like supportive message
    """

    if intensity == 2:
        tone = "slightly"
    elif intensity == 1:
        tone = "a bit"
    else:
        tone = "quite"

    return f"You seem {tone} {emotion}. Let's try {action} to improve your state."


# =========================================================
# STEP 3: FINAL DECISION PIPELINE
# =========================================================

def decision_pipeline(emotion, intensity, stress, energy, time_of_day):
    """
    Full decision system
    """

    action, timing = decide_action(
        emotion, intensity, stress, energy, time_of_day
    )

    message = generate_message(emotion, action, intensity)

    return {
        "what_to_do": action,
        "when_to_do": timing,
        "message": message
    }


# =========================================================
# STEP 4: OPTIONAL FULL ML PIPELINE (ADVANCED)
# =========================================================

def full_pipeline(journal_text, stress, energy, time_of_day):
    """
    OPTIONAL: End-to-end pipeline
    """

    # Transform text
    X_text = tfidf.transform([journal_text])

    # Create metadata
    text_length = len(journal_text)

    meta = np.array([[stress, energy, text_length]])
    
    from scipy.sparse import hstack, csr_matrix
    X_meta = csr_matrix(meta)

    X_final = hstack([X_text, X_meta])

    # Predict emotion
    emotion_pred = state_model.predict(X_final)
    emotion = le_state.inverse_transform(emotion_pred)[0]

    # Predict intensity
    intensity_pred = intensity_model.predict(X_final)
    intensity = le_int.inverse_transform(intensity_pred)[0]

    # Decision
    result = decision_pipeline(emotion, intensity, stress, energy, time_of_day)

    result["predicted_emotion"] = emotion
    result["predicted_intensity"] = intensity

    return result


# =========================================================
# STEP 5: TEST EXAMPLE
# =========================================================

if __name__ == "__main__":

    print("\n🧪 TESTING DECISION ENGINE\n")

    # Example input
    emotion = "overwhelmed"
    intensity = 2
    stress = 8
    energy = 3
    time_of_day = "morning"

    result = decision_pipeline(
        emotion, intensity, stress, energy, time_of_day
    )

    print("Input:")
    print(f"Emotion: {emotion}, Intensity: {intensity}")
    print(f"Stress: {stress}, Energy: {energy}, Time: {time_of_day}")

    print("\nOutput:")
    print(result)