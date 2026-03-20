from flask import Flask, render_template, request
import pickle
import numpy as np
from scipy.sparse import hstack, csr_matrix

app = Flask(__name__)

# -----------------------------
# LOAD MODELS
# -----------------------------
state_model = pickle.load(open("model/state_model.pkl", "rb"))
intensity_model = pickle.load(open("model/intensity_model.pkl", "rb"))

tfidf = pickle.load(open("model/tfidf.pkl", "rb"))

le_state = pickle.load(open("model/state_label_encoder.pkl", "rb"))
le_int = pickle.load(open("model/intensity_label_encoder.pkl", "rb"))

encoders = pickle.load(open("model/dataset_encoders.pkl", "rb"))


# =========================================================
# SAFE ENCODER
# =========================================================
def safe_transform(encoder, value):
    if str(value) in encoder.classes_:
        return encoder.transform([str(value)])[0]
    return 0


# =========================================================
# STEP 1: DECISION LOGIC (UPDATED)
# =========================================================
def decide_action(emotion, intensity, stress, energy, time_of_day):

    # HIGH STRESS
    if stress >= 7:
        if intensity >= 2:
            return "breathing", "now"
        else:
            return "grounding", "within_15_min"

    # LOW ENERGY
    if energy <= 3:
        if time_of_day in ["morning", "afternoon"]:
            return "light_planning", "now"
        else:
            return "rest", "tonight"

    # NEGATIVE EMOTIONS
    if emotion in ["overwhelmed", "restless", "mixed"]:
        if intensity >= 2:
            return "journaling", "now"
        else:
            return "movement", "within_15_min"

    # POSITIVE STATE
    if emotion in ["focused", "calm"]:
        if energy >= 6:
            return "deep_work", "now"
        else:
            return "light_planning", "within_15_min"

    # NEUTRAL
    if emotion in ["neutral"]:
        return "pause", "within_15_min"

    return "grounding", "within_15_min"


# =========================================================
# STEP 2: SUPPORTIVE MESSAGE
# =========================================================
def generate_message(emotion, action, intensity):

    if intensity == 2:
        tone = "slightly"
    elif intensity == 1:
        tone = "a bit"
    else:
        tone = "quite"

    return f"You seem {tone} {emotion}. Let's try {action} to improve your state."


# =========================================================
# STEP 3: UNCERTAINTY
# =========================================================
def get_uncertainty(probs):
    confidence = float(np.max(probs))
    uncertain_flag = 1 if confidence < 0.6 else 0
    return confidence, uncertain_flag


# =========================================================
# ROUTES
# =========================================================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    text = request.form["text"]
    stress = float(request.form["stress"])
    energy = float(request.form["energy"])
    time_of_day = request.form["time"]

    # Encode categorical
    time_encoded = safe_transform(encoders["time_of_day"], time_of_day)
    ambience = safe_transform(encoders["ambience_type"], "unknown")
    mood = safe_transform(encoders["previous_day_mood"], "neutral")
    face = safe_transform(encoders["face_emotion_hint"], "unknown")

    # Features
    text_length = len(text)

    X_text = tfidf.transform([text])

    meta = np.array([[0, energy, stress, ambience, time_encoded, mood, face, text_length]])
    X_meta = csr_matrix(meta)

    X_final = hstack([X_text, X_meta])

    # -----------------------------
    # PREDICTIONS
    # -----------------------------
    state_probs = state_model.predict_proba(X_final)
    state_pred = state_model.predict(X_final)
    emotion = le_state.inverse_transform(state_pred)[0]

    int_pred = intensity_model.predict(X_final)
    intensity = le_int.inverse_transform(int_pred)[0]

    # -----------------------------
    # UNCERTAINTY
    # -----------------------------
    confidence, uncertain_flag = get_uncertainty(state_probs[0])

    # -----------------------------
    # DECISION PIPELINE
    # -----------------------------
    action, timing = decide_action(
        emotion, intensity, stress, energy, time_of_day
    )

    message = generate_message(emotion, action, intensity)

    return render_template(
        "index.html",
        emotion=emotion,
        intensity=intensity,
        confidence=round(confidence, 2),
        action=action,
        timing=timing,
        message=message,
        uncertain_flag=uncertain_flag
    )


# =========================================================
# RUN APP
# =========================================================
if __name__ == "__main__":
    app.run(debug=True)