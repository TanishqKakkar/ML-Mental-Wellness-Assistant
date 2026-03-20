# 🧠 ArvyaX AI Mental Wellness Assistant

## 🚀 Overview

This project is an **AI-powered mental wellness assistant** that goes beyond simple prediction.

It is designed to:

- Understand human emotional state from messy journal inputs  
- Predict emotional intensity  
- Handle uncertainty in predictions  
- Make intelligent decisions (what to do + when)  
- Guide users toward better mental states  

This system simulates a **real-world AI assistant**, not just a classification model.

---

# 🎯 Key Features

## 🧠 Emotion Prediction
- Predicts emotional state from journal text + metadata  
- Classes: calm, focused, neutral, overwhelmed, restless, mixed  

---

## 🔥 Intensity Prediction
- Predicts intensity using 3-level classification:
  - Low
  - Medium
  - High  

---

## ⚙️ Decision Engine
Based on:
- Emotion  
- Intensity  
- Stress  
- Energy  
- Time of day  

The system decides:

👉 What to do (breathing, journaling, deep work, rest, etc.)  
👉 When to do it (now, within_15_min, tonight, etc.)

---

## ⚠️ Uncertainty Modeling
- Confidence score (0–1)
- Uncertain flag (0/1)

👉 Helps avoid overconfident predictions

---

## 💬 AI Supportive Message
- Generates human-like suggestions  
- Improves user experience  

---

## 🌐 Web UI (Flask App)
- Interactive frontend  
- Real-time predictions  
- Clean modern interface  

---

# 🏗️ System Architecture

User Input (Text + Metadata)
↓
TF-IDF Vectorization
↓
ML Models (XGBoost & Random Forest)
↓
Uncertainty Module
↓
Decision Engine
↓
Action + Timing + Message
↓
Flask Web UI

---

# 📁 Project Structure

ARVYAX TECHNOLOGIES/
│
├── data/ # Dataset files
├── model/ # Trained models
├── templates/ # HTML UI
│
├── app.py # Flask UI
├── testing.py # Test pipeline
│
├── pre_processing.py # Data cleaning
├── tf_idf.py # Text vectorization
├── combining_features.py # Feature engineering
│
├── model_xg.py # xgboost model
├── random_forest.py # Alternative model

I have tried  on both the model but the accuracy with xgboost is more than the random forest.

├── decision_engine.py # Action logic
├── uncertainity.py # Confidence model
│
├── correlation_analysis.py # Feature analysis
├── error_analysis.py # Error detection
├── error_cases.csv # Failure cases
├── error.md # Error explanation
│
├── edge_device.md # Deployment explanation
├── read_me.md # Documentation

---

# ⚙️ Technologies Used

- Python
- Scikit-learn
- XGBoost
- Random Forest
- Flask
- Pandas / NumPy
- HTML / CSS

---

# 🚀 How to Run

## 1. Install dependencies

```bash
pip install flask scikit-learn xgboost pandas numpy
2. Run UI
python app.py
3. Open in browser
http://127.0.0.1:5000
4. Test system

Input:

Journal text

Stress

Energy

Time

Output:

Emotion

Intensity

Confidence

Recommendation

🧠 System Flow
Input → TF-IDF → Model → Uncertainty → Decision Engine → UI
📊 Features

Emotion prediction

Intensity prediction

Decision engine

Uncertainty handling

Real-time UI

🔍 Insights

Handles noisy human input

Works with missing/ambiguous data

Provides actionable guidance

🚀 Future Scope

Add BERT models

Mobile deployment

Voice + face input

Personalized recommendations