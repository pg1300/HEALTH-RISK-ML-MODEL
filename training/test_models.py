import pickle
import pandas as pd

# ── Heart Model ─────────────────────────────────────────────
heart_model = pickle.load(open("../models/heart_model.pkl", "rb"))
heart_scaler = pickle.load(open("../models/heart_scaler.pkl", "rb"))

heart_input = pd.DataFrame([{
    'Age': 45,
    'Sex': 1,
    'ChestPainType': 2,
    'RestingBP': 140,
    'Cholesterol': 240,
    'FastingBS': 0,
    'RestingECG': 0,
    'MaxHR': 150,
    'ExerciseAngina': 1,
    'Oldpeak': 1.5,
    'ST_Slope': 1
}])

heart_scaled = heart_scaler.transform(heart_input)
heart_pred = heart_model.predict(heart_scaled)
heart_prob = heart_model.predict_proba(heart_scaled)[0][1]

print("=== Heart Disease Model ===")
print(f"Prediction : {'Heart Disease' if heart_pred[0] == 1 else 'No Heart Disease'}")
print(f"Probability: {heart_prob:.2%}")

print()

# ── Stroke Model ─────────────────────────────────────────────
stroke_model = pickle.load(open("../models/stroke_model.pkl", "rb"))
stroke_scaler = pickle.load(open("../models/stroke_scaler.pkl", "rb"))
stroke_threshold = pickle.load(open("../models/stroke_threshold.pkl", "rb"))

stroke_input = pd.DataFrame([{
    'gender': 1,
    'age': 67,
    'hypertension': 0,
    'heart_disease': 1,
    'ever_married': 1,
    'work_type': 2,
    'Residence_type': 1,
    'avg_glucose_level': 228.69,
    'bmi': 36.6,
    'smoking_status': 1
}])

stroke_scaled = stroke_scaler.transform(stroke_input)
stroke_prob = stroke_model.predict_proba(stroke_scaled)[0][1]
stroke_pred = int(stroke_prob >= stroke_threshold)

print("=== Stroke Model ===")
print(f"Prediction : {'Stroke Risk' if stroke_pred == 1 else 'No Stroke Risk'}")
print(f"Probability: {stroke_prob:.2%}")