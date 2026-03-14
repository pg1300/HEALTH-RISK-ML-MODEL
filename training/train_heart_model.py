import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import pickle


def clean_data():

    data = pd.read_csv("../data/heart.csv")

    data['Sex'] = data['Sex'].map({'M': 1, 'F': 0})

    data['ChestPainType'] = data['ChestPainType'].map({
        'ATA': 0, 'NAP': 1, 'ASY': 2, 'TA': 3
    })

    data['RestingECG'] = data['RestingECG'].map({
        'Normal': 0, 'ST': 1, 'LVH': 2
    })

    data['ExerciseAngina'] = data['ExerciseAngina'].map({
        'N': 0, 'Y': 1
    })

    data['ST_Slope'] = data['ST_Slope'].map({
        'Up': 0, 'Flat': 1, 'Down': 2
    })

    return data


def evaluate(name, model, X_test, y_test, threshold=0.5):

    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    print(f"\n--- {name} ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


def train():

    data = clean_data()

    X = data.drop("HeartDisease", axis=1)
    y = data["HeartDisease"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # ── Train all models ─────────────────────────────────────
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    evaluate("Random Forest", rf, X_test, y_test)

    gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
    gb.fit(X_train, y_train)
    evaluate("Gradient Boosting", gb, X_test, y_test)

    xgb = XGBClassifier(n_estimators=200, learning_rate=0.05, random_state=42, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    evaluate("XGBoost", xgb, X_test, y_test)

    # ── Ensemble RF + GB + XGB ───────────────────────────────
    ensemble_probs = (
        rf.predict_proba(X_test)[:, 1] +
        gb.predict_proba(X_test)[:, 1] +
        xgb.predict_proba(X_test)[:, 1]
    ) / 3

    ensemble_preds = (ensemble_probs >= 0.5).astype(int)

    print("\n--- Ensemble (RF + GB + XGB) ---")
    print(f"Accuracy: {accuracy_score(y_test, ensemble_preds):.2f}")
    print(classification_report(y_test, ensemble_preds, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, ensemble_preds))

    # ── Save models and scaler ───────────────────────────────
    pickle.dump(rf, open("../models/heart_model_rf.pkl", "wb"))
    pickle.dump(gb, open("../models/heart_model_gb.pkl", "wb"))
    pickle.dump(xgb, open("../models/heart_model_xgb.pkl", "wb"))
    pickle.dump(scaler, open("../models/heart_scaler.pkl", "wb"))

    print("\nHeart models saved.")


if __name__ == "__main__":
    train()