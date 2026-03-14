import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import numpy as np
import pickle


def clean_data():

    data = pd.read_csv("../data/brain_stroke.csv")

    data = data[data['gender'] != 'Other']

    data['gender'] = data['gender'].map({'Male': 1, 'Female': 0})
    data['ever_married'] = data['ever_married'].map({'Yes': 1, 'No': 0})
    data['Residence_type'] = data['Residence_type'].map({'Urban': 1, 'Rural': 0})
    data['work_type'] = data['work_type'].astype('category').cat.codes
    data['smoking_status'] = data['smoking_status'].astype('category').cat.codes

    return data


def evaluate(name, model, X_test, y_test, threshold=0.3):

    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    print(f"\n--- {name} ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


def train():

    data = clean_data()

    X = data.drop("stroke", axis=1)
    y = data["stroke"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    sm = SMOTE(random_state=42)
    X_train, y_train = sm.fit_resample(X_train, y_train)

    print(f"Training set after SMOTE: {y_train.value_counts().to_dict()}")

    threshold = 0.3

    # ── Train all models ─────────────────────────────────────
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    evaluate("Random Forest", rf, X_test, y_test, threshold)

    gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
    gb.fit(X_train, y_train)
    evaluate("Gradient Boosting", gb, X_test, y_test, threshold)

    xgb = XGBClassifier(n_estimators=200, learning_rate=0.05, random_state=42, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    evaluate("XGBoost", xgb, X_test, y_test, threshold)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    evaluate("Logistic Regression", lr, X_test, y_test, threshold)

    # ── Ensemble RF + GB + XGB + LR ──────────────────────────
    ensemble_probs = (
        rf.predict_proba(X_test)[:, 1] +
        gb.predict_proba(X_test)[:, 1] +
        xgb.predict_proba(X_test)[:, 1] +
        lr.predict_proba(X_test)[:, 1]
    ) / 4

    ensemble_preds = (ensemble_probs >= threshold).astype(int)

    print("\n--- Ensemble (RF + GB + XGB + LR) ---")
    print(f"Accuracy: {accuracy_score(y_test, ensemble_preds):.2f}")
    print(classification_report(y_test, ensemble_preds, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, ensemble_preds))

    # ── Save models and scaler ───────────────────────────────
    pickle.dump(rf, open("../models/stroke_model_rf.pkl", "wb"))
    pickle.dump(gb, open("../models/stroke_model_gb.pkl", "wb"))
    pickle.dump(xgb, open("../models/stroke_model_xgb.pkl", "wb"))
    pickle.dump(lr, open("../models/stroke_model_lr.pkl", "wb"))
    pickle.dump(scaler, open("../models/stroke_scaler.pkl", "wb"))
    pickle.dump(threshold, open("../models/stroke_threshold.pkl", "wb"))

    print("\nStroke models saved.")


if __name__ == "__main__":
    train()