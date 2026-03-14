import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import pickle


def clean_data():

    data = pd.read_csv("../data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv")
    data = data.rename(columns={'Diabetes_binary': 'Diabetes'})

    return data


def evaluate(name, model, X_test, y_test):

    y_pred = model.predict(X_test)

    print(f"\n--- {name} ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


def train():

    data = clean_data()

    X = data.drop("Diabetes", axis=1)
    y = data["Diabetes"]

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

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    evaluate("Logistic Regression", lr, X_test, y_test)

    # ── Ensemble RF + GB + XGB + LR ──────────────────────────
    ensemble_probs = (
        rf.predict_proba(X_test)[:, 1] +
        gb.predict_proba(X_test)[:, 1] +
        xgb.predict_proba(X_test)[:, 1] +
        lr.predict_proba(X_test)[:, 1]
    ) / 4

    ensemble_preds = (ensemble_probs >= 0.5).astype(int)

    print("\n--- Ensemble (RF + GB + XGB + LR) ---")
    print(f"Accuracy: {accuracy_score(y_test, ensemble_preds):.2f}")
    print(classification_report(y_test, ensemble_preds, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, ensemble_preds))

    # ── Save models and scaler ───────────────────────────────
    pickle.dump(rf, open("../models/diabetes_model_rf.pkl", "wb"))
    pickle.dump(gb, open("../models/diabetes_model_gb.pkl", "wb"))
    pickle.dump(xgb, open("../models/diabetes_model_xgb.pkl", "wb"))
    pickle.dump(lr, open("../models/diabetes_model_lr.pkl", "wb"))
    pickle.dump(scaler, open("../models/diabetes_scaler.pkl", "wb"))

    print("\nDiabetes models saved.")


if __name__ == "__main__":
    train()