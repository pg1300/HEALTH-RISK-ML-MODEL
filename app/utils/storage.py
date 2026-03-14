import json
import os
from datetime import datetime

HISTORY_FILE = "data/history.json"


def load_history():
    """Load all saved predictions from the JSON file."""
    if not os.path.exists(HISTORY_FILE):
        return {}
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_prediction(username, model_type, prob, pred):
    """Save a single prediction to the history file under the username."""
    history = load_history()

    if username not in history:
        history[username] = []

    history[username].append({
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "disease": model_type,
        "probability": round(prob * 100, 2),
        "prediction": "High Risk" if pred == 1 else "Low Risk"
    })

    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)

    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def delete_user_history(username):
    """Delete all predictions for a specific user."""
    history = load_history()
    if username in history:
        del history[username]
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)


def get_user_history(username):
    """Return all predictions for a specific user."""
    history = load_history()
    return history.get(username, [])