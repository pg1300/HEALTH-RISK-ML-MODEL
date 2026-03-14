import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go
import numpy as np


# ── Heart models (RF + GB + XGB) ─────────────────────────────
heart_model_rf = pickle.load(open("models/heart_model_rf.pkl", "rb"))
heart_model_gb = pickle.load(open("models/heart_model_gb.pkl", "rb"))
heart_model_xgb = pickle.load(open("models/heart_model_xgb.pkl", "rb"))
heart_scaler = pickle.load(open("models/heart_scaler.pkl", "rb"))

# ── Stroke models (RF + GB + XGB + LR) ───────────────────────
stroke_model_rf = pickle.load(open("models/stroke_model_rf.pkl", "rb"))
stroke_model_gb = pickle.load(open("models/stroke_model_gb.pkl", "rb"))
stroke_model_xgb = pickle.load(open("models/stroke_model_xgb.pkl", "rb"))
stroke_model_lr = pickle.load(open("models/stroke_model_lr.pkl", "rb"))
stroke_scaler = pickle.load(open("models/stroke_scaler.pkl", "rb"))
stroke_threshold = pickle.load(open("models/stroke_threshold.pkl", "rb"))

# ── Diabetes models (GB + XGB + LR) ──────────────────────────
diabetes_model_gb = pickle.load(open("models/diabetes_model_gb.pkl", "rb"))
diabetes_model_xgb = pickle.load(open("models/diabetes_model_xgb.pkl", "rb"))
diabetes_model_lr = pickle.load(open("models/diabetes_model_lr.pkl", "rb"))
diabetes_scaler = pickle.load(open("models/diabetes_scaler.pkl", "rb"))


# ── Default baseline inputs ───────────────────────────────────
HEART_DEFAULTS = {
    "Age": 50, "Sex": 1, "ChestPainType": 1, "RestingBP": 120,
    "Cholesterol": 200, "FastingBS": 0, "RestingECG": 0,
    "MaxHR": 150, "ExerciseAngina": 0, "Oldpeak": 1.0, "ST_Slope": 1
}

STROKE_DEFAULTS = {
    "gender": 1, "age": 50, "hypertension": 0, "heart_disease": 0,
    "ever_married": 1, "work_type": 2, "Residence_type": 1,
    "avg_glucose_level": 100, "bmi": 25.0, "smoking_status": 1
}

DIABETES_DEFAULTS = {
    "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 25.0,
    "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
    "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
    "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
    "GenHlth": 3, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0,
    "Sex": 1, "Age": 7, "Education": 5, "Income": 6
}

# ── Variable ranges for each feature ─────────────────────────
HEART_RANGES = {
    "Age": (20, 100, 1),
    "RestingBP": (80, 200, 1),
    "Cholesterol": (100, 600, 5),
    "MaxHR": (60, 220, 1),
    "Oldpeak": (0.0, 6.0, 0.1)
}

STROKE_RANGES = {
    "age": (20, 100, 1),
    "avg_glucose_level": (50, 300, 5),
    "bmi": (10.0, 60.0, 0.5)
}

DIABETES_RANGES = {
    "BMI": (10.0, 60.0, 0.5),
    "MentHlth": (0, 30, 1),
    "PhysHlth": (0, 30, 1),
    "Age": (1, 13, 1),
    "GenHlth": (1, 5, 1),
    "Income": (1, 8, 1),
    "Education": (1, 6, 1)
}


def ensemble_prob(model_type, scaled):

    if model_type == "Heart Disease":
        return (
            heart_model_rf.predict_proba(scaled)[0][1] +
            heart_model_gb.predict_proba(scaled)[0][1] +
            heart_model_xgb.predict_proba(scaled)[0][1]
        ) / 3

    elif model_type == "Stroke":
        return (
            stroke_model_rf.predict_proba(scaled)[0][1] +
            stroke_model_gb.predict_proba(scaled)[0][1] +
            stroke_model_xgb.predict_proba(scaled)[0][1] +
            stroke_model_lr.predict_proba(scaled)[0][1]
        ) / 4

    else:
        return (
            diabetes_model_gb.predict_proba(scaled)[0][1] +
            diabetes_model_xgb.predict_proba(scaled)[0][1] +
            diabetes_model_lr.predict_proba(scaled)[0][1]
        ) / 3


def run_sweep(model_type, base, feature, values):

    probs = []

    for v in values:
        inputs = base.copy()
        inputs[feature] = v
        df = pd.DataFrame([inputs])

        if model_type == "Heart Disease":
            scaled = heart_scaler.transform(df)
        elif model_type == "Stroke":
            scaled = stroke_scaler.transform(df)
        else:
            scaled = diabetes_scaler.transform(df)

        probs.append(ensemble_prob(model_type, scaled) * 100)

    return probs


def sweep_chart(feature, values, probs, model_type):

    colors = []
    for p in probs:
        if p < 40:
            colors.append("green")
        elif p < 70:
            colors.append("orange")
        else:
            colors.append("red")

    fig = go.Figure()

    fig.add_hrect(y0=0, y1=40, fillcolor="green", opacity=0.05, line_width=0, annotation_text="Low Risk", annotation_position="left")
    fig.add_hrect(y0=40, y1=70, fillcolor="orange", opacity=0.05, line_width=0, annotation_text="Moderate Risk", annotation_position="left")
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.05, line_width=0, annotation_text="High Risk", annotation_position="left")

    fig.add_trace(go.Scatter(
        x=values,
        y=probs,
        mode="lines+markers",
        line=dict(color="steelblue", width=3),
        marker=dict(size=6, color=colors),
        hovertemplate=f"{feature}: %{{x}}<br>Risk: %{{y:.1f}}%<extra></extra>"
    ))

    fig.update_layout(
        title=f"How {feature} Affects {model_type} Risk",
        xaxis_title=feature,
        yaxis_title="Risk Score (%)",
        yaxis=dict(range=[0, 100]),
        height=450
    )

    return fig


def two_factor_chart(model_type, base, feature1, values1, feature2, val2_low, val2_high):

    probs_low = []
    probs_high = []

    for v in values1:
        for val2, probs in [(val2_low, probs_low), (val2_high, probs_high)]:
            inputs = base.copy()
            inputs[feature1] = v
            inputs[feature2] = val2
            df = pd.DataFrame([inputs])

            if model_type == "Heart Disease":
                scaled = heart_scaler.transform(df)
            elif model_type == "Stroke":
                scaled = stroke_scaler.transform(df)
            else:
                scaled = diabetes_scaler.transform(df)

            probs.append(ensemble_prob(model_type, scaled) * 100)

    fig = go.Figure()

    fig.add_hrect(y0=0, y1=40, fillcolor="green", opacity=0.05, line_width=0)
    fig.add_hrect(y0=40, y1=70, fillcolor="orange", opacity=0.05, line_width=0)
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.05, line_width=0)

    fig.add_trace(go.Scatter(
        x=values1,
        y=probs_low,
        mode="lines+markers",
        name=f"{feature2} = {val2_low} (Low)",
        line=dict(color="steelblue", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=values1,
        y=probs_high,
        mode="lines+markers",
        name=f"{feature2} = {val2_high} (High)",
        line=dict(color="tomato", width=3)
    ))

    fig.update_layout(
        title=f"How {feature1} Affects Risk — Comparing {feature2} Low vs High",
        xaxis_title=feature1,
        yaxis_title="Risk Score (%)",
        yaxis=dict(range=[0, 100]),
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return fig


def main():

    st.set_page_config(
        page_title="Compare - AI Health Predictor",
        layout="wide"
    )

    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    st.title("🔄 Side by Side Comparison")
    st.markdown(
        "Choose a disease and a feature to vary. The chart will show how changing "
        "that single factor — while keeping everything else fixed at a healthy baseline — "
        "shifts your predicted risk score. All predictions use the full ensemble model."
    )

    st.divider()

    model_type = st.selectbox(
        "Select Disease",
        ["Heart Disease", "Stroke", "Diabetes"]
    )

    if model_type == "Heart Disease":
        base = HEART_DEFAULTS.copy()
        ranges = HEART_RANGES
    elif model_type == "Stroke":
        base = STROKE_DEFAULTS.copy()
        ranges = STROKE_RANGES
    else:
        base = DIABETES_DEFAULTS.copy()
        ranges = DIABETES_RANGES

    st.divider()

    # ── Single factor sweep ──────────────────────────────────
    st.subheader("📈 Single Factor Analysis")
    st.markdown(
        "Select one feature and see how the risk score changes as that feature "
        "increases from its minimum to its maximum value."
    )

    feature = st.selectbox("Select Feature to Vary", list(ranges.keys()))

    low, high, step = ranges[feature]

    if isinstance(step, float):
        values = list(np.arange(low, high + step, step))
    else:
        values = list(range(low, high + 1, step))

    probs = run_sweep(model_type, base, feature, values)

    st.plotly_chart(sweep_chart(feature, values, probs, model_type), width='stretch')

    min_risk = min(probs)
    max_risk = max(probs)
    st.info(
        f"📊 **Insight:** As **{feature}** goes from {low} to {high}, "
        f"the {model_type} risk score ranges from **{min_risk:.1f}%** to **{max_risk:.1f}%** "
        f"— a difference of **{max_risk - min_risk:.1f} percentage points**."
    )

    st.divider()

    # ── Two factor comparison ────────────────────────────────
    st.subheader("🔀 Two Factor Comparison")
    st.markdown(
        "Pick a primary feature to sweep and a secondary feature to compare at two levels. "
        "This shows how a background condition changes the impact of the primary factor."
    )

    col1, col2 = st.columns(2)

    with col1:
        feature1 = st.selectbox("Primary Feature (X axis)", list(ranges.keys()), key="f1")

    with col2:
        remaining = [f for f in ranges.keys() if f != feature1]
        if remaining:
            feature2 = st.selectbox("Secondary Feature (Compare Low vs High)", remaining, key="f2")
        else:
            st.warning("Select a different primary feature to enable two factor comparison.")
            return

    low1, high1, step1 = ranges[feature1]
    low2, high2, _ = ranges[feature2]

    if isinstance(step1, float):
        values1 = list(np.arange(low1, high1 + step1, step1))
    else:
        values1 = list(range(low1, high1 + 1, step1))

    st.plotly_chart(
        two_factor_chart(model_type, base, feature1, values1, feature2, low2, high2),
        width='stretch'
    )

    st.info(
        f"📊 **Insight:** The gap between the two lines shows how much having a "
        f"**low vs high {feature2}** amplifies or reduces the effect of **{feature1}** "
        f"on your {model_type} risk."
    )

    st.divider()

    st.warning(
        "⚠️ All comparisons use a healthy baseline profile with only the selected "
        "feature(s) varying. Real-world risk depends on the combination of all factors together."
    )


if __name__ == "__main__":
    main()