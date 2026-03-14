import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import shap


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

# ── Dataset averages for population comparison ───────────────
HEART_AVG = {
    'Age': 53.51, 'Sex': 0.79, 'ChestPainType': 1.45,
    'RestingBP': 132.4, 'Cholesterol': 198.8, 'FastingBS': 0.23,
    'RestingECG': 0.6, 'MaxHR': 136.81, 'ExerciseAngina': 0.4,
    'Oldpeak': 0.89, 'ST_Slope': 0.64
}

STROKE_AVG = {
    'gender': 0.41, 'age': 42.87, 'hypertension': 0.09,
    'heart_disease': 0.05, 'ever_married': 0.65, 'work_type': 2.17,
    'Residence_type': 0.51, 'avg_glucose_level': 105.3,
    'bmi': 28.89, 'smoking_status': 1.38
}

DIABETES_AVG = {
    'HighBP': 0.56, 'HighChol': 0.53, 'CholCheck': 0.98,
    'BMI': 29.86, 'Smoker': 0.48, 'Stroke': 0.06,
    'HeartDiseaseorAttack': 0.15, 'PhysActivity': 0.7,
    'Fruits': 0.61, 'Veggies': 0.79, 'HvyAlcoholConsump': 0.04,
    'AnyHealthcare': 0.95, 'NoDocbcCost': 0.09, 'GenHlth': 2.84,
    'MentHlth': 3.75, 'PhysHlth': 5.81, 'DiffWalk': 0.25,
    'Sex': 0.46, 'Age': 8.58, 'Education': 4.92, 'Income': 5.7
}

# ── Risk reduction tips per feature ──────────────────────────
HEART_TIPS = {
    'Age': "Age is not modifiable, but staying physically active and having regular cardiac checkups becomes increasingly important as you get older.",
    'Sex': "Biological sex is not modifiable. However, being aware of gender-specific risk factors helps with early detection and prevention.",
    'ChestPainType': "If you experience chest pain, consult a cardiologist promptly. Typical angina in particular warrants immediate medical evaluation.",
    'RestingBP': "Your resting blood pressure is elevated. Reducing salt intake, exercising regularly, managing stress, and taking prescribed medication can help lower it.",
    'Cholesterol': "High cholesterol can be reduced through a low-saturated-fat diet, regular aerobic exercise, and cholesterol-lowering medication if prescribed by your doctor.",
    'FastingBS': "Elevated fasting blood sugar may indicate diabetes or prediabetes. Reducing sugar and refined carbohydrate intake and increasing physical activity can help.",
    'RestingECG': "An abnormal ECG warrants further cardiac investigation. Speak to a cardiologist about a stress test or echocardiogram.",
    'MaxHR': "A low maximum heart rate can indicate poor cardiovascular fitness. Gradual aerobic exercise such as walking, cycling, or swimming can improve it over time.",
    'ExerciseAngina': "Exercise-induced chest pain is a serious warning sign of reduced blood flow to the heart. Seek immediate medical evaluation.",
    'Oldpeak': "An elevated ST depression score suggests the heart is under stress during exercise. A cardiologist should evaluate this with a stress test.",
    'ST_Slope': "A flat or downward ST slope is associated with higher cardiac risk. This finding should be discussed with a cardiologist as soon as possible."
}

STROKE_TIPS = {
    'gender': "Gender is not modifiable. Women should be aware of additional stroke risk factors such as hormonal contraceptives and pregnancy-related conditions.",
    'age': "Age is not modifiable, but regular blood pressure monitoring, healthy diet, and exercise become increasingly important with age.",
    'hypertension': "Hypertension is the leading cause of stroke. Take prescribed medication consistently, reduce salt intake, exercise regularly, and monitor your blood pressure at home.",
    'heart_disease': "Heart disease significantly raises stroke risk. Work with your cardiologist to manage your condition and reduce clot-related risks.",
    'ever_married': "This is a demographic indicator. Focus on controllable risk factors such as blood pressure, diet, and activity level.",
    'work_type': "Work type is a lifestyle indicator. If your work is highly sedentary or stressful, incorporating regular breaks, movement, and stress management can help.",
    'Residence_type': "Residence type reflects lifestyle and healthcare access. If in a rural area, ensure regular checkups and access to emergency services.",
    'avg_glucose_level': "High glucose levels raise stroke risk significantly. Reducing sugar intake, exercising regularly, and monitoring blood sugar levels are important steps.",
    'bmi': "A high BMI increases stroke risk. Even a modest weight reduction of 5–10% through diet and regular exercise can meaningfully lower your risk.",
    'smoking_status': "Smoking is one of the most significant modifiable stroke risk factors. Quitting smoking — even after years — rapidly reduces stroke risk. Seek support from a healthcare provider."
}

DIABETES_TIPS = {
    'HighBP': "High blood pressure and diabetes are closely linked. Monitor your blood pressure regularly, reduce salt intake, and follow your doctor's treatment plan.",
    'HighChol': "High cholesterol combined with diabetes significantly raises cardiovascular risk. A low-fat diet, regular exercise, and medication if prescribed can help.",
    'CholCheck': "Regular cholesterol checks are important for early detection. Ensure you have a check at least every 5 years, or more frequently if advised.",
    'BMI': "BMI is one of the strongest predictors of type 2 diabetes. Losing even 5–7% of body weight through diet and exercise can significantly reduce your risk.",
    'Smoker': "Smoking increases insulin resistance and raises diabetes risk. Quitting smoking improves blood sugar control and overall metabolic health.",
    'Stroke': "A history of stroke and diabetes are closely linked through shared risk factors. Managing blood pressure, glucose, and weight is essential.",
    'HeartDiseaseorAttack': "Heart disease and diabetes share many risk factors. A comprehensive approach to diet, exercise, and medication management is critical.",
    'PhysActivity': "Physical inactivity is a major diabetes risk factor. Aim for at least 150 minutes of moderate activity per week — even brisk walking makes a significant difference.",
    'Fruits': "Eating fruit daily provides fibre and nutrients that help regulate blood sugar. Aim for whole fruits rather than juices.",
    'Veggies': "Daily vegetable consumption helps regulate blood sugar and supports a healthy weight. Aim for at least 3–5 servings per day.",
    'HvyAlcoholConsump': "Heavy alcohol consumption impairs glucose metabolism. Reducing alcohol intake to recommended levels can improve insulin sensitivity.",
    'AnyHealthcare': "Lack of healthcare access can delay diabetes diagnosis and management. Explore available community health services and low-cost clinics.",
    'NoDocbcCost': "Avoiding doctor visits due to cost can delay critical care. Look into government health programmes, community clinics, or subsidised care options.",
    'GenHlth': "Poor self-rated health is strongly linked to diabetes risk. Focus on improving sleep, diet, physical activity, and stress management.",
    'MentHlth': "Poor mental health raises blood sugar through stress hormones. Consider speaking to a counsellor or therapist alongside physical health management.",
    'PhysHlth': "Frequent poor physical health days may indicate underlying conditions. Regular medical checkups can help identify and address contributing factors.",
    'DiffWalk': "Difficulty walking is associated with obesity and poor physical health. Low-impact exercises such as swimming or seated exercises can help.",
    'Sex': "Gender influences diabetes risk differently. Women with a history of gestational diabetes face higher lifetime risk and should monitor blood sugar regularly.",
    'Age': "Diabetes risk increases significantly after 45. Regular blood sugar screening is recommended from this age onwards.",
    'Education': "Lower education level is linked to reduced health literacy. Accessing community health education programmes can help with prevention and management.",
    'Income': "Lower income is associated with reduced access to healthy food and healthcare. Community food programmes and subsidised health services can help bridge this gap."
}

# ── What-if scenarios per disease ────────────────────────────
HEART_SCENARIOS = [
    {"label": "💊 What if my BP was normal (120)?", "changes": {"RestingBP": 120}},
    {"label": "🥗 What if my cholesterol was healthy (180)?", "changes": {"Cholesterol": 180}},
    {"label": "🏃 What if I had no exercise angina?", "changes": {"ExerciseAngina": 0}},
    {"label": "📈 What if my ST slope was upward?", "changes": {"ST_Slope": 0}},
    {"label": "💓 What if my oldpeak was normal (0)?", "changes": {"Oldpeak": 0.0}},
]

STROKE_SCENARIOS = [
    {"label": "🚬 What if I quit smoking?", "changes": {"smoking_status": 1}},
    {"label": "⚖️ What if my BMI was healthy (25)?", "changes": {"bmi": 25.0}},
    {"label": "🍬 What if my glucose was normal (90)?", "changes": {"avg_glucose_level": 90.0}},
    {"label": "🩺 What if I had no hypertension?", "changes": {"hypertension": 0}},
    {"label": "❤️ What if I had no heart disease?", "changes": {"heart_disease": 0}},
]

DIABETES_SCENARIOS = [
    {"label": "🏃 What if I exercised daily?", "changes": {"PhysActivity": 1}},
    {"label": "⚖️ What if my BMI was healthy (25)?", "changes": {"BMI": 25.0}},
    {"label": "🚬 What if I quit smoking?", "changes": {"Smoker": 0}},
    {"label": "🩺 What if I had no high BP?", "changes": {"HighBP": 0}},
    {"label": "🥦 What if I ate fruit and veg daily?", "changes": {"Fruits": 1, "Veggies": 1}},
]

# ── Initialise session state ─────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []


def extract_shap(sv):
    if isinstance(sv, list):
        return sv[1]
    if sv.ndim == 3:
        return sv[:, :, 1]
    return sv


def extract_base(base):
    if isinstance(base, (list, np.ndarray)):
        base = np.array(base).flatten()
        return float(base[1]) if len(base) > 1 else float(base[0])
    return float(base)


def get_shap_values(model_type, df):

    if model_type == "Heart Disease":

        exp_rf = shap.TreeExplainer(heart_model_rf)
        exp_gb = shap.TreeExplainer(heart_model_gb)
        exp_xgb = shap.TreeExplainer(heart_model_xgb)

        sv_rf = extract_shap(exp_rf.shap_values(df))
        sv_gb = extract_shap(exp_gb.shap_values(df))
        sv_xgb = extract_shap(exp_xgb.shap_values(df))

        avg_shap = (sv_rf + sv_gb + sv_xgb) / 3
        base_value = (
            extract_base(exp_rf.expected_value) +
            extract_base(exp_gb.expected_value) +
            extract_base(exp_xgb.expected_value)
        ) / 3

    elif model_type == "Stroke":

        exp_rf = shap.TreeExplainer(stroke_model_rf)
        exp_gb = shap.TreeExplainer(stroke_model_gb)
        exp_xgb = shap.TreeExplainer(stroke_model_xgb)

        sv_rf = extract_shap(exp_rf.shap_values(df))
        sv_gb = extract_shap(exp_gb.shap_values(df))
        sv_xgb = extract_shap(exp_xgb.shap_values(df))

        avg_shap = (sv_rf + sv_gb + sv_xgb) / 3
        base_value = (
            extract_base(exp_rf.expected_value) +
            extract_base(exp_gb.expected_value) +
            extract_base(exp_xgb.expected_value)
        ) / 3

    else:

        exp_gb = shap.TreeExplainer(diabetes_model_gb)
        exp_xgb = shap.TreeExplainer(diabetes_model_xgb)

        sv_gb = extract_shap(exp_gb.shap_values(df))
        sv_xgb = extract_shap(exp_xgb.shap_values(df))

        avg_shap = (sv_gb + sv_xgb) / 2
        base_value = (
            extract_base(exp_gb.expected_value) +
            extract_base(exp_xgb.expected_value)
        ) / 2

    return avg_shap[0], base_value


def run_scenario(model_type, base_inputs, changes):
    """Apply scenario changes to base inputs and return new probability."""

    scenario_inputs = base_inputs.copy()
    scenario_inputs.update(changes)
    df = pd.DataFrame([scenario_inputs])

    if model_type == "Heart Disease":
        scaled = heart_scaler.transform(df)
        prob = (
            heart_model_rf.predict_proba(scaled)[0][1] +
            heart_model_gb.predict_proba(scaled)[0][1] +
            heart_model_xgb.predict_proba(scaled)[0][1]
        ) / 3

    elif model_type == "Stroke":
        scaled = stroke_scaler.transform(df)
        prob = (
            stroke_model_rf.predict_proba(scaled)[0][1] +
            stroke_model_gb.predict_proba(scaled)[0][1] +
            stroke_model_xgb.predict_proba(scaled)[0][1] +
            stroke_model_lr.predict_proba(scaled)[0][1]
        ) / 4

    else:
        scaled = diabetes_scaler.transform(df)
        prob = (
            diabetes_model_gb.predict_proba(scaled)[0][1] +
            diabetes_model_xgb.predict_proba(scaled)[0][1] +
            diabetes_model_lr.predict_proba(scaled)[0][1]
        ) / 3

    return prob


def whatif_chart(scenarios_results, current_prob):
    """Bar chart comparing current risk vs each scenario risk."""

    labels = ["Current Risk"] + [s["label"] for s in scenarios_results]
    values = [current_prob * 100] + [s["prob"] * 100 for s in scenarios_results]
    colors = []

    for v in values:
        if v < 40:
            colors.append("#2ca02c")
        elif v < 70:
            colors.append("#ff7f0e")
        else:
            colors.append("#d62728")

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside"
    ))

    fig.add_vline(
        x=current_prob * 100,
        line_width=2,
        line_dash="dash",
        line_color="black",
        annotation_text="Current",
        annotation_position="top"
    )

    fig.update_layout(
        title="How Would These Changes Affect Your Risk?",
        xaxis_title="Risk Score (%)",
        xaxis=dict(range=[0, 110]),
        height=400
    )

    st.plotly_chart(fig, width='stretch')


def generate_tips(model_type, shap_vals, feature_names):

    tips_dict = {
        "Heart Disease": HEART_TIPS,
        "Stroke": STROKE_TIPS,
        "Diabetes": DIABETES_TIPS
    }[model_type]

    df_shap = pd.DataFrame({
        "Feature": feature_names,
        "SHAP": shap_vals
    })

    top_features = (
        df_shap[df_shap["SHAP"] > 0]
        .sort_values("SHAP", ascending=False)
        .head(3)["Feature"]
        .tolist()
    )

    tips = []
    for feature in top_features:
        if feature in tips_dict:
            tips.append((feature, tips_dict[feature]))

    return tips


def generate_summary(model_type, pred, prob, shap_vals, feature_names, input_data):

    risk_label = "high risk" if pred == 1 else "low risk"
    prob_pct = f"{prob * 100:.1f}%"

    df_shap = pd.DataFrame({
        "Feature": feature_names,
        "SHAP": shap_vals,
        "Value": list(input_data.values())
    })

    top_positive = df_shap[df_shap["SHAP"] > 0].sort_values("SHAP", ascending=False).head(3)
    top_negative = df_shap[df_shap["SHAP"] < 0].sort_values("SHAP").head(2)

    summary = (
        f"Based on the provided inputs, the model assessed a **{risk_label}** "
        f"of **{model_type.lower()}** with a predicted risk score of **{prob_pct}**. "
    )

    if not top_positive.empty:
        drivers = []
        for _, row in top_positive.iterrows():
            drivers.append(f"**{row['Feature']}** (value: {row['Value']})")
        summary += (
            f"The main factors driving this result upward "
            f"were {', '.join(drivers)}. "
        )

    if not top_negative.empty:
        reducers = []
        for _, row in top_negative.iterrows():
            reducers.append(f"**{row['Feature']}** (value: {row['Value']})")
        summary += (
            f"On the other hand, "
            f"{', '.join(reducers)} helped reduce the predicted risk. "
        )

    if pred == 1:
        summary += (
            f"Given this result, it is strongly recommended to consult a qualified "
            f"healthcare professional for a thorough clinical evaluation. "
            f"This prediction is a screening indicator and not a diagnosis."
        )
    else:
        summary += (
            f"While this result is reassuring, maintaining a healthy lifestyle "
            f"and regular medical checkups remains important for long-term wellbeing. "
            f"This prediction is a screening indicator and not a diagnosis."
        )

    return summary


def shap_chart(shap_values, feature_names, input_data, base_value):

    df_shap = pd.DataFrame({
        "Feature": feature_names,
        "SHAP": shap_values,
        "Value": list(input_data.values())
    }).sort_values("SHAP")

    colors = ["#d73027" if v > 0 else "#4575b4" for v in df_shap["SHAP"]]

    labels = [
        f"{row['Feature']} = {row['Value']}"
        for _, row in df_shap.iterrows()
    ]

    fig = go.Figure(go.Bar(
        x=df_shap["SHAP"],
        y=labels,
        orientation="h",
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>SHAP value: %{x:.4f}<extra></extra>"
    ))

    fig.add_vline(x=0, line_width=1, line_color="black")

    fig.update_layout(
        title="Why did the model make this prediction?",
        xaxis_title="SHAP Value (impact on risk score)",
        height=500
    )

    st.plotly_chart(fig, width='stretch')

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🔴 Top risk-increasing factors:**")
        top_pos = df_shap[df_shap["SHAP"] > 0].tail(3)
        for _, row in top_pos.iloc[::-1].iterrows():
            st.markdown(f"- **{row['Feature']}** = {row['Value']} (+{row['SHAP']:.4f})")

    with col2:
        st.markdown("**🔵 Top risk-reducing factors:**")
        top_neg = df_shap[df_shap["SHAP"] < 0].head(3)
        for _, row in top_neg.iterrows():
            st.markdown(f"- **{row['Feature']}** = {row['Value']} ({row['SHAP']:.4f})")


def get_confidence_interval(rf_model, gb_model, scaled_input):

    rf_tree_probs = [
        tree.predict_proba(scaled_input)[0][1]
        for tree in rf_model.estimators_
    ]

    gb_staged = list(gb_model.staged_predict_proba(scaled_input))
    gb_tree_probs = [stage[0][1] for stage in gb_staged]

    all_probs = rf_tree_probs + gb_tree_probs

    low = float(np.percentile(all_probs, 10))
    high = float(np.percentile(all_probs, 90))

    return low, high


def risk_gauge(prob, low, high):

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        title={'text': "Risk Score"},
        gauge={
            'axis': {'range': [0, 100]},
            'steps': [
                {'range': [0, 40], 'color': "green"},
                {'range': [40, 70], 'color': "orange"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': round(prob * 100, 1)
            }
        }
    ))

    st.plotly_chart(fig, width='stretch')

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="Lower Bound (10th percentile)", value=f"{low * 100:.1f}%")

    with col2:
        st.metric(label="Predicted Risk", value=f"{prob * 100:.1f}%")

    with col3:
        st.metric(label="Upper Bound (90th percentile)", value=f"{high * 100:.1f}%")

    interval_width = (high - low) * 100
    if interval_width < 15:
        st.success(f"✅ Narrow confidence interval ({interval_width:.1f}%) — the models are in strong agreement.")
    elif interval_width < 30:
        st.warning(f"⚠️ Moderate confidence interval ({interval_width:.1f}%) — some uncertainty in this prediction.")
    else:
        st.error(f"❌ Wide confidence interval ({interval_width:.1f}%) — high uncertainty. Treat this result with caution.")


def feature_chart(features, importances):

    df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    }).sort_values("Importance")

    fig = go.Figure(go.Bar(
        x=df["Importance"],
        y=df["Feature"],
        orientation="h"
    ))

    fig.update_layout(title="Feature Importance (Ensemble Average)")

    st.plotly_chart(fig, width='stretch')


def population_comparison(user_data, avg_data):

    features = list(user_data.keys())
    user_values = list(user_data.values())
    avg_values = [avg_data[f] for f in features]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Your Profile",
        x=features,
        y=user_values,
        marker_color="steelblue"
    ))

    fig.add_trace(go.Bar(
        name="Average Patient",
        x=features,
        y=avg_values,
        marker_color="lightcoral"
    ))

    fig.update_layout(
        title="Your Profile vs Average Patient in Dataset",
        barmode="group",
        xaxis={"tickangle": -45},
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, width='stretch')


def risk_history_chart():

    if len(st.session_state.history) == 0:
        return

    df = pd.DataFrame(st.session_state.history)

    fig = go.Figure()

    for disease in df["type"].unique():

        subset = df[df["type"] == disease].reset_index(drop=True)

        fig.add_trace(go.Scatter(
            x=subset.index + 1,
            y=subset["prob"] * 100,
            mode="lines+markers",
            name=disease,
            line=dict(width=2),
            marker=dict(size=8),
            text=[f"{p:.1f}%" for p in subset["prob"] * 100],
            textposition="top center"
        ))

    fig.add_hrect(y0=0, y1=40, fillcolor="green", opacity=0.05, line_width=0)
    fig.add_hrect(y0=40, y1=70, fillcolor="orange", opacity=0.05, line_width=0)
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.05, line_width=0)

    fig.update_layout(
        title="Risk Score History — How Your Score Has Changed",
        xaxis_title="Prediction Run",
        yaxis_title="Risk Score (%)",
        yaxis=dict(range=[0, 100]),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, width='stretch')


def radar_chart(data):

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=list(data.values()),
        theta=list(data.keys()),
        fill='toself'
    ))

    fig.update_layout(showlegend=False)

    return fig


def sidebar_inputs(type):

    st.sidebar.header("Patient Measurements")

    data = {}

    if type == "Heart Disease":

        data["Age"] = st.sidebar.slider("Age", 20, 100, 50)

        sex = st.sidebar.selectbox("Sex", ["Male", "Female"])
        data["Sex"] = 1 if sex == "Male" else 0

        chest_pain = st.sidebar.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "ASY", "TA"]
        )
        data["ChestPainType"] = {"ATA": 0, "NAP": 1, "ASY": 2, "TA": 3}[chest_pain]

        data["RestingBP"] = st.sidebar.slider("Resting BP", 80, 200, 120)

        data["Cholesterol"] = st.sidebar.slider("Cholesterol", 100, 600, 200)

        data["FastingBS"] = st.sidebar.selectbox("Fasting Blood Sugar > 120mg/dl", [0, 1])

        resting_ecg = st.sidebar.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        data["RestingECG"] = {"Normal": 0, "ST": 1, "LVH": 2}[resting_ecg]

        data["MaxHR"] = st.sidebar.slider("Max Heart Rate", 60, 220, 150)

        exercise_angina = st.sidebar.selectbox("Exercise Angina", ["No", "Yes"])
        data["ExerciseAngina"] = 0 if exercise_angina == "No" else 1

        data["Oldpeak"] = st.sidebar.slider("Oldpeak", 0.0, 6.0, 1.0)

        st_slope = st.sidebar.selectbox("ST Slope", ["Up", "Flat", "Down"])
        data["ST_Slope"] = {"Up": 0, "Flat": 1, "Down": 2}[st_slope]

    if type == "Stroke":

        gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
        data["gender"] = 1 if gender == "Male" else 0

        data["age"] = st.sidebar.slider("Age", 20, 100, 50)

        data["hypertension"] = st.sidebar.selectbox("Hypertension", [0, 1])

        data["heart_disease"] = st.sidebar.selectbox("Heart Disease", [0, 1])

        ever_married = st.sidebar.selectbox("Ever Married", ["Yes", "No"])
        data["ever_married"] = 1 if ever_married == "Yes" else 0

        work_type = st.sidebar.selectbox(
            "Work Type",
            ["Govt job", "Never worked", "Private", "Self-employed", "Children"]
        )
        data["work_type"] = {
            "Govt job": 0, "Never worked": 1,
            "Private": 2, "Self-employed": 3, "Children": 4
        }[work_type]

        residence = st.sidebar.selectbox("Residence Type", ["Urban", "Rural"])
        data["Residence_type"] = 1 if residence == "Urban" else 0

        data["avg_glucose_level"] = st.sidebar.slider("Avg Glucose Level", 50, 300, 120)

        data["bmi"] = st.sidebar.slider("BMI", 10.0, 60.0, 25.0)

        smoking = st.sidebar.selectbox(
            "Smoking Status",
            ["formerly smoked", "never smoked", "smokes", "Unknown"]
        )
        data["smoking_status"] = {
            "formerly smoked": 0, "never smoked": 1,
            "smokes": 2, "Unknown": 3
        }[smoking]

    if type == "Diabetes":

        data["HighBP"] = st.sidebar.selectbox("High Blood Pressure", [0, 1])
        data["HighChol"] = st.sidebar.selectbox("High Cholesterol", [0, 1])
        data["CholCheck"] = st.sidebar.selectbox("Cholesterol Check in last 5 years", [0, 1])
        data["BMI"] = st.sidebar.slider("BMI", 10.0, 60.0, 25.0)
        data["Smoker"] = st.sidebar.selectbox("Smoker (100+ cigarettes in lifetime)", [0, 1])
        data["Stroke"] = st.sidebar.selectbox("Ever had a Stroke", [0, 1])
        data["HeartDiseaseorAttack"] = st.sidebar.selectbox("Heart Disease or Attack", [0, 1])
        data["PhysActivity"] = st.sidebar.selectbox("Physical Activity in last 30 days", [0, 1])
        data["Fruits"] = st.sidebar.selectbox("Eats Fruit daily", [0, 1])
        data["Veggies"] = st.sidebar.selectbox("Eats Vegetables daily", [0, 1])
        data["HvyAlcoholConsump"] = st.sidebar.selectbox("Heavy Alcohol Consumption", [0, 1])
        data["AnyHealthcare"] = st.sidebar.selectbox("Has Healthcare Coverage", [0, 1])
        data["NoDocbcCost"] = st.sidebar.selectbox("Avoided Doctor due to Cost", [0, 1])

        gen_hlth = st.sidebar.selectbox(
            "General Health",
            ["Excellent", "Very Good", "Good", "Fair", "Poor"]
        )
        data["GenHlth"] = {
            "Excellent": 1, "Very Good": 2, "Good": 3, "Fair": 4, "Poor": 5
        }[gen_hlth]

        data["MentHlth"] = st.sidebar.slider("Poor Mental Health Days (last 30 days)", 0, 30, 0)
        data["PhysHlth"] = st.sidebar.slider("Poor Physical Health Days (last 30 days)", 0, 30, 0)
        data["DiffWalk"] = st.sidebar.selectbox("Difficulty Walking or Climbing Stairs", [0, 1])

        sex = st.sidebar.selectbox("Sex", ["Male", "Female"])
        data["Sex"] = 1 if sex == "Male" else 0

        age_group = st.sidebar.selectbox(
            "Age Group",
            ["18-24", "25-29", "30-34", "35-39", "40-44",
             "45-49", "50-54", "55-59", "60-64", "65-69",
             "70-74", "75-79", "80+"]
        )
        data["Age"] = {
            "18-24": 1, "25-29": 2, "30-34": 3, "35-39": 4,
            "40-44": 5, "45-49": 6, "50-54": 7, "55-59": 8,
            "60-64": 9, "65-69": 10, "70-74": 11, "75-79": 12,
            "80+": 13
        }[age_group]

        education = st.sidebar.selectbox(
            "Education Level",
            ["Never attended school", "Elementary", "Some High School",
             "High School Graduate", "Some College", "College Graduate"]
        )
        data["Education"] = {
            "Never attended school": 1, "Elementary": 2,
            "Some High School": 3, "High School Graduate": 4,
            "Some College": 5, "College Graduate": 6
        }[education]

        income = st.sidebar.selectbox(
            "Income Level",
            ["Less than $10k", "$10k-$15k", "$15k-$20k", "$20k-$25k",
             "$25k-$35k", "$35k-$50k", "$50k-$75k", "More than $75k"]
        )
        data["Income"] = {
            "Less than $10k": 1, "$10k-$15k": 2, "$15k-$20k": 3,
            "$20k-$25k": 4, "$25k-$35k": 5, "$35k-$50k": 6,
            "$50k-$75k": 7, "More than $75k": 8
        }[income]

    return data


def predict(data, type):

    df = pd.DataFrame([data])

    if type == "Heart Disease":

        scaled = heart_scaler.transform(df)

        prob_rf = heart_model_rf.predict_proba(scaled)[0][1]
        prob_gb = heart_model_gb.predict_proba(scaled)[0][1]
        prob_xgb = heart_model_xgb.predict_proba(scaled)[0][1]
        prob = (prob_rf + prob_gb + prob_xgb) / 3
        pred = int(prob >= 0.5)

        low, high = get_confidence_interval(heart_model_rf, heart_model_gb, scaled)

        avg_importance = (
            heart_model_rf.feature_importances_ +
            heart_model_gb.feature_importances_ +
            heart_model_xgb.feature_importances_
        ) / 3

        shap_vals, base_val = get_shap_values(type, df)

        return [pred], prob, low, high, avg_importance, shap_vals, base_val

    elif type == "Stroke":

        scaled = stroke_scaler.transform(df)

        prob_rf = stroke_model_rf.predict_proba(scaled)[0][1]
        prob_gb = stroke_model_gb.predict_proba(scaled)[0][1]
        prob_xgb = stroke_model_xgb.predict_proba(scaled)[0][1]
        prob_lr = stroke_model_lr.predict_proba(scaled)[0][1]
        prob = (prob_rf + prob_gb + prob_xgb + prob_lr) / 4
        pred = int(prob >= stroke_threshold)

        low, high = get_confidence_interval(stroke_model_rf, stroke_model_gb, scaled)

        avg_importance = (
            stroke_model_rf.feature_importances_ +
            stroke_model_gb.feature_importances_ +
            stroke_model_xgb.feature_importances_
        ) / 3

        shap_vals, base_val = get_shap_values(type, df)

        return [pred], prob, low, high, avg_importance, shap_vals, base_val

    else:

        scaled = diabetes_scaler.transform(df)

        prob_gb = diabetes_model_gb.predict_proba(scaled)[0][1]
        prob_xgb = diabetes_model_xgb.predict_proba(scaled)[0][1]
        prob_lr = diabetes_model_lr.predict_proba(scaled)[0][1]
        prob = (prob_gb + prob_xgb + prob_lr) / 3
        pred = int(prob >= 0.5)

        gb_staged = list(diabetes_model_gb.staged_predict_proba(scaled))
        gb_tree_probs = [stage[0][1] for stage in gb_staged]
        all_probs = gb_tree_probs + [prob_xgb]
        low = float(np.percentile(all_probs, 10))
        high = float(np.percentile(all_probs, 90))

        avg_importance = (
            diabetes_model_gb.feature_importances_ +
            diabetes_model_xgb.feature_importances_
        ) / 2

        shap_vals, base_val = get_shap_values(type, df)

        return [pred], prob, low, high, avg_importance, shap_vals, base_val


def get_avg(model_type):

    if model_type == "Heart Disease":
        return HEART_AVG
    elif model_type == "Stroke":
        return STROKE_AVG
    else:
        return DIABETES_AVG


def get_scenarios(model_type):

    if model_type == "Heart Disease":
        return HEART_SCENARIOS
    elif model_type == "Stroke":
        return STROKE_SCENARIOS
    else:
        return DIABETES_SCENARIOS


def main():

    st.set_page_config(
        page_title="AI Health Predictor",
        layout="wide"
    )

    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    st.title("AI Health Risk Predictor")

    model_type = st.sidebar.selectbox(
        "Prediction Type",
        ["Heart Disease", "Stroke", "Diabetes"]
    )

    if st.sidebar.button("🗑️ Clear History"):
        st.session_state.history = []

    input_data = sidebar_inputs(model_type)

    col1, col2 = st.columns([3, 2])

    with col1:

        st.subheader("Patient Health Profile")
        st.plotly_chart(radar_chart(input_data), width='stretch')

    with col2:

        if st.button("Predict Risk"):

            pred, prob, low, high, avg_importance, shap_vals, base_val = predict(
                input_data, model_type
            )

            st.session_state.history.append({
                "type": model_type,
                "prob": prob,
                "pred": int(pred[0])
            })

            if pred[0] == 1:
                st.markdown(
                    "<div class='diagnosis-high'>High Risk</div>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    "<div class='diagnosis-low'>Low Risk</div>",
                    unsafe_allow_html=True
                )

            risk_gauge(prob, low, high)

            # ── Natural Language Summary ─────────────────────
            st.divider()
            st.subheader("📋 Prediction Summary")
            summary = generate_summary(
                model_type, pred[0], prob,
                shap_vals, list(input_data.keys()), input_data
            )
            if pred[0] == 1:
                st.error(summary)
            else:
                st.success(summary)

            # ── Risk Reduction Tips (high risk only) ─────────
            if pred[0] == 1:
                st.divider()
                st.subheader("💡 Personalised Risk Reduction Tips")
                st.markdown(
                    "Based on the factors most contributing to your risk, "
                    "here are personalised steps you can take:"
                )
                tips = generate_tips(model_type, shap_vals, list(input_data.keys()))
                if tips:
                    for i, (feature, tip) in enumerate(tips, 1):
                        st.info(f"**{i}. {feature}** — {tip}")
                else:
                    st.info("No specific tips available for the current top risk factors.")

            # ── What-if Scenarios ────────────────────────────
            st.divider()
            st.subheader("🔮 What-If Scenarios")
            st.markdown(
                "See how specific lifestyle or clinical changes would affect "
                "your predicted risk score — all other inputs stay the same."
            )

            scenarios = get_scenarios(model_type)
            scenario_results = []

            for scenario in scenarios:
                scenario_prob = run_scenario(model_type, input_data, scenario["changes"])
                delta = (scenario_prob - prob) * 100
                scenario_results.append({
                    "label": scenario["label"],
                    "prob": scenario_prob,
                    "delta": delta
                })

            whatif_chart(scenario_results, prob)

            # Scenario summary table
            for s in scenario_results:
                delta_str = f"{s['delta']:+.1f}%"
                if s["delta"] < 0:
                    st.success(f"{s['label']} → **{s['prob']*100:.1f}%** ({delta_str})")
                elif s["delta"] > 0:
                    st.error(f"{s['label']} → **{s['prob']*100:.1f}%** ({delta_str})")
                else:
                    st.info(f"{s['label']} → **{s['prob']*100:.1f}%** (no change)")

            # ── Feature Importance ───────────────────────────
            st.divider()
            st.subheader("📊 Feature Importance")
            feature_chart(list(input_data.keys()), avg_importance)

            # ── SHAP Explanation ─────────────────────────────
            st.divider()
            st.subheader("🔍 Why did the model predict this?")
            st.markdown(
                "Red bars pushed the risk **up**. "
                "Blue bars pushed the risk **down**. "
                "Longer bars had more influence on this specific prediction."
            )
            shap_chart(shap_vals, list(input_data.keys()), input_data, base_val)

    # ── Population Comparison ────────────────────────────────
    if st.button("Compare with Average Patient"):

        st.subheader("📊 Your Profile vs Average Patient")
        st.markdown(
            "The chart below compares your input values against the average "
            "patient in the training dataset. This helps you understand where "
            "your profile stands relative to the population."
        )
        population_comparison(input_data, get_avg(model_type))

    # ── Risk History ─────────────────────────────────────────
    if len(st.session_state.history) > 0:

        st.divider()
        st.subheader("📈 Risk Score History")
        st.markdown(
            "This chart tracks your risk score across every prediction run this session. "
            "Adjust your inputs and click Predict again to see how your score changes. "
            "Use **Clear History** in the sidebar to reset."
        )
        risk_history_chart()

        df_history = pd.DataFrame(st.session_state.history)
        df_history.index += 1
        df_history.columns = ["Disease", "Risk Probability", "Prediction"]
        df_history["Risk Probability"] = df_history["Risk Probability"].apply(lambda x: f"{x:.1%}")
        df_history["Prediction"] = df_history["Prediction"].apply(
            lambda x: "High Risk" if x == 1 else "Low Risk"
        )
        st.dataframe(df_history, width='stretch')


if __name__ == "__main__":
    main()