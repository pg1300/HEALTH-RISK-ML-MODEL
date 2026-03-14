import streamlit as st

def main():

    st.set_page_config(
        page_title="How to Use - AI Health Predictor",
        layout="wide"
    )

    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    st.title("How to Use the AI Health Risk Predictor")
    st.markdown(
        "This tool uses machine learning models trained on real medical data "
        "to assess your risk of **heart disease**, **stroke**, and **diabetes**. "
        "It is designed to be a helpful screening guide — not a medical diagnosis. "
        "Always consult a qualified doctor for professional medical advice."
    )

    st.divider()

    # ── Disease Overviews ────────────────────────────────────
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:

        st.subheader("❤️ Heart Disease")
        st.markdown(
            """
            Heart disease refers to a range of conditions that affect the heart's
            structure and function — including blocked arteries, irregular heartbeats,
            and heart failure. It is one of the leading causes of death worldwide.

            **Common risk factors include:**
            - High blood pressure and high cholesterol
            - Age (risk increases after 45 for men, 55 for women)
            - Smoking and physical inactivity
            - Diabetes and obesity

            **How our model helps:**
            Trained on 918 patient records using a **Random Forest** classifier.
            Achieved **88% accuracy** and **89% recall** — correctly identifying
            most at-risk patients across 11 clinical measurements.
            """
        )

    with col2:

        st.subheader("🧠 Stroke")
        st.markdown(
            """
            A stroke occurs when blood supply to part of the brain is cut off,
            either by a blockage (ischaemic stroke) or a burst blood vessel
            (haemorrhagic stroke). Brain cells begin to die within minutes,
            making early detection critical.

            **Common risk factors include:**
            - High blood pressure and high glucose levels
            - Age (risk roughly doubles every decade after 55)
            - Smoking and being overweight
            - Pre-existing heart disease or hypertension

            **How our model helps:**
            Trained on nearly 5,000 records using a **Gradient Boosting** classifier
            combined with SMOTE oversampling. Achieves **61% recall** — prioritising
            catching real stroke cases over avoiding false alarms.
            """
        )

    with col3:

        st.subheader("🩸 Diabetes")
        st.markdown(
            """
            Diabetes is a chronic condition where the body cannot properly regulate
            blood sugar levels. Type 2 diabetes — the most common form — develops
            gradually and is strongly linked to lifestyle factors. Left unmanaged,
            it can lead to heart disease, kidney failure, and nerve damage.

            **Common risk factors include:**
            - High BMI and physical inactivity
            - Poor diet and heavy alcohol consumption
            - High blood pressure and high cholesterol
            - Age and family history

            **How our model helps:**
            Trained on 70,692 health survey records using a **Gradient Boosting**
            classifier on a perfectly balanced dataset. Achieves **75% accuracy**
            and **80% recall** across 21 lifestyle and health indicators.
            """
        )

    st.divider()

    # ── Heart Disease Inputs ─────────────────────────────────
    st.subheader("❤️ Heart Disease — What You Will Be Asked to Enter")
    st.markdown(
        "When you select **Heart Disease** on the Predictor page, "
        "you will see 11 input fields in the sidebar. Here is what each one means:"
    )

    h1, h2 = st.columns(2, gap="large")

    with h1:

        st.markdown("##### 🔢 Age")
        st.markdown(
            "Your age in years. Heart disease risk increases significantly "
            "with age, especially after 45 for men and 55 for women."
        )
        st.caption("📏 Range: 20 – 100 years")

        st.markdown("##### 👤 Sex")
        st.markdown(
            "Select **Male** or **Female**. Men generally face higher heart "
            "disease risk at a younger age, though the gap narrows after menopause in women."
        )
        st.caption("📏 Options: Male, Female")

        st.markdown("##### 💢 Chest Pain Type")
        st.markdown(
            "The type of chest pain you experience, if any:"
        )
        st.markdown(
            "- **ATA** (Atypical Angina) — chest pain not typical of heart-related pain\n"
            "- **NAP** (Non-Anginal Pain) — chest pain unlikely to be heart-related\n"
            "- **ASY** (Asymptomatic) — no chest pain at all\n"
            "- **TA** (Typical Angina) — classic chest pain triggered by exertion, relieved by rest"
        )
        st.caption("📏 Options: ATA, NAP, ASY, TA")

        st.markdown("##### 🩸 Resting Blood Pressure")
        st.markdown(
            "Your blood pressure measured at rest, in mmHg. A normal reading is around "
            "120 mmHg. Readings above 140 mmHg indicate high blood pressure, "
            "a major risk factor for heart disease."
        )
        st.caption("📏 Range: 80 – 200 mmHg | Normal: ~120 mmHg | High: above 140 mmHg")

        st.markdown("##### 🧪 Cholesterol")
        st.markdown(
            "Your total serum cholesterol level in mg/dl from a blood test. "
            "A healthy level is below 200 mg/dl. Levels above 240 mg/dl are "
            "considered high and increase heart disease risk."
        )
        st.caption("📏 Range: 100 – 600 mg/dl | Healthy: below 200 | High: above 240")

        st.markdown("##### 🍬 Fasting Blood Sugar")
        st.markdown(
            "Select **1** if your fasting blood sugar is greater than 120 mg/dl, "
            "or **0** if it is not. Elevated fasting blood sugar can indicate "
            "diabetes, which significantly raises heart disease risk."
        )
        st.caption("📏 Options: 0 (≤120 mg/dl) or 1 (>120 mg/dl)")

    with h2:

        st.markdown("##### 📉 Resting ECG")
        st.markdown(
            "The result of your electrocardiogram (ECG) taken at rest — a test "
            "that measures the electrical activity of your heart:"
        )
        st.markdown(
            "- **Normal** — no abnormalities detected\n"
            "- **ST** — ST-T wave abnormality detected, which may indicate heart stress\n"
            "- **LVH** — signs of left ventricular hypertrophy, meaning the heart's "
            "main pumping chamber is enlarged"
        )
        st.caption("📏 Options: Normal, ST, LVH")

        st.markdown("##### 💓 Max Heart Rate")
        st.markdown(
            "The maximum heart rate you achieved during physical activity, in beats per minute. "
            "A lower maximum heart rate can sometimes indicate a less efficient heart. "
            "A typical healthy maximum is calculated as 220 minus your age."
        )
        st.caption("📏 Range: 60 – 220 bpm | Typical max: 220 minus your age")

        st.markdown("##### 🏃 Exercise Angina")
        st.markdown(
            "Select **Yes** if you experience chest pain or discomfort during "
            "physical exercise, or **No** if you do not. Exercise-induced angina "
            "is a strong indicator of reduced blood flow to the heart."
        )
        st.caption("📏 Options: Yes, No")

        st.markdown("##### 📊 Oldpeak")
        st.markdown(
            "A value from your ECG that measures ST depression — how much the ST segment "
            "of your ECG dips below the baseline during exercise. "
            "Higher values suggest the heart is under more stress. "
            "A value of 0 is normal."
        )
        st.caption("📏 Range: 0.0 – 6.0 | Normal: 0.0 | Concerning: above 2.0")

        st.markdown("##### 📈 ST Slope")
        st.markdown(
            "The slope of the ST segment on your ECG during peak exercise:"
        )
        st.markdown(
            "- **Up** — upsloping, generally a healthy sign\n"
            "- **Flat** — flat slope, may indicate reduced blood flow\n"
            "- **Down** — downsloping, the most concerning pattern, associated with higher risk"
        )
        st.caption("📏 Options: Up (healthy), Flat (moderate concern), Down (high concern)")

    st.divider()

    # ── Stroke Inputs ────────────────────────────────────────
    st.subheader("🧠 Stroke — What You Will Be Asked to Enter")
    st.markdown(
        "When you select **Stroke** on the Predictor page, "
        "you will see 10 input fields in the sidebar. Here is what each one means:"
    )

    s1, s2 = st.columns(2, gap="large")

    with s1:

        st.markdown("##### 👤 Gender")
        st.markdown(
            "Select **Male** or **Female**. While stroke affects both sexes, "
            "certain risk factors like hormonal changes and pregnancy can "
            "affect stroke risk differently in women."
        )
        st.caption("📏 Options: Male, Female")

        st.markdown("##### 🔢 Age")
        st.markdown(
            "Your age in years. Stroke risk increases dramatically with age — "
            "it roughly doubles every decade after the age of 55."
        )
        st.caption("📏 Range: 20 – 100 years | Risk rises sharply after 55")

        st.markdown("##### 🩺 Hypertension")
        st.markdown(
            "Select **1** if you have been diagnosed with high blood pressure "
            "(hypertension), or **0** if you have not. "
            "Hypertension is the single biggest risk factor for stroke, as it "
            "puts constant pressure on blood vessel walls in the brain."
        )
        st.caption("📏 Options: 0 (No hypertension) or 1 (Has hypertension)")

        st.markdown("##### ❤️ Heart Disease")
        st.markdown(
            "Select **1** if you have been diagnosed with any form of heart disease, "
            "or **0** if you have not. Heart conditions such as atrial fibrillation "
            "can cause blood clots that travel to the brain and cause a stroke."
        )
        st.caption("📏 Options: 0 (No heart disease) or 1 (Has heart disease)")

        st.markdown("##### 💍 Ever Married")
        st.markdown(
            "Select **Yes** or **No**. This is used as a lifestyle and demographic "
            "indicator — research shows marital status can correlate with certain "
            "health outcomes and lifestyle habits."
        )
        st.caption("📏 Options: Yes, No")

    with s2:

        st.markdown("##### 💼 Work Type")
        st.markdown(
            "Select the category that best describes your current or most recent work situation:"
        )
        st.markdown(
            "- **Private** — employed in the private sector\n"
            "- **Self-employed** — running your own business\n"
            "- **Govt job** — employed in a government role\n"
            "- **Children** — applicable for younger patients not yet working\n"
            "- **Never worked** — no employment history"
        )
        st.caption("📏 Options: Private, Self-employed, Govt job, Children, Never worked")

        st.markdown("##### 🏙️ Residence Type")
        st.markdown(
            "Select **Urban** or **Rural**. Residence type is used as a proxy "
            "for lifestyle factors such as diet, physical activity, and access "
            "to healthcare, all of which influence stroke risk."
        )
        st.caption("📏 Options: Urban, Rural")

        st.markdown("##### 🍬 Average Glucose Level")
        st.markdown(
            "Your average blood glucose level in mg/dl, typically from a blood test. "
            "A normal fasting level is below 100 mg/dl. Levels above 126 mg/dl may "
            "indicate diabetes, which significantly raises stroke risk."
        )
        st.caption("📏 Range: 50 – 300 mg/dl | Normal: below 100 | Diabetic range: above 126")

        st.markdown("##### ⚖️ BMI")
        st.markdown(
            "Your Body Mass Index — a measure of body fat based on height and weight. "
            "You can calculate it as: weight (kg) ÷ height (m)². "
            "A healthy BMI is between 18.5 and 24.9. "
            "A BMI above 30 is considered obese and is associated with higher stroke risk."
        )
        st.caption("📏 Range: 10.0 – 60.0 | Healthy: 18.5–24.9 | Overweight: 25–29.9 | Obese: 30+")

        st.markdown("##### 🚬 Smoking Status")
        st.markdown(
            "Select the option that best describes your smoking history:"
        )
        st.markdown(
            "- **Never smoked** — you have never smoked\n"
            "- **Formerly smoked** — you used to smoke but have quit\n"
            "- **Smokes** — you currently smoke\n"
            "- **Unknown** — smoking history is not available"
        )
        st.caption("📏 Options: Never smoked (lowest risk), Formerly smoked, Smokes (highest risk), Unknown")

    st.divider()

    # ── Diabetes Inputs ──────────────────────────────────────
    st.subheader("🩸 Diabetes — What You Will Be Asked to Enter")
    st.markdown(
        "When you select **Diabetes** on the Predictor page, "
        "you will see 21 input fields in the sidebar. "
        "Unlike the heart and stroke predictors, these are mostly lifestyle "
        "and general health indicators rather than clinical measurements. "
        "Here is what each one means:"
    )

    d1, d2 = st.columns(2, gap="large")

    with d1:

        st.markdown("##### 🩺 High Blood Pressure")
        st.markdown(
            "Select **1** if you have been told by a doctor that you have high blood pressure, "
            "or **0** if you have not. High blood pressure damages blood vessels over time "
            "and is closely linked to type 2 diabetes."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### 🧪 High Cholesterol")
        st.markdown(
            "Select **1** if you have ever been told you have high cholesterol, "
            "or **0** if you have not. High cholesterol and diabetes often occur "
            "together as part of metabolic syndrome."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### 🔬 Cholesterol Check")
        st.markdown(
            "Select **1** if you have had your cholesterol checked in the last 5 years, "
            "or **0** if you have not. Regular health checks are an indicator of "
            "overall health awareness and access to care."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### ⚖️ BMI")
        st.markdown(
            "Your Body Mass Index — weight (kg) ÷ height (m)². "
            "BMI is one of the strongest predictors of type 2 diabetes. "
            "A healthy BMI is 18.5–24.9. Above 30 significantly raises diabetes risk."
        )
        st.caption("📏 Range: 10.0 – 60.0 | Healthy: 18.5–24.9 | Overweight: 25–29.9 | Obese: 30+")

        st.markdown("##### 🚬 Smoker")
        st.markdown(
            "Select **1** if you have smoked at least 100 cigarettes in your lifetime, "
            "or **0** if you have not. Smoking increases insulin resistance, "
            "raising the risk of developing type 2 diabetes."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes — 100+ cigarettes in lifetime)")

        st.markdown("##### 🧠 Ever Had a Stroke")
        st.markdown(
            "Select **1** if you have ever had a stroke, or **0** if you have not. "
            "Stroke and diabetes share many of the same risk factors and "
            "often occur together."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### ❤️ Heart Disease or Attack")
        st.markdown(
            "Select **1** if you have ever been diagnosed with coronary heart disease "
            "or had a heart attack, or **0** if you have not. "
            "Diabetes and heart disease are closely linked — each significantly raises "
            "the risk of the other."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### 🏃 Physical Activity")
        st.markdown(
            "Select **1** if you have done any physical activity or exercise in the "
            "last 30 days outside of your regular job, or **0** if you have not. "
            "Regular physical activity significantly reduces diabetes risk by "
            "improving insulin sensitivity."
        )
        st.caption("📏 Options: 0 (No activity) or 1 (Active)")

        st.markdown("##### 🍎 Eats Fruit Daily")
        st.markdown(
            "Select **1** if you consume fruit one or more times per day, "
            "or **0** if you do not. A diet rich in fruit is associated with "
            "lower risk of type 2 diabetes."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### 🥦 Eats Vegetables Daily")
        st.markdown(
            "Select **1** if you consume vegetables one or more times per day, "
            "or **0** if you do not. Regular vegetable consumption helps regulate "
            "blood sugar levels and reduce diabetes risk."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### 🍺 Heavy Alcohol Consumption")
        st.markdown(
            "Select **1** if you are a heavy drinker — defined as more than 14 drinks "
            "per week for men or more than 7 drinks per week for women. "
            "Heavy drinking can impair glucose metabolism and raise diabetes risk."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

    with d2:

        st.markdown("##### 🏥 Has Healthcare Coverage")
        st.markdown(
            "Select **1** if you have any kind of health insurance or healthcare coverage, "
            "or **0** if you do not. Access to healthcare affects how early diabetes "
            "is detected and managed."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### 💸 Avoided Doctor Due to Cost")
        st.markdown(
            "Select **1** if there was a time in the last 12 months when you needed "
            "to see a doctor but could not because of the cost, or **0** if this has "
            "not happened. This is an indicator of healthcare access and financial barriers."
        )
        st.caption("📏 Options: 0 (No) or 1 (Yes)")

        st.markdown("##### 🌡️ General Health")
        st.markdown(
            "Rate your overall general health on a scale from Excellent to Poor. "
            "This is a self-reported measure that has been shown to strongly predict "
            "the presence of chronic conditions including diabetes."
        )
        st.caption("📏 Options: Excellent (1) → Very Good (2) → Good (3) → Fair (4) → Poor (5)")

        st.markdown("##### 🧠 Poor Mental Health Days")
        st.markdown(
            "How many days in the last 30 days was your mental health — including "
            "stress, depression, and emotional problems — not good? "
            "Poor mental health and diabetes are closely linked, as stress raises "
            "blood sugar levels and can lead to poor lifestyle choices."
        )
        st.caption("📏 Range: 0 – 30 days | 0 = No poor mental health days")

        st.markdown("##### 🤕 Poor Physical Health Days")
        st.markdown(
            "How many days in the last 30 days was your physical health — including "
            "physical illness and injury — not good? High numbers may indicate "
            "underlying chronic conditions that increase diabetes risk."
        )
        st.caption("📏 Range: 0 – 30 days | 0 = No poor physical health days")

        st.markdown("##### 🚶 Difficulty Walking")
        st.markdown(
            "Select **1** if you have serious difficulty walking or climbing stairs, "
            "or **0** if you do not. Difficulty walking is often associated with "
            "obesity and poor physical health — both major diabetes risk factors."
        )
        st.caption("📏 Options: 0 (No difficulty) or 1 (Yes, serious difficulty)")

        st.markdown("##### 👤 Sex")
        st.markdown(
            "Select **Male** or **Female**. While diabetes affects both sexes, "
            "women who had gestational diabetes during pregnancy face a significantly "
            "higher risk of developing type 2 diabetes later in life."
        )
        st.caption("📏 Options: Male, Female")

        st.markdown("##### 🔢 Age Group")
        st.markdown(
            "Select the age group that applies to you. Diabetes risk increases "
            "with age — particularly after 45. The dataset uses age groups "
            "rather than exact ages."
        )
        st.caption("📏 Options: 18-24 (1) through 80+ (13) | Risk rises significantly after 45")

        st.markdown("##### 🎓 Education Level")
        st.markdown(
            "Select your highest level of education completed. Education level "
            "is a strong predictor of health literacy, dietary habits, and access "
            "to healthcare — all of which influence diabetes risk."
        )
        st.caption("📏 Options: Never attended school (1) through College Graduate (6)")

        st.markdown("##### 💰 Income Level")
        st.markdown(
            "Select the income bracket that best describes your annual household income. "
            "Lower income is associated with higher diabetes risk due to reduced access "
            "to healthy food, healthcare, and safe environments for exercise."
        )
        st.caption("📏 Options: Less than $10k (1) through More than $75k (8)")

    st.divider()

    # ── How to Use the Predictor ─────────────────────────────
    st.subheader("🖥️ How to Use the Predictor")

    st.markdown("Navigate to the **Predictor** page from the sidebar to get started.")

    st.markdown("#### Step 1 — Choose a Prediction Type")
    st.markdown(
        "At the top of the sidebar, select either **Heart Disease**, **Stroke**, or **Diabetes** "
        "from the dropdown. The input fields will update automatically based on your selection."
    )

    st.markdown("#### Step 2 — Enter Patient Measurements")
    st.markdown(
        "Fill in the measurements in the sidebar using the sliders and dropdowns. "
        "Each field represents a clinical or lifestyle measurement. Use the most recent values "
        "available — for example, from a recent blood test or medical checkup."
    )

    st.markdown("#### Step 3 — Read the Health Profile")
    st.markdown(
        "As you adjust the inputs, the **radar chart** on the left updates in real time. "
        "This gives you a visual snapshot of the patient's health profile across all measurements."
    )

    st.markdown("#### Step 4 — Click Predict Risk")
    st.markdown(
        "Press the **Predict Risk** button on the right side. The model will analyse "
        "your inputs and display three things:"
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.success("✅ **Risk Label**")
        st.markdown(
            "A clear **High Risk** or **Low Risk** result displayed prominently "
            "so you can understand the outcome at a glance."
        )

    with c2:
        st.warning("📊 **Risk Gauge**")
        st.markdown(
            "A visual gauge showing the predicted risk as a percentage. "
            "Green (0–40%) is low risk, orange (40–70%) is moderate, "
            "and red (70–100%) is high risk."
        )

    with c3:
        st.info("📈 **Feature Importance Chart**")
        st.markdown(
            "A bar chart showing which measurements had the most influence "
            "on the prediction — helping you understand what is driving the result."
        )

    st.divider()

    # ── Medical Disclaimer ───────────────────────────────────
    st.warning(
        "⚠️ **Medical Disclaimer:** This tool is for informational and educational "
        "purposes only. It is not a substitute for professional medical advice, "
        "diagnosis, or treatment. If you are concerned about your health, please "
        "consult a qualified healthcare professional."
    )


if __name__ == "__main__":
    main()