import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def correlation_heatmap(df, target, title):

    corr = df.corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=corr.round(2).values,
        texttemplate="%{text}",
        textfont={"size": 9},
        hoverongaps=False
    ))

    fig.update_layout(
        title=title,
        height=600,
        xaxis={"tickangle": -45}
    )

    return fig


def target_correlation_chart(df, target, title):

    corr = df.corr()[target].drop(target).sort_values()

    colors = ["red" if v > 0 else "green" for v in corr.values]

    fig = go.Figure(go.Bar(
        x=corr.values,
        y=corr.index.tolist(),
        orientation="h",
        marker_color=colors
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Correlation with Disease",
        height=500
    )

    return fig


def load_heart():

    df = pd.read_csv("data/heart.csv")

    df['Sex'] = df['Sex'].map({'M': 1, 'F': 0})
    df['ChestPainType'] = df['ChestPainType'].map({'ATA': 0, 'NAP': 1, 'ASY': 2, 'TA': 3})
    df['RestingECG'] = df['RestingECG'].map({'Normal': 0, 'ST': 1, 'LVH': 2})
    df['ExerciseAngina'] = df['ExerciseAngina'].map({'N': 0, 'Y': 1})
    df['ST_Slope'] = df['ST_Slope'].map({'Up': 0, 'Flat': 1, 'Down': 2})

    return df


def load_stroke():

    df = pd.read_csv("data/brain_stroke.csv")

    df = df[df['gender'] != 'Other']
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
    df['ever_married'] = df['ever_married'].map({'Yes': 1, 'No': 0})
    df['Residence_type'] = df['Residence_type'].map({'Urban': 1, 'Rural': 0})
    df['work_type'] = df['work_type'].astype('category').cat.codes
    df['smoking_status'] = df['smoking_status'].astype('category').cat.codes

    return df


def load_diabetes():

    df = pd.read_csv("data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv")
    df = df.rename(columns={'Diabetes_binary': 'Diabetes'})

    return df


def main():

    st.set_page_config(
        page_title="Data Insights - AI Health Predictor",
        layout="wide"
    )

    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    st.title("📊 Data Insights")
    st.markdown(
        "Explore how each feature in the training data correlates with each disease. "
        "Red bars indicate features positively linked to higher risk. "
        "Green bars indicate features linked to lower risk. "
        "The closer the value is to 1 or -1, the stronger the relationship."
    )

    st.divider()

    disease = st.selectbox(
        "Select Disease",
        ["Heart Disease", "Stroke", "Diabetes"]
    )

    if disease == "Heart Disease":

        df = load_heart()
        target = "HeartDisease"

        tab1, tab2 = st.tabs(["Feature Correlation with Heart Disease", "Full Correlation Heatmap"])

        with tab1:
            st.markdown(
                "This chart shows how strongly each feature is linked to heart disease. "
                "Features with a **red bar** are associated with higher risk. "
                "Features with a **green bar** are associated with lower risk."
            )
            st.plotly_chart(
                target_correlation_chart(df, target, "Feature Correlation with Heart Disease"),
                width='stretch'
            )

        with tab2:
            st.markdown(
                "This heatmap shows the correlation between every pair of features. "
                "Dark red means strong positive correlation, dark blue means strong negative correlation."
            )
            st.plotly_chart(
                correlation_heatmap(df, target, "Heart Disease — Full Correlation Heatmap"),
                width='stretch'
            )

    elif disease == "Stroke":

        df = load_stroke()
        target = "stroke"

        tab1, tab2 = st.tabs(["Feature Correlation with Stroke", "Full Correlation Heatmap"])

        with tab1:
            st.markdown(
                "This chart shows how strongly each feature is linked to stroke. "
                "Features with a **red bar** are associated with higher risk. "
                "Features with a **green bar** are associated with lower risk."
            )
            st.plotly_chart(
                target_correlation_chart(df, target, "Feature Correlation with Stroke"),
                width='stretch'
            )

        with tab2:
            st.markdown(
                "This heatmap shows the correlation between every pair of features. "
                "Dark red means strong positive correlation, dark blue means strong negative correlation."
            )
            st.plotly_chart(
                correlation_heatmap(df, target, "Stroke — Full Correlation Heatmap"),
                width='stretch'
            )

    else:

        df = load_diabetes()
        target = "Diabetes"

        tab1, tab2 = st.tabs(["Feature Correlation with Diabetes", "Full Correlation Heatmap"])

        with tab1:
            st.markdown(
                "This chart shows how strongly each feature is linked to diabetes. "
                "Features with a **red bar** are associated with higher risk. "
                "Features with a **green bar** are associated with lower risk."
            )
            st.plotly_chart(
                target_correlation_chart(df, target, "Feature Correlation with Diabetes"),
                width='stretch'
            )

        with tab2:
            st.markdown(
                "This heatmap shows the correlation between every pair of features. "
                "Dark red means strong positive correlation, dark blue means strong negative correlation."
            )
            st.plotly_chart(
                correlation_heatmap(df, target, "Diabetes — Full Correlation Heatmap"),
                width='stretch'
            )

    st.divider()

    st.info(
        "💡 **How to read this:** A correlation of 1.0 means two features move perfectly together. "
        "A correlation of -1.0 means they move in opposite directions. "
        "A correlation near 0 means there is little to no relationship between them."
    )


if __name__ == "__main__":
    main()