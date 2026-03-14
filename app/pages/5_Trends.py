import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.storage import get_user_history, delete_user_history


def trend_chart(df, disease):

    subset = df[df["disease"] == disease].reset_index(drop=True)

    if subset.empty:
        return None

    fig = go.Figure()

    fig.add_hrect(y0=0, y1=40, fillcolor="green", opacity=0.05, line_width=0)
    fig.add_hrect(y0=40, y1=70, fillcolor="orange", opacity=0.05, line_width=0)
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.05, line_width=0)

    fig.add_trace(go.Scatter(
        x=subset["date"],
        y=subset["probability"],
        mode="lines+markers",
        name=disease,
        line=dict(width=3, color="steelblue"),
        marker=dict(size=8),
        text=subset["prediction"],
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Risk: %{y:.1f}%<br>"
            "Result: %{text}<extra></extra>"
        )
    ))

    # Trend line
    if len(subset) >= 2:
        import numpy as np
        x_num = list(range(len(subset)))
        z = np.polyfit(x_num, subset["probability"], 1)
        p = np.poly1d(z)
        trend_y = [p(i) for i in x_num]
        direction = "improving ✅" if z[0] < 0 else "worsening ⚠️"

        fig.add_trace(go.Scatter(
            x=subset["date"],
            y=trend_y,
            mode="lines",
            name=f"Trend ({direction})",
            line=dict(width=2, dash="dash", color="gray")
        ))

    fig.update_layout(
        title=f"{disease} Risk Trend Over Time",
        xaxis_title="Date",
        yaxis_title="Risk Score (%)",
        yaxis=dict(range=[0, 100]),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(tickangle=-30)
    )

    return fig


def summary_metrics(df, disease):

    subset = df[df["disease"] == disease]

    if subset.empty or len(subset) < 2:
        return

    latest = subset.iloc[-1]["probability"]
    earliest = subset.iloc[0]["probability"]
    avg = subset["probability"].mean()
    best = subset["probability"].min()
    worst = subset["probability"].max()
    change = latest - earliest

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Latest Risk",
            value=f"{latest:.1f}%",
            delta=f"{change:+.1f}% since first prediction",
            delta_color="inverse"
        )

    with col2:
        st.metric(label="Average Risk", value=f"{avg:.1f}%")

    with col3:
        st.metric(label="Best Result", value=f"{best:.1f}%")

    with col4:
        st.metric(label="Worst Result", value=f"{worst:.1f}%")


def main():

    st.set_page_config(
        page_title="Trends - AI Health Predictor",
        layout="wide"
    )

    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    st.title("📈 Risk Trend Analysis")
    st.markdown(
        "Track how your predicted risk scores have changed over time. "
        "Each time you make a prediction on the Predictor page and save it, "
        "it will appear here. Requires at least 2 saved predictions to show a trend."
    )

    st.divider()

    # ── Username input ────────────────────────────────────────
    st.subheader("👤 Your Profile")
    st.markdown(
        "Enter your name to load your saved prediction history. "
        "Use the same name each time to keep your history consistent."
    )

    col1, col2 = st.columns([3, 1])

    with col1:
        username = st.text_input(
            "Your Name",
            placeholder="e.g. John Doe",
            help="Enter the same name you used when saving predictions on the Predictor page."
        )

    with col2:
        st.write("")
        st.write("")
        if st.button("🗑️ Delete My History") and username:
            delete_user_history(username)
            st.success(f"History for **{username}** deleted.")

    if not username:
        st.info("Enter your name above to load your prediction history.")
        return

    # ── Load history ──────────────────────────────────────────
    records = get_user_history(username)

    if not records:
        st.warning(
            f"No saved predictions found for **{username}**. "
            "Go to the Predictor page, make a prediction, enter your name, "
            "and click **Save to History** to start tracking."
        )
        return

    df = pd.DataFrame(records)

    st.success(f"Loaded **{len(df)}** predictions for **{username}**.")

    st.divider()

    # ── Filter by disease ─────────────────────────────────────
    diseases = df["disease"].unique().tolist()

    selected = st.multiselect(
        "Filter by Disease",
        options=diseases,
        default=diseases
    )

    df_filtered = df[df["disease"].isin(selected)]

    if df_filtered.empty:
        st.warning("No predictions match the selected filter.")
        return

    st.divider()

    # ── Trend charts per disease ──────────────────────────────
    for disease in selected:

        st.subheader(f"{'❤️' if disease == 'Heart Disease' else '🧠' if disease == 'Stroke' else '🩸'} {disease}")

        summary_metrics(df_filtered, disease)

        fig = trend_chart(df_filtered, disease)

        if fig:
            st.plotly_chart(fig, width='stretch')
        else:
            st.info(f"Not enough data to plot a trend for {disease}. Add more predictions.")

        st.divider()

    # ── Full history table ────────────────────────────────────
    st.subheader("📋 Full Prediction History")

    display_df = df_filtered[["date", "disease", "probability", "prediction"]].copy()
    display_df.columns = ["Date", "Disease", "Risk %", "Result"]
    display_df = display_df.sort_values("Date", ascending=False).reset_index(drop=True)
    display_df.index += 1

    st.dataframe(display_df, width='stretch')


if __name__ == "__main__":
    main()