"""Halaman informasi proyek & eksplorasi data (EDA)."""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import load_artifacts, render_footer, render_sidebar_metrics, render_sidebar_nav

st.set_page_config(
    page_title="Tentang Proyek - Load Type Industri Baja",
    page_icon="ℹ️",
    layout="centered",
)
render_sidebar_nav("Tentang Proyek")

try:
    model, scaler_cleaning, scaler_awal, scaler_baru, metadata = load_artifacts()
except FileNotFoundError as e:
    st.error(f"File artefak model tidak ditemukan. Detail error: {e}")
    st.stop()

render_sidebar_metrics(metadata)


@st.cache_data
def load_raw_dataset():
    return pd.read_csv("data/Steel_industry_data.csv")

try:
    df = load_raw_dataset()
    dataset_available = True
except FileNotFoundError:
    dataset_available = False

st.header("📊 Dataset")

if dataset_available:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris", f"{df.shape[0]:,}")
    c2.metric("Kolom", df.shape[1])
    c3.metric("Missing", int(df.isna().sum().sum()))
    c4.metric("Kelas Target", df["Load_Type"].nunique())

    tab1, tab2, tab3 = st.tabs(["Distribusi Target", "Usage_kWh", "Data Mentah"])

    with tab1:
        fig = px.pie(
            df, names="Load_Type", hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig = px.histogram(
            df, x="Usage_kWh", color="Load_Type", nbins=40, barmode="overlay",
            opacity=0.65, color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.dataframe(df.head(8), width="stretch")
        with st.expander("Statistik deskriptif"):
            st.dataframe(df.describe(), width="stretch")
else:
    st.info("`data/Steel_industry_data.csv` tidak ditemukan, EDA dilewati.")

st.divider()

st.header("🧩 Fitur Model")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Numerik (cleaning)**")
    st.dataframe(pd.DataFrame({"fitur": metadata["fitur_numerik"]}), hide_index=True, width="stretch")
with c2:
    st.markdown("**Awal (scaler_awal)**")
    st.dataframe(pd.DataFrame({"fitur": metadata["fitur_awal"]}), hide_index=True, width="stretch")
with c3:
    st.markdown("**Rekayasa (scaler_baru)**")
    st.dataframe(pd.DataFrame({"fitur": metadata["fitur_baru"]}), hide_index=True, width="stretch")

st.divider()

st.header("🏆 Perbandingan Model")

metrics_df = (
    pd.DataFrame(metadata["all_models_metrics"])
    .T.rename(columns={"accuracy": "Accuracy", "f1_score_macro": "F1-Score (macro)"})
    .sort_values("Accuracy", ascending=False)
)

fig = px.bar(
    metrics_df.reset_index().rename(columns={"index": "Model"}),
    x="Model", y="Accuracy", color="Model", text_auto=".2%",
    color_discrete_sequence=px.colors.qualitative.Set2,
)
fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=320)
st.plotly_chart(fig, use_container_width=True)

if st.context.theme.type == "light":
    highlight_props = "background-color: #bbf7d0; color: #065f46;"
else:
    highlight_props = "background-color: #144016; color: white;"

with st.expander("Lihat tabel lengkap"):
    st.dataframe(
        metrics_df.style.format("{:.2%}").highlight_max(props=highlight_props, axis=0),
        width="stretch",
    )

st.success(
    f"Model Terbaik: **{metadata['best_model_name']}** "
    f"(Accuracy **{metadata['accuracy']:.2%}**, "
    f"F1-Score macro **{metadata['f1_score_macro']:.2%}**)"
)

render_footer()