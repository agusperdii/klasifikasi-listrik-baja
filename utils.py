"""Artefak loading & pipeline preprocessing bersama."""

import numpy as np
import pandas as pd
import joblib
import streamlit as st

APP_TITLE = "Klasifikasi Profil Beban Listrik pada Industri Baja"

PAGE_PATHS = {
    "Prediksi": "app.py",
    "Batch Prediction": "pages/1_Batch_Prediction.py",
    "Tentang Proyek": "pages/2_Tentang_Proyek.py",
}


def render_sidebar_nav(current_page: str):
    with st.sidebar.container(gap="large"):
        st.markdown(
            f"""
            <div style="
                background-color: rgba(120, 120, 120, 0.15);
                border-radius: 12px;
                padding: 0.9rem 1rem;
            ">
                <p style="margin: 0; font-size: 1.15rem; font-weight: 700; line-height: 1.35;">
                    {APP_TITLE}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page_names = list(PAGE_PATHS.keys())
        choice = st.radio("Menu", page_names, index=page_names.index(current_page))
    if choice != current_page:
        st.switch_page(PAGE_PATHS[choice])


def render_sidebar_metrics(metadata: dict):
    best_name = metadata["best_model_name"]
    rows = sorted(
        metadata["all_models_metrics"].items(), key=lambda kv: kv[1]["accuracy"], reverse=True
    )
    metrics_df = pd.DataFrame(
        [
            {
                "Model": f"⭐ {name}" if name == best_name else name,
                "Acc.": f"{m['accuracy']:.1%}",
                "F1": f"{m['f1_score_macro']:.1%}",
            }
            for name, m in rows
        ]
    )

    with st.sidebar.container(gap="medium"):
        st.divider()
        st.caption("Akurasi Model")
        st.table(metrics_df, hide_index=True)


def render_footer():
    st.divider()
    st.caption("Copyright © 2026 Kursus Data Science, Universitas Gunadarma")
    st.caption("https://www.hpc-hub.gunadarma.ac.id/")


RAW_COLUMNS = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
    "WeekStatus",
    "Bulan",
]


MODELS_DIR = "models"


@st.cache_resource
def load_artifacts():
    model = joblib.load(f"{MODELS_DIR}/model_load_type.pkl")
    scaler_cleaning = joblib.load(f"{MODELS_DIR}/scaler_cleaning.pkl")
    scaler_awal = joblib.load(f"{MODELS_DIR}/scaler_awal.pkl")
    scaler_baru = joblib.load(f"{MODELS_DIR}/scaler_baru.pkl")
    metadata = joblib.load(f"{MODELS_DIR}/model_metadata.pkl")
    return model, scaler_cleaning, scaler_awal, scaler_baru, metadata


@st.cache_resource
def load_all_models() -> dict:
    return joblib.load(f"{MODELS_DIR}/all_models.pkl")


def preprocess_batch(
    df_raw: pd.DataFrame,
    scaler_cleaning,
    scaler_awal,
    scaler_baru,
    fitur_numerik: list,
    fitur_awal: list,
    fitur_baru: list,
) -> pd.DataFrame:
    df = df_raw.copy()
    df["Jam"] = (df["NSM"] // 3600).astype(int)
    df["WeekStatus_enc"] = df["WeekStatus"].map({"Weekday": 0, "Weekend": 1}).astype(int)

    scaled_numerik = scaler_cleaning.transform(df[fitur_numerik])
    df_clean = pd.DataFrame(scaled_numerik, columns=fitur_numerik, index=df.index)
    df_clean["WeekStatus_enc"] = df["WeekStatus_enc"].values

    df_fe = df_clean.copy()
    df_fe["Jam_sin"] = np.sin(2 * np.pi * df_fe["Jam"] / 24)
    df_fe["Jam_cos"] = np.cos(2 * np.pi * df_fe["Jam"] / 24)
    df_fe["Bulan_sin"] = np.sin(2 * np.pi * df_fe["Bulan"] / 12)
    df_fe["Bulan_cos"] = np.cos(2 * np.pi * df_fe["Bulan"] / 12)

    df_fe["Total_Reactive_Power"] = (
        df_fe["Lagging_Current_Reactive.Power_kVarh"]
        + df_fe["Leading_Current_Reactive_Power_kVarh"]
    )
    df_fe["Power_Ratio"] = df_fe["Usage_kWh"] / (df_fe["Total_Reactive_Power"] + 0.01)
    df_fe["PF_Diff"] = (
        df_fe["Lagging_Current_Power_Factor"] - df_fe["Leading_Current_Power_Factor"]
    )
    df_fe["Usage_x_LagPF"] = df_fe["Usage_kWh"] * df_fe["Lagging_Current_Power_Factor"]

    X_awal_scaled = pd.DataFrame(
        scaler_awal.transform(df_fe[fitur_awal]),
        columns=[f"{f}_scaled" for f in fitur_awal],
        index=df.index,
    )
    X_baru_scaled = pd.DataFrame(
        scaler_baru.transform(df_fe[fitur_baru]),
        columns=[f"{f}_scaled" for f in fitur_baru],
        index=df.index,
    )

    return pd.concat([X_awal_scaled, X_baru_scaled], axis=1)


PRESETS = {
    "Light_Load": {
        "usage_kwh": 3.31,
        "lagging_reactive": 5.08,
        "leading_reactive": 0.0,
        "lagging_pf": 54.59,
        "leading_pf": 100.0,
        "nsm": 27000,
        "week_status": "Weekday",
        "bulan": 11,
    },
    "Medium_Load": {
        "usage_kwh": 34.42,
        "lagging_reactive": 4.14,
        "leading_reactive": 0.07,
        "lagging_pf": 99.28,
        "leading_pf": 100.0,
        "nsm": 72000,
        "week_status": "Weekday",
        "bulan": 6,
    },
    "Maximum_Load": {
        "usage_kwh": 56.63,
        "lagging_reactive": 27.14,
        "leading_reactive": 0.0,
        "lagging_pf": 90.18,
        "leading_pf": 100.0,
        "nsm": 57600,
        "week_status": "Weekday",
        "bulan": 6,
    },
}


def make_template_csv() -> bytes:
    template = pd.DataFrame(
        [
            {
                "Usage_kWh": 3.35,
                "Lagging_Current_Reactive.Power_kVarh": 2.38,
                "Leading_Current_Reactive_Power_kVarh": 0.0,
                "Lagging_Current_Power_Factor": 81.52,
                "Leading_Current_Power_Factor": 100.0,
                "NSM": 3600,
                "WeekStatus": "Weekday",
                "Bulan": 12,
            },
            {
                "Usage_kWh": 4.9,
                "Lagging_Current_Reactive.Power_kVarh": 0.0,
                "Leading_Current_Reactive_Power_kVarh": 25.74,
                "Lagging_Current_Power_Factor": 100.0,
                "Leading_Current_Power_Factor": 18.7,
                "NSM": 75600,
                "WeekStatus": "Weekend",
                "Bulan": 2,
            },
            {
                "Usage_kWh": 40.57,
                "Lagging_Current_Reactive.Power_kVarh": 3.31,
                "Leading_Current_Reactive_Power_kVarh": 0.61,
                "Lagging_Current_Power_Factor": 99.67,
                "Leading_Current_Power_Factor": 99.99,
                "NSM": 47700,
                "WeekStatus": "Weekday",
                "Bulan": 12,
            },
            {
                "Usage_kWh": 3.56,
                "Lagging_Current_Reactive.Power_kVarh": 0.0,
                "Leading_Current_Reactive_Power_kVarh": 13.54,
                "Lagging_Current_Power_Factor": 100.0,
                "Leading_Current_Power_Factor": 25.43,
                "NSM": 45000,
                "WeekStatus": "Weekend",
                "Bulan": 8,
            },
            {
                "Usage_kWh": 99.04,
                "Lagging_Current_Reactive.Power_kVarh": 55.98,
                "Leading_Current_Reactive_Power_kVarh": 0.07,
                "Lagging_Current_Power_Factor": 87.06,
                "Leading_Current_Power_Factor": 100.0,
                "NSM": 43200,
                "WeekStatus": "Weekday",
                "Bulan": 9,
            },
            {
                "Usage_kWh": 78.26,
                "Lagging_Current_Reactive.Power_kVarh": 37.94,
                "Leading_Current_Reactive_Power_kVarh": 0.0,
                "Lagging_Current_Power_Factor": 89.98,
                "Leading_Current_Power_Factor": 100.0,
                "NSM": 42300,
                "WeekStatus": "Weekend",
                "Bulan": 7,
            },
            {
                "Usage_kWh": 36.76,
                "Lagging_Current_Reactive.Power_kVarh": 20.81,
                "Leading_Current_Reactive_Power_kVarh": 0.0,
                "Lagging_Current_Power_Factor": 87.02,
                "Leading_Current_Power_Factor": 100.0,
                "NSM": 65700,
                "WeekStatus": "Weekend",
                "Bulan": 10,
            },
            {
                "Usage_kWh": 44.35,
                "Lagging_Current_Reactive.Power_kVarh": 32.47,
                "Leading_Current_Reactive_Power_kVarh": 0.0,
                "Lagging_Current_Power_Factor": 80.69,
                "Leading_Current_Power_Factor": 100.0,
                "NSM": 29700,
                "WeekStatus": "Weekday",
                "Bulan": 3,
            },
            {
                "Usage_kWh": 41.58,
                "Lagging_Current_Reactive.Power_kVarh": 29.7,
                "Leading_Current_Reactive_Power_kVarh": 0.07,
                "Lagging_Current_Power_Factor": 81.37,
                "Leading_Current_Power_Factor": 100.0,
                "NSM": 29700,
                "WeekStatus": "Weekday",
                "Bulan": 11,
            },
            {
                "Usage_kWh": 52.52,
                "Lagging_Current_Reactive.Power_kVarh": 24.73,
                "Leading_Current_Reactive_Power_kVarh": 0.0,
                "Lagging_Current_Power_Factor": 90.47,
                "Leading_Current_Power_Factor": 100.0,
                "NSM": 52200,
                "WeekStatus": "Weekend",
                "Bulan": 11,
            },
        ]
    )
    return template.to_csv(index=False).encode("utf-8")
