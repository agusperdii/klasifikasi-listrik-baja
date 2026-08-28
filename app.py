"""Halaman Prediksi (form satu baris data)."""

import pandas as pd
import streamlit as st

from utils import (
    PRESETS,
    load_all_models,
    load_artifacts,
    preprocess_batch,
    render_footer,
    render_sidebar_metrics,
    render_sidebar_nav,
)

COMPARE_ALL_LABEL = "🔀 Semua Model (Bandingkan)"

st.set_page_config(
    page_title="Klasifikasi Load Type - Industri Baja",
    layout="centered",
)
render_sidebar_nav("Prediksi")


try:
    _, scaler_cleaning, scaler_awal, scaler_baru, metadata = load_artifacts()
    all_models = load_all_models()
except FileNotFoundError as e:
    st.error(
        "File artefak model tidak ditemukan. Pastikan folder models/ berisi:\n\n"
        "- model_load_type.pkl\n- scaler_cleaning.pkl\n"
        "- scaler_awal.pkl\n- scaler_baru.pkl\n- model_metadata.pkl\n"
        "- all_models.pkl\n\n"
        f"Detail error: {e}"
    )
    st.stop()

fitur_numerik = metadata["fitur_numerik"]
fitur_awal = metadata["fitur_awal"]
fitur_baru = metadata["fitur_baru"]
target_labels = metadata["target_labels"]
model_metrics = metadata["all_models_metrics"]
best_model_name = metadata["best_model_name"]
model_names = [best_model_name] + [n for n in all_models if n != best_model_name]
render_sidebar_metrics(metadata)


DEFAULT_VALUES = {
    "usage_kwh": 25.0,
    "lagging_reactive": 10.0,
    "leading_reactive": 0.0,
    "lagging_pf": 80.0,
    "leading_pf": 100.0,
    "nsm": 32_400,
    "week_status": "Weekday",
    "bulan": 1,
}
for field, default_value in DEFAULT_VALUES.items():
    st.session_state.setdefault(field, default_value)


def apply_preset(preset_name: str):
    for field, value in PRESETS[preset_name].items():
        st.session_state[field] = value

st.subheader("Prediksi Manual")
st.write("**Preset:**")
preset_col1, preset_col2, preset_col3 = st.columns(3)
preset_col1.button(
    "🟢 Contoh Light Load", on_click=apply_preset, args=("Light_Load",), width="stretch"
)
preset_col2.button(
    "🟡 Contoh Medium Load", on_click=apply_preset, args=("Medium_Load",), width="stretch"
)
preset_col3.button(
    "🔴 Contoh Maximum Load", on_click=apply_preset, args=("Maximum_Load",), width="stretch"
)

model_choice = st.selectbox(
    "Model",
    model_names + [COMPARE_ALL_LABEL],
    format_func=lambda n: f"⭐ {n} (Model Terbaik)" if n == best_model_name else n,
)

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        usage_kwh = st.number_input("Usage (kWh)", min_value=0.0, step=0.1, key="usage_kwh")
        lagging_reactive = st.number_input(
            "Lagging Current Reactive Power (kVarh)",
            min_value=0.0,
            step=0.1,
            key="lagging_reactive",
        )
        leading_reactive = st.number_input(
            "Leading Current Reactive Power (kVarh)",
            min_value=0.0,
            step=0.1,
            key="leading_reactive",
        )
        lagging_pf = st.number_input(
            "Lagging Current Power Factor (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.1,
            key="lagging_pf",
        )

    with col2:
        leading_pf = st.number_input(
            "Leading Current Power Factor (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.1,
            key="leading_pf",
        )
        nsm = st.slider(
            "NSM (detik sejak tengah malam)",
            min_value=0,
            max_value=86_340,
            step=60,
            key="nsm",
        )
        week_status = st.selectbox("Status Hari", ["Weekday", "Weekend"], key="week_status")
        bulan = st.selectbox("Bulan", list(range(1, 13)), key="bulan")

    submitted = st.form_submit_button("Prediksi Load Type")

if submitted:
    df_raw = pd.DataFrame(
        [
            {
                "Usage_kWh": usage_kwh,
                "Lagging_Current_Reactive.Power_kVarh": lagging_reactive,
                "Leading_Current_Reactive_Power_kVarh": leading_reactive,
                "Lagging_Current_Power_Factor": lagging_pf,
                "Leading_Current_Power_Factor": leading_pf,
                "NSM": nsm,
                "WeekStatus": week_status,
                "Bulan": bulan,
            }
        ]
    )
    X_input = preprocess_batch(
        df_raw, scaler_cleaning, scaler_awal, scaler_baru, fitur_numerik, fitur_awal, fitur_baru
    )

    if model_choice == COMPARE_ALL_LABEL:
        rows = []
        proba_by_model = {}
        for name in model_names:
            m = all_models[name]
            pred_label = target_labels[m.predict(X_input)[0]]
            metrics = model_metrics.get(name, {})
            rows.append(
                {
                    "Model": name,
                    "Prediksi": pred_label,
                    "Accuracy": metrics.get("accuracy"),
                    "F1 (macro)": metrics.get("f1_score_macro"),
                }
            )
            if hasattr(m, "predict_proba"):
                proba_by_model[name] = m.predict_proba(X_input)[0]

        result_df = pd.DataFrame(rows)
        st.dataframe(
            result_df.style.format({"Accuracy": "{:.2%}", "F1 (macro)": "{:.2%}"}),
            width="stretch",
            hide_index=True,
        )

        pred_counts = result_df["Prediksi"].value_counts()
        if len(pred_counts) == 1:
            st.success(f"### Semua model sepakat: **{pred_counts.index[0]}**")
        else:
            majority_label = pred_counts.idxmax()
            st.warning(
                f"### Model tidak sepakat, mayoritas memprediksi **{majority_label}** "
                f"({pred_counts.max()}/{len(result_df)} model)."
            )

        if proba_by_model:
            st.write("**Probabilitas per model:**")
            proba_df = pd.DataFrame(
                proba_by_model, index=[target_labels[i] for i in range(len(target_labels))]
            )
            st.bar_chart(proba_df)
    else:
        chosen_model = all_models[model_choice]
        pred_encoded = chosen_model.predict(X_input)[0]
        pred_label = target_labels[pred_encoded]

        st.success(f"### Prediksi ({model_choice}): **{pred_label}**")
        metrics = model_metrics.get(model_choice)
        if metrics:
            st.caption(
                f"Accuracy model ini: **{metrics['accuracy']:.2%}** · "
                f"F1-Score (macro): **{metrics['f1_score_macro']:.2%}**"
            )

        if hasattr(chosen_model, "predict_proba"):
            proba = chosen_model.predict_proba(X_input)[0]
            proba_df = pd.DataFrame(
                {"Load Type": [target_labels[i] for i in range(len(proba))], "Probabilitas": proba}
            ).sort_values("Probabilitas", ascending=False)
            st.bar_chart(proba_df.set_index("Load Type"))
            
st.caption("Jam otomatis dihitung dari NSM (NSM // 3600).")

render_footer()
