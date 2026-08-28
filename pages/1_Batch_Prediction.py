"""Halaman Batch Prediction: unduh template CSV, upload, prediksi, unduh hasil."""

import pandas as pd
import streamlit as st

from utils import (
    RAW_COLUMNS,
    load_all_models,
    load_artifacts,
    make_template_csv,
    preprocess_batch,
    render_footer,
    render_sidebar_metrics,
    render_sidebar_nav,
)

COMPARE_ALL_LABEL = "Semua Model (Perbandingan)"

st.set_page_config(
    page_title="Batch Prediction - Load Type Industri Baja",
    page_icon="📦",
    layout="centered",
)
render_sidebar_nav("Batch Prediction")

try:
    _, scaler_cleaning, scaler_awal, scaler_baru, metadata = load_artifacts()
    all_models = load_all_models()
except FileNotFoundError as e:
    st.error(
        "File artefak model tidak ditemukan. Pastikan seluruh berkas .pkl "
        f"(termasuk all_models.pkl) tersedia di folder models/.\n\nDetail: {e}"
    )
    st.stop()

fitur_numerik = metadata["fitur_numerik"]
fitur_awal = metadata["fitur_awal"]
fitur_baru = metadata["fitur_baru"]
target_labels = metadata["target_labels"]
best_model_name = metadata["best_model_name"]
model_names = [best_model_name] + [n for n in all_models if n != best_model_name]
render_sidebar_metrics(metadata)

st.subheader("Prediksi Batch")

st.markdown("**1. Unduh Template**")
st.code(", ".join(RAW_COLUMNS), language="text")
st.download_button(
    label="Unduh Template CSV",
    data=make_template_csv(),
    file_name="template_batch_prediction.csv",
    mime="text/csv",
)

with st.expander("Keterangan kolom"):
    st.markdown(
        """
| Kolom | Keterangan |
|---|---|
| `Usage_kWh` | Pemakaian daya (kWh) |
| `Lagging_Current_Reactive.Power_kVarh` | Daya reaktif lagging (kVarh) |
| `Leading_Current_Reactive_Power_kVarh` | Daya reaktif leading (kVarh) |
| `Lagging_Current_Power_Factor` | Power factor lagging (0–100%) |
| `Leading_Current_Power_Factor` | Power factor leading (0–100%) |
| `NSM` | Number of Seconds from Midnight (0–86340) |
| `WeekStatus` | `Weekday` atau `Weekend` |
| `Bulan` | Angka 1–12 |
        """
    )

st.divider()

st.markdown("**2. Unggah Data & Jalankan Prediksi**")

model_choice = st.selectbox(
    "Model",
    model_names + [COMPARE_ALL_LABEL],
    format_func=lambda n: f"{n} (Model Terbaik)" if n == best_model_name else n,
)

uploaded_file = st.file_uploader("Pilih berkas CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df_input = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Berkas CSV tidak dapat dibaca: {e}")
        st.stop()

    missing_cols = [c for c in RAW_COLUMNS if c not in df_input.columns]
    if missing_cols:
        st.error(
            "Kolom berikut tidak ditemukan pada berkas yang diunggah: "
            f"{', '.join(missing_cols)}. Gunakan template sebagai acuan."
        )
        st.stop()

    invalid_week = set(df_input["WeekStatus"].unique()) - {"Weekday", "Weekend"}
    if invalid_week:
        st.error(
            "Kolom WeekStatus hanya menerima nilai 'Weekday' atau 'Weekend'. "
            f"Ditemukan nilai tidak valid: {sorted(invalid_week)}."
        )
        st.stop()

    if df_input[RAW_COLUMNS].isna().any().any():
        st.error("Terdapat nilai kosong pada kolom input. Perbaiki data lalu unggah kembali.")
        st.stop()

    st.success(f"Berkas terbaca: **{len(df_input)} baris** siap diproses.")
    st.dataframe(df_input.head(), width="stretch")

    if st.button("Jalankan Prediksi", type="primary"):
        with st.spinner("Memproses data..."):
            try:
                X_batch = preprocess_batch(
                    df_input[RAW_COLUMNS],
                    scaler_cleaning,
                    scaler_awal,
                    scaler_baru,
                    fitur_numerik,
                    fitur_awal,
                    fitur_baru,
                )
            except Exception as e:
                st.error(f"Prediksi gagal dijalankan: {e}")
                st.stop()

            result_df = df_input.copy()

            if model_choice == COMPARE_ALL_LABEL:
                pred_cols = []
                for name in model_names:
                    m = all_models[name]
                    col_name = f"Pred_{name}"
                    result_df[col_name] = [target_labels[p] for p in m.predict(X_batch)]
                    pred_cols.append(col_name)

                pred_matrix = result_df[pred_cols]
                result_df["Consensus"] = pred_matrix.mode(axis=1)[0]
                result_df["Agreement"] = pred_matrix.eq(result_df["Consensus"], axis=0).sum(
                    axis=1
                ).astype(str) + f"/{len(model_names)}"
            else:
                chosen_model = all_models[model_choice]
                pred_encoded = chosen_model.predict(X_batch)
                result_df["Predicted_Load_Type"] = [target_labels[p] for p in pred_encoded]

                if hasattr(chosen_model, "predict_proba"):
                    proba = chosen_model.predict_proba(X_batch)
                    for i, label in target_labels.items():
                        result_df[f"Proba_{label}"] = proba[:, i]

        st.divider()
        st.markdown("**3. Hasil Prediksi**")
        st.dataframe(result_df, width="stretch")

        if model_choice == COMPARE_ALL_LABEL:
            n_full_agree = (result_df["Agreement"] == f"{len(model_names)}/{len(model_names)}").sum()
            st.caption(
                f"{n_full_agree}/{len(result_df)} baris ({n_full_agree / len(result_df):.1%}) "
                f"diprediksi sama oleh seluruh model."
            )
            st.bar_chart(result_df["Consensus"].value_counts())
        else:
            st.bar_chart(result_df["Predicted_Load_Type"].value_counts())

        st.download_button(
            label="Unduh Hasil Prediksi (CSV)",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_batch_prediction.csv",
            mime="text/csv",
        )

render_footer()