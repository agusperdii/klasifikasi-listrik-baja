# Streamlit App: Klasifikasi Profil Beban Listrik pada Industri Baja 

Aplikasi Streamlit untuk memprediksi kategori beban listrik
(`Light_Load` / `Medium_Load` / `Maximum_Load`) pada industri baja.

Link Deployment: https://klasifikasi-baja.streamlit.app

## Proses Deployment

### 1. Membuat virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 2. Install dependency

```bash
pip install -r requirements.txt
```

### 3. Menyiapkan dataset

Pastikan `data/Steel_industry_data.csv` tersedia, dataset ini dipakai
`train.py` untuk training dan oleh halaman Tentang Proyek untuk
eksplorasi data.

### 4. Menjalankan script training untuk menghasilkan model

```bash
python train.py
```

Ini menghasilkan 6 file `.pkl` di folder `models/` (model, keempat
model pembanding, metadata, dan tiga scaler).

### 5. Menjalankan aplikasi

```bash
streamlit run app.py
```

Terbuka di `http://localhost:8501` dengan 3 halaman yang bisa dipilih
lewat menu di sidebar: **Prediksi**, **Batch Prediction**, **Tentang
Proyek**.

### 6. Mengupdate model (jika dataset berubah)

1. Jalankan ulang `python train.py`, file `.pkl` di `models/` otomatis
   tertimpa.
2. Restart `streamlit run app.py`.

### 7. Deploy ke Streamlit Community Cloud

1. Push seluruh folder (termasuk isi `models/`) ke repository GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), hubungkan
   repo tersebut.
3. Set **Main file path** ke `app.py`.
4. Deploy.
