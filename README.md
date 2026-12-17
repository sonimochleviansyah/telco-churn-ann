# TA-10: Prediksi Customer Churn Telco dengan ANN

Klasifikasi biner (Churn Yes/No) memakai Artificial Neural Network (Keras/TensorFlow).
Dataset: Telco Customer Churn (IBM Sample Data / Kaggle `blastchar/telco-customer-churn`), 7.043 baris, 21 kolom.

## Struktur

- `TA10_ANN_Telco_Churn.ipynb` : notebook (EDA, preprocessing, model, training, grafik, evaluasi)
- `app.py` : aplikasi Streamlit untuk prediksi churn
- `model/` : model terlatih (`churn_ann.keras`), scaler, dan daftar kolom fitur
- `data/telco.csv` : dataset
- `requirements.txt`

## Cara menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Untuk melatih ulang, buka notebook dan jalankan semua sel (`pip install jupyter matplotlib seaborn` jika belum ada).

## Hasil (test set, 1.409 data)

Akurasi 79,1% | Churn: precision 0,62, recall 0,54, F1 0,58. Data tidak seimbang (26,5% churn), sehingga akurasi saja tidak cukup; lihat analisis di notebook.

## Deployment

Push repo ke GitHub, lalu deploy di Streamlit Community Cloud (https://telco-churn-ann-8zpcuvyssiuycoae2sykqg.streamlit.app/) dengan file utama `app.py`.

# Author

Nama : Soni Moch Leviansyah
Nim : 301240030
