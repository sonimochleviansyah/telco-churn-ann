import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Prediksi Churn Telco", page_icon="📞")


@st.cache_resource
def load_assets():
    model = load_model("model/churn_ann.keras")
    scaler = joblib.load("model/scaler.joblib")
    with open("model/feature_columns.json") as f:
        meta = json.load(f)
    return model, scaler, meta["columns"]


def build_features(inp: dict, columns: list) -> pd.DataFrame:
    """Ubah input form menjadi vektor fitur dengan urutan kolom yang sama seperti saat training."""
    row = pd.DataFrame([inp])
    cat_cols = row.select_dtypes(include="object").columns.tolist()
    row = pd.get_dummies(row, columns=cat_cols, drop_first=False, dtype=int)
    return row.reindex(columns=columns, fill_value=0)


def predict(inp: dict, model, scaler, columns):
    X = scaler.transform(build_features(inp, columns))
    return float(model.predict(X, verbose=0)[0][0])


st.title("📞 Prediksi Customer Churn Telco")
st.caption("Model: Artificial Neural Network (Keras). Dataset: Telco Customer Churn (IBM).")
model, scaler, columns = load_assets()

yn = ["Yes", "No"]
c1, c2 = st.columns(2)
with c1:
    st.subheader("Profil Pelanggan")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    partner = st.selectbox("Partner", yn)
    dependents = st.selectbox("Dependents", yn)
    tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 12)
    st.subheader("Tagihan")
    contract = st.selectbox("Kontrak", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", yn)
    payment = st.selectbox("Metode Pembayaran", ["Electronic check", "Mailed check",
                                                 "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Biaya bulanan ($)", 18.0, 120.0, 70.0, step=0.5)
    total = st.number_input("Total biaya ($)", 0.0, 9000.0, float(monthly * max(tenure, 1)), step=10.0)
with c2:
    st.subheader("Layanan")
    phone = st.selectbox("Phone Service", yn)
    multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    opts = (["Yes", "No"] if internet != "No" else ["No internet service"])
    sec = st.selectbox("Online Security", opts)
    backup = st.selectbox("Online Backup", opts)
    protect = st.selectbox("Device Protection", opts)
    tech = st.selectbox("Tech Support", opts)
    stv = st.selectbox("Streaming TV", opts)
    smov = st.selectbox("Streaming Movies", opts)

if st.button("Prediksi", type="primary"):
    data = {"SeniorCitizen": senior, "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
            "gender": gender, "Partner": partner, "Dependents": dependents, "PhoneService": phone,
            "MultipleLines": multi, "InternetService": internet, "OnlineSecurity": sec,
            "OnlineBackup": backup, "DeviceProtection": protect, "TechSupport": tech,
            "StreamingTV": stv, "StreamingMovies": smov, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment}
    p = predict(data, model, scaler, columns)
    st.metric("Probabilitas churn", f"{p:.1%}")
    st.progress(min(max(p, 0.0), 1.0))
    if p > 0.5:
        st.error("⚠️ Pelanggan diprediksi **AKAN CHURN**. Pertimbangkan penawaran retensi.")
    else:
        st.success("✅ Pelanggan diprediksi **TIDAK CHURN**.")
