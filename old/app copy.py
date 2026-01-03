import streamlit as st
import pandas as pd
import joblib
from features import gerar_features

# ======================================
# Config
# ======================================
st.set_page_config(page_title="Previsão IBOVESPA", layout="wide")

# ======================================
# Load model & data
# ======================================
model = joblib.load("modelo/modeloXGB_76_67.joblib")
df_hist = pd.read_csv("dados/ibovespa.csv")

# ======================================
# Interface
# ======================================
st.title("📈 Previsão Direcional IBOVESPA")

with st.form("entrada"):
    data = st.date_input("Data", value=pd.to_datetime("2025-08-15"))
    abertura = st.number_input("Abertura", value=136356.00)
    maxima = st.number_input("Máxima", value=136800.00)
    minima = st.number_input("Mínima", value=135900.00)
    ultimo = st.number_input("Último", value=136200.00)
    volume = st.text_input("Volume (ex: 10.0B)", "10.0B")
    var_pct = st.text_input("Variação % (ex: 0,45%)", "0,45%")

    submit = st.form_submit_button("🔮 Prever")

# ======================================
# Predição
# ======================================
if submit:
    nova_linha = pd.DataFrame([{
        "Data": data,
        "Último": ultimo,
        "Abertura": abertura,
        "Máxima": maxima,
        "Mínima": minima,
        "Vol.": volume,
        "Var%": var_pct
    }])

    df_full = pd.concat([df_hist, nova_linha], ignore_index=True)
    df_feat = gerar_features(df_full)

    features = model.feature_names_in_
    X = df_feat[features].iloc[[-1]].fillna(0)

    proba = model.predict_proba(X)[0][1]
    direcao = "📈 ALTA" if proba >= 0.5 else "📉 QUEDA"

    st.subheader("Resultado da Previsão")
    st.metric("Probabilidade de Alta", f"{proba*100:.2f}%")
    st.success(f"Direção prevista: {direcao}")
