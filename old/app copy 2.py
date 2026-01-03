import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from datetime import datetime
from features import gerar_features

# =====================================================
# CONFIGURAÇÃO DA PÁGINA
# =====================================================
st.set_page_config(
    page_title="Deploy Modelo IBOVESPA | FIAP",
    layout="wide"
)

# =====================================================
# FUNÇÕES AUXILIARES
# =====================================================
@st.cache_resource
def carregar_modelo():
    return joblib.load("modelo/modeloXGB_76_67.joblib")


@st.cache_data
def carregar_dados_historicos():
    df = pd.read_csv("dados/ibovespa.csv")
    df["Data"] = pd.to_datetime(df["Data"], dayfirst=True, errors="coerce")

    # Correção PT-BR → float
    colunas_numericas = ["Último", "Abertura", "Máxima", "Mínima"]
    for col in colunas_numericas:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False)
            .astype(float)
        )

    return df.dropna().sort_values("Data").reset_index(drop=True)


def salvar_log(previsao_dict):
    os.makedirs("logs", exist_ok=True)
    log_df = pd.DataFrame([previsao_dict])
    log_path = "logs/previsoes_log.csv"

    if not os.path.exists(log_path):
        log_df.to_csv(log_path, index=False)
    else:
        log_df.to_csv(log_path, mode="a", index=False, header=False)


# =====================================================
# LOAD
# =====================================================
model = carregar_modelo()
df_hist = carregar_dados_historicos()
threshold_modelo = 0.65  # valor encontrado no treino

# =====================================================
# UI - TÍTULO
# =====================================================
st.title("📈 Previsão Direcional do IBOVESPA")
st.markdown(
    """
Esta aplicação demonstra o **deploy de um modelo de Machine Learning**
para previsão direcional do **IBOVESPA**, conforme proposto no  
**Tech Challenge – Fase 4 (FIAP)**.
"""
)

# =====================================================
# UI - FORMULÁRIO
# =====================================================
st.subheader("🔢 Entrada de Dados (Simulação de Mercado)")

with st.form("form_previsao"):
    col1, col2 = st.columns(2)

    with col1:
        data = st.date_input("Data", value=pd.to_datetime("2025-08-15"))
        abertura = st.number_input("Abertura (pts)", value=136000.00)
        maxima = st.number_input("Máxima (pts)", value=138800.00)
        minima = st.number_input("Mínima (pts)", value=135900.00)

    with col2:
        ultimo = st.number_input("Último / Fechamento (pts)", value=138650.00)
        volume = st.text_input("Volume (ex: 28.0B)", "28.0B")
        var_pct = st.text_input("Variação % (ex: 1,45%)", "1,45%")

    submit = st.form_submit_button("🔮 Executar Previsão")

# =====================================================
# PREDIÇÃO
# =====================================================
if submit:
    nova_linha = pd.DataFrame([{
        "Data": pd.to_datetime(data),
        "Último": ultimo,
        "Abertura": abertura,
        "Máxima": maxima,
        "Mínima": minima,
        "Vol.": volume,
        "Var%": var_pct
    }])

    df_full = pd.concat([df_hist, nova_linha], ignore_index=True)
    df_feat = gerar_features(df_full)

    features_modelo = model.feature_names_in_
    X_pred = df_feat[features_modelo].iloc[[-1]].fillna(0)

    proba_alta = model.predict_proba(X_pred)[0][1]
    direcao = "ALTA 📈" if proba_alta >= threshold_modelo else "QUEDA 📉"

    # =================================================
    # RESULTADO
    # =================================================
    st.divider()
    st.subheader("📊 Resultado da Previsão")

    c1, c2, c3 = st.columns(3)
    c1.metric("Probabilidade de Alta", f"{proba_alta*100:.2f}%")
    c2.metric("Threshold do Modelo", f"{threshold_modelo*100:.2f}%")
    c3.metric("Direção Prevista", direcao)

    # =================================================
    # GRÁFICO HISTÓRICO
    # =================================================
    st.subheader("📉 Contexto Histórico do IBOVESPA")

    df_plot = df_hist.tail(252)

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        df_plot["Data"],
        df_plot["Último"],
        label="Fechamento Histórico (12 meses)",
        linewidth=2
    )

    ax.scatter(
        nova_linha["Data"],
        nova_linha["Último"],
        color="red",
        s=120,
        zorder=5,
        label="Entrada do Usuário"
    )

    ax.set_title("IBOVESPA — Histórico vs Entrada do Usuário")
    ax.set_xlabel("Data")
    ax.set_ylabel("Pontos do Índice")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)

    # =================================================
    # LOG DE USO
    # =================================================
    salvar_log({
        "timestamp": datetime.now(),
        "data": data,
        "abertura": abertura,
        "maxima": maxima,
        "minima": minima,
        "ultimo": ultimo,
        "volume": volume,
        "var_pct": var_pct,
        "probabilidade_alta": proba_alta,
        "direcao_prevista": direcao
    })

    with st.expander("🔎 Detalhes Técnicos do Modelo"):
        st.markdown(
            """
- Modelo: **XGBoost Classifier**
- Tipo: Classificação Direcional (Alta vs Queda)
- Janela temporal: Séries temporais do IBOVESPA
- Threshold otimizado via validação temporal
- Features técnicas (RSI, MACD, Médias, Volatilidade, etc.)
"""
        )
