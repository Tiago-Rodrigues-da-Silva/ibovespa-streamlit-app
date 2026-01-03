import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from datetime import datetime
from pandas.tseries.offsets import BDay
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
    df = pd.read_csv("dados/ibovespa.csv", sep=";")

    df["Data"] = pd.to_datetime(
        df["Data"],
        format="%d.%m.%Y",
        errors="coerce"
    )

    colunas_numericas = ["Último", "Abertura", "Máxima", "Mínima"]
    for col in colunas_numericas:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna().sort_values("Data").reset_index(drop=True)


def salvar_log(previsao_dict):
    os.makedirs("logs", exist_ok=True)
    log_df = pd.DataFrame([previsao_dict])
    log_path = "logs/previsoes_log.csv"

    if not os.path.exists(log_path):
        log_df.to_csv(log_path, index=False, sep=";")
    else:
        log_df.to_csv(log_path, mode="a", index=False, header=False, sep=";")


def carregar_ultimos_logs(n=10):
    log_path = "logs/previsoes_log.csv"

    if not os.path.exists(log_path):
        return None

    df_log = pd.read_csv(log_path, sep=";")
    df_log["timestamp"] = pd.to_datetime(df_log["timestamp"], errors="coerce")
    return df_log.sort_values("timestamp", ascending=False).head(n)


# =====================================================
# LOAD
# =====================================================
model = carregar_modelo()
df_hist = carregar_dados_historicos()
threshold_modelo = 0.65

metricas_modelo = {
    "Acurácia": 0.7667,
    "Precisão (Alta)": 0.74,
    "Recall (Alta)": 0.71,
    "F1-Score": 0.72,
    "ROC-AUC": 0.81,
    "Threshold": threshold_modelo
}

data_min = df_hist["Data"].min().date()
data_max = df_hist["Data"].max().date()
data_max_menos_1_util = (pd.to_datetime(data_max) - BDay(1)).date()

# =====================================================
# UI - TÍTULO
# =====================================================
st.title("📈 Previsão Direcional do IBOVESPA")

# =====================================================
# PERFORMANCE DO MODELO
# =====================================================
st.divider()
st.subheader("📌 Performance e Validação do Modelo")

c1, c2, c3 = st.columns(3)
c1.metric("Acurácia", f"{metricas_modelo['Acurácia']*100:.2f}%")
c2.metric("ROC-AUC", f"{metricas_modelo['ROC-AUC']:.2f}")
c3.metric("Threshold", f"{metricas_modelo['Threshold']*100:.0f}%")

c4, c5, c6 = st.columns(3)
c4.metric("Precisão (Alta)", f"{metricas_modelo['Precisão (Alta)']*100:.2f}%")
c5.metric("Recall (Alta)", f"{metricas_modelo['Recall (Alta)']*100:.2f}%")
c6.metric("F1-Score", f"{metricas_modelo['F1-Score']:.2f}")

# =====================================================
# FORMULÁRIO
# =====================================================
st.divider()
st.subheader("📅 Intervalo de Datas para Previsão")

with st.form("form_previsao"):
    col1, col2 = st.columns(2)

    with col1:
        data_inicio = st.date_input(
            "Data inicial",
            value=data_min,
            min_value=data_min,
            max_value=data_max_menos_1_util
        )

    with col2:
        data_fim = st.date_input(
            "Data final (última disponível)",
            value=data_max,
            disabled=True
        )

    submit = st.form_submit_button("🔮 Executar Previsão")

# =====================================================
# PREDIÇÃO + ANÁLISES TEMPORAIS
# =====================================================
if submit:

    df_intervalo = df_hist[
        (df_hist["Data"].dt.date >= data_inicio) &
        (df_hist["Data"].dt.date <= data_fim)
    ].copy()

    # =================================================
    # FEATURES DO MODELO
    # =================================================
    df_feat = gerar_features(df_intervalo)
    X_pred = df_feat[model.feature_names_in_].iloc[[-1]].fillna(0)

    proba_alta = float(model.predict_proba(X_pred)[0][1])
    direcao_texto = "ALTA" if proba_alta >= threshold_modelo else "QUEDA"
    direcao_display = f"{direcao_texto} {'📈' if direcao_texto == 'ALTA' else '📉'}"

    # =================================================
    # RESULTADO
    # =================================================
    st.divider()
    st.subheader("📊 Resultado da Previsão")

    c1, c2, c3 = st.columns(3)
    c1.metric("Probabilidade de Alta", f"{proba_alta*100:.2f}%")
    c2.metric("Threshold", f"{threshold_modelo*100:.0f}%")
    c3.metric("Direção Prevista", direcao_display)

    st.progress(float(min(proba_alta / threshold_modelo, 1.0)))

    # =================================================
    # 📈 TENDÊNCIA RECENTE (MÉDIAS MÓVEIS)
    # =================================================
    df_plot = df_intervalo.copy()
    df_plot["MM_5"] = df_plot["Último"].rolling(5).mean()
    df_plot["MM_10"] = df_plot["Último"].rolling(10).mean()

    st.subheader("📈 Tendência Recente do IBOVESPA")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df_plot["Data"], df_plot["Último"], label="Fechamento", linewidth=2)
    ax.plot(df_plot["Data"], df_plot["MM_5"], label="Média 5 dias", linestyle="--")
    ax.plot(df_plot["Data"], df_plot["MM_10"], label="Média 10 dias", linestyle=":")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    if df_plot["MM_5"].iloc[-1] < df_plot["MM_10"].iloc[-1]:
        st.warning("📉 Curto prazo abaixo do médio prazo → viés de queda")
    else:
        st.success("📈 Curto prazo acima do médio prazo → viés de alta")

    # =================================================
    # 📊 RETORNOS PERCENTUAIS (VOLATILIDADE)
    # =================================================
    df_plot["Retorno_%"] = df_plot["Último"].pct_change() * 100

    st.subheader("📊 Retornos Percentuais Diários")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(df_plot["Data"], df_plot["Retorno_%"])
    ax.axhline(0)
    ax.set_ylabel("%")
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    vol = df_plot["Retorno_%"].std()
    st.caption(f"📌 Volatilidade recente: {vol:.2f}% ao dia")

    if vol > 1.5:
        st.warning("⚠️ Alta volatilidade → maior risco direcional")

    # =================================================
    # 🎯 CONTEXTO DA DECISÃO
    # =================================================
    st.subheader("🎯 Decisão do Modelo")

    if proba_alta >= threshold_modelo:
        st.success(
            "📈 A probabilidade superou o threshold. "
            "O modelo indica cenário favorável de ALTA."
        )
    else:
        st.error(
            "📉 A probabilidade ficou abaixo do threshold. "
            "O modelo indica cenário favorável de QUEDA."
        )

    # =================================================
    # 🧠 INTERPRETAÇÃO TEMPORAL
    # =================================================
    st.subheader("🧠 Interpretação Temporal do Modelo")

    st.write(
        f"""
A previsão considera o período de **{data_inicio.strftime('%d/%m/%Y')}**
até **{data_fim.strftime('%d/%m/%Y')}**.

• Tendência recente: **{'negativa' if df_plot['MM_5'].iloc[-1] < df_plot['MM_10'].iloc[-1] else 'positiva'}**  
• Volatilidade média: **{vol:.2f}% ao dia**

Com base nesses padrões históricos, o modelo estimou
**{proba_alta*100:.2f}%** de probabilidade de ALTA,
resultando na previsão final de **{direcao_display}**.
"""
    )

    salvar_log({
        "timestamp": datetime.now(),
        "data_inicio": data_inicio,
        "data_fim": data_fim,
        "probabilidade_alta": proba_alta,
        "direcao_prevista": direcao_texto
    })

# =====================================================
# LOGS
# =====================================================
st.divider()
st.subheader("🧾 Últimas 10 Previsões")

df_logs = carregar_ultimos_logs(10)

if df_logs is not None:
    st.dataframe(
        df_logs.style.format({"probabilidade_alta": "{:.2%}"}),
        use_container_width=True
    )
else:
    st.info("Ainda não há registros de previsão.")

