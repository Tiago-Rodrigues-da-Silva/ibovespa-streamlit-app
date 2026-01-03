import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from datetime import date

# =========================================================
# CONFIGURAÇÕES GERAIS
# =========================================================
st.set_page_config(
    page_title="Previsão IBOVESPA",
    layout="wide"
)

MODELO_PATH = "modelo/modeloXGB_76_67.joblib"
DADOS_PATH = "dados/ibovespa.csv"
MELHOR_THR = 0.50

# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================
def parse_vol(v):
    if pd.isna(v):
        return np.nan

    v = str(v).strip().replace("\u2212", "-")
    v = v.replace(".", "").replace(",", ".")

    mult = 1.0
    if v.endswith(("K", "k")):
        mult, v = 1_000, v[:-1]
    elif v.endswith(("M", "m")):
        mult, v = 1_000_000, v[:-1]
    elif v.endswith(("B", "b")):
        mult, v = 1_000_000_000, v[:-1]

    try:
        return float(v) * mult
    except:
        return np.nan


def preparar_dados(df):
    df = df.copy()

    df["Data"] = pd.to_datetime(df["Data"])

    df["Vol."] = df["Vol."].apply(parse_vol)

    for c in ["Último", "Abertura", "Máxima", "Mínima"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("Data").reset_index(drop=True)

    return df


def criar_features(df):
    df = df.copy()

    df["retorno"] = df["Último"].pct_change()

    df["mm_5"] = df["Último"].rolling(5).mean()
    df["mm_10"] = df["Último"].rolling(10).mean()
    df["mm_20"] = df["Último"].rolling(20).mean()

    df["vol_5"] = df["retorno"].rolling(5).std()
    df["vol_10"] = df["retorno"].rolling(10).std()

    df["lag_1"] = df["Último"].shift(1)
    df["lag_2"] = df["Último"].shift(2)
    df["lag_3"] = df["Último"].shift(3)

    return df


# ⚠️ FEATURES — DEVEM BATER COM O TREINO
features = [
    "Último",
    "Abertura",
    "Máxima",
    "Mínima",
    "Vol.",
    "retorno",
    "mm_5",
    "mm_10",
    "mm_20",
    "vol_5",
    "vol_10",
    "lag_1",
    "lag_2",
    "lag_3"
]

# =========================================================
# CARREGAMENTO DO MODELO
# =========================================================
@st.cache_resource
def carregar_modelo():
    return joblib.load(MODELO_PATH)

modelo = carregar_modelo()

# =========================================================
# INTERFACE
# =========================================================
st.title("📈 Previsão do IBOVESPA — Tempo Real")
st.markdown(
    "Insira os dados do último pregão e obtenha a **previsão de tendência para o próximo dia**."
)

# =========================================================
# CARREGAR BASE HISTÓRICA
# =========================================================
df = pd.read_csv(DADOS_PATH)
df = preparar_dados(df)

# =========================================================
# FORMULÁRIO DE ENTRADA
# =========================================================
st.subheader("📝 Dados do último pregão")

with st.form("form_previsao"):
    col1, col2, col3 = st.columns(3)

    with col1:
        data_nova = st.date_input(
            "Data",
            value=date(2025, 8, 15)
        )
        abertura = st.number_input(
            "Abertura",
            value=136356.00,
            step=1.0,
            format="%.2f"
        )

    with col2:
        ultimo = st.number_input(
            "Fechamento (Último)",
            min_value=0.0,
            step=1.0,
            format="%.2f"
        )
        maxima = st.number_input(
            "Máxima",
            min_value=0.0,
            step=1.0,
            format="%.2f"
        )

    with col3:
        minima = st.number_input(
            "Mínima",
            min_value=0.0,
            step=1.0,
            format="%.2f"
        )
        volume = st.text_input(
            "Volume (ex: 15.2M, 800K)",
            value="15.2M"
        )

    submitted = st.form_submit_button("🔮 Fazer previsão")

# =========================================================
# PREVISÃO
# =========================================================
if submitted:
    if not (minima <= ultimo <= maxima):
        st.error("⚠️ O fechamento deve estar entre a mínima e a máxima.")
    else:
        novo_registro = {
            "Data": pd.to_datetime(data_nova),
            "Último": ultimo,
            "Abertura": abertura,
            "Máxima": maxima,
            "Mínima": minima,
            "Vol.": volume
        }

        df_novo = pd.concat(
            [df, pd.DataFrame([novo_registro])],
            ignore_index=True
        )

        df_novo = preparar_dados(df_novo)
        df_feat = criar_features(df_novo)

        X_pred = (
            df_feat[features]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0)
            .iloc[[-1]]
        )

        proba = modelo.predict_proba(X_pred)[:, 1][0]
        classe = int(proba >= MELHOR_THR)

        # =================================================
        # RESULTADO
        # =================================================
        st.subheader("📊 Resultado da Previsão")

        if classe == 1:
            st.success(
                f"📈 **TENDÊNCIA DE ALTA**\n\n"
                f"Probabilidade estimada: **{proba:.2%}**"
            )
        else:
            st.error(
                f"📉 **TENDÊNCIA DE QUEDA**\n\n"
                f"Probabilidade estimada: **{proba:.2%}**"
            )

        # =================================================
        # GRÁFICO
        # =================================================
        fig = px.line(
            df_novo,
            x="Data",
            y="Último",
            title="IBOVESPA — Série histórica + novo dado"
        )

        fig.add_scatter(
            x=[df_novo["Data"].iloc[-1]],
            y=[df_novo["Último"].iloc[-1]],
            mode="markers",
            marker=dict(size=12, color="red"),
            name="Novo dado"
        )

        st.plotly_chart(fig, use_container_width=True)
