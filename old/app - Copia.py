import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.express as px

# ======================================================
# CONFIGURAÇÕES
# ======================================================
st.set_page_config(
    page_title="IBOVESPA | Previsão Direcional",
    layout="wide"
)

st.title("📈 Previsão Direcional do IBOVESPA (XGBoost)")
st.caption("Tech Challenge – Fase 4 | Classificação de tendência")

LIMIAR_MOV = 0.006
MELHOR_THR = 0.50  # ajuste se quiser colocar o valor ótimo encontrado

BASE_DIR = Path(__file__).resolve().parent
MODELO_PATH = BASE_DIR / "modelo" / "modeloXGB_76_67.joblib"
DADOS_PATH = BASE_DIR / "dados" / "historico_ibov.csv"
LOG_PATH = BASE_DIR / "dados" / "log_uso.csv"

# ======================================================
# FUNÇÕES AUXILIARES (iguais ao treino)
# ======================================================
def to_float_pt(s):
    s = (s.astype(str)
           .str.replace("\u2212","-", regex=False)
           .str.replace(".","", regex=False)
           .str.replace(",","*", regex=False)
           .str.replace("*",".", regex=False))
    s = s.str.replace(r"[^0-9\.\-]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")

def parse_vol(v):
    v = str(v).strip().replace("\u2212","-")
    v = v.replace(".","").replace(",", ".")
    mult = 1.0
    if v.endswith(("K","k")): mult, v = 1_000, v[:-1]
    elif v.endswith(("M","m")): mult, v = 1_000_000, v[:-1]
    elif v.endswith(("B","b")): mult, v = 1_000_000_000, v[:-1]
    try:
        return float(v) * mult
    except:
        return np.nan

def preparar_dados(df):
    df.columns = ["Data","Último","Abertura","Máxima","Mínima","Vol.","Var%"]
    df["Data"] = pd.to_datetime(df["Data"], dayfirst=True, errors="coerce")

    for c in ["Último","Abertura","Máxima","Mínima"]:
        df[c] = to_float_pt(df[c])

    df["Vol."] = df["Vol."].apply(parse_vol)

    df["Var%"] = (df["Var%"].astype(str)
                    .str.replace("%","", regex=False)
                    .str.replace("\u2212","-", regex=False)
                    .str.replace(".","", regex=False)
                    .str.replace(",",".", regex=False))
    df["Var%"] = pd.to_numeric(df["Var%"], errors="coerce") / 100.0

    df = df.dropna().sort_values("Data").reset_index(drop=True)
    return df

def rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(span=period, adjust=False).mean()
    roll_down = down.ewm(span=period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    return 100 - (100/(1+rs))

def criar_features(df):
    df["ret_cc_1"] = df["Último"].pct_change(1)
    df["ret_cc_3"] = df["Último"].pct_change(3)
    df["ret_cc_5"] = df["Último"].pct_change(5)
    df["gap_overnight"] = (df["Abertura"] - df["Último"].shift(1)) / df["Último"].shift(1)
    df["ret_intraday"] = (df["Último"] - df["Abertura"]) / df["Abertura"]
    df["range_rel"] = (df["Máxima"] - df["Mínima"]) / df["Último"]

    for w in [3,5,7,10,14,20,30]:
        df[f"sma_{w}"] = df["Último"].rolling(w).mean()
        df[f"ema_{w}"] = df["Último"].ewm(span=w, adjust=False).mean()
        df[f"dist_sma_{w}"] = df["Último"]/df[f"sma_{w}"] - 1
        df[f"dist_ema_{w}"] = df["Último"]/df[f"ema_{w}"] - 1

    bb_w = 20
    bb_mid = df["Último"].rolling(bb_w).mean()
    bb_std = df["Último"].rolling(bb_w).std()
    df["bb_sup"] = bb_mid + 2*bb_std
    df["bb_inf"] = bb_mid - 2*bb_std
    df["dist_bb_sup"] = (df["bb_sup"] - df["Último"]) / df["Último"]
    df["dist_bb_inf"] = (df["Último"] - df["bb_inf"]) / df["Último"]

    ema12 = df["Último"].ewm(span=12, adjust=False).mean()
    ema26 = df["Último"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_sinal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_sinal"]

    df["rsi_7"] = rsi(df["Último"], 7)
    df["rsi_14"] = rsi(df["Último"], 14)
    df["rsi_diff"] = df["rsi_7"] - df["rsi_14"]

    df["vol_ma5"] = df["Vol."].rolling(5).mean()
    df["vol_ratio_5"] = df["Vol."] / df["vol_ma5"]
    df["vol_chg"] = df["Vol."].pct_change()

    for col in ["ret_cc_1","ret_intraday","range_rel","Var%","macd","rsi_14","vol_ratio_5"]:
        for L in [1,2,3,5]:
            df[f"{col}_lag{L}"] = df[col].shift(L)

    return df.dropna()

# ======================================================
# CARREGAMENTO
# ======================================================
@st.cache_resource
def carregar_modelo():
    return joblib.load(MODELO_PATH)

@st.cache_data
def carregar_dados():
    df = pd.read_csv(DADOS_PATH)
    df = preparar_dados(df)
    df_feat = criar_features(df)
    return df, df_feat

modelo = carregar_modelo()
df_raw, df_feat = carregar_dados()

# ======================================================
# VISUALIZAÇÃO
# ======================================================
st.subheader("📊 Histórico do IBOVESPA")

fig = px.line(
    df_raw,
    x="Data",
    y="Último",
    title="IBOVESPA – Preço de Fechamento"
)
st.plotly_chart(fig, use_container_width=True)

# ======================================================
# PREVISÃO
# ======================================================
st.subheader("🔮 Previsão Direcional – Próximo Pregão")

features = modelo.feature_names_in_
X_last = df_feat[features].fillna(0).iloc[[-1]]

proba = modelo.predict_proba(X_last)[:,1][0]
classe = int(proba >= MELHOR_THR)

if classe == 1:
    st.success(f"📈 **Alta esperada** (> +0,6%)\n\nProbabilidade: **{proba:.2%}**")
else:
    st.error(f"📉 **Queda esperada** (< −0,6%)\n\nProbabilidade: **{proba:.2%}**")

# ======================================================
# LOG DE USO
# ======================================================
log = pd.DataFrame([{
    "data_execucao": pd.Timestamp.now(),
    "prob_alta": proba,
    "classe_prevista": classe
}])

log.to_csv(LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False)

st.caption("📁 Previsão registrada no log de uso da aplicação.")
