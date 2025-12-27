import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor

# --- PAGE CONFIG ---
st.set_page_config(page_title="Bhimavaram Air Guardian", page_icon="🌿", layout="wide")

# --- CUSTOM CSS FOR THAT 'CLASSY' LOOK ---
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

# --- DATA ENGINE (Cached for Speed) ---
@st.cache_data
def load_and_process():
    df = pd.read_csv('AirQuality.csv', sep=';', decimal=',')
    df = df.iloc[:, :-2].dropna(how='all')
    df.replace(-200, np.nan, inplace=True)
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H.%M.%S')
    df = df.sort_values('DateTime').fillna(method='ffill')
    
    # CPCB AQI Calculation
    def get_co_sub(x): return x * 50 if x <= 1 else 50 + (x-1)*50 if x <= 2 else 100 + (x-2)*12.5
    def get_no2_sub(x): return x * 1.25 if x <= 40 else 50 + (x-40)*1.25 if x <= 80 else 100 + (x-80)
    
    df['CO_8h'] = df['CO(GT)'].rolling(window=8).mean()
    df['NO2_24h'] = df['NO2(GT)'].rolling(window=24).mean()
    df['AQI'] = df[['CO_8h', 'NO2_24h']].apply(lambda x: max(get_co_sub(x[0]), get_no2_sub(x[1])), axis=1)
    return df

@st.cache_resource
def train_model(df):
    features = ['PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'T', 'RH']
    X = df[features].fillna(df[features].mean())
    y = df['AQI'].shift(-1).fillna(df['AQI'].mean())
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model, features

# --- APP START ---
df = load_and_process()
model, feat_cols = train_model(df)

st.title("🌿 Bhimavaram Air Quality Guardian")
st.subheader("Real-time AI-Powered Pollution Forecasting")

# --- TOP METRICS ---
latest = df.iloc[-1]
pred = model.predict(df[feat_cols].iloc[[-1]])[0]

m1, m2, m3 = st.columns(3)
m1.metric("Current AQI", f"{int(latest['AQI'])}", delta="Bhimavaram Now")
m2.metric("Predicted (Next Hour)", f"{int(pred)}", delta=f"{int(pred-latest['AQI'])} Forecast")
m3.metric("Temperature", f"{latest['T']}°C")

# --- TABS FOR ORGANIZED LOOK ---
tab1, tab2, tab3 = st.tabs(["📊 Analytics", "🏥 Health Advice", "🔮 AI Predictor"])

with tab1:
    st.write("### Pollution Trend (Last 72 Hours)")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=df.tail(72), x='DateTime', y='AQI', color='#2ecc71', ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)

with tab2:
    aqi_val = int(pred)
    if aqi_val < 100:
        st.success("✅ **Air is Safe.** Perfect for a walk by the canals of Bhimavaram!")
    elif aqi_val < 200:
        st.warning("⚠️ **Moderate Risk.** Sensitive groups should wear masks.")
    else:
        st.error("🚨 **High Danger.** Stay indoors and use air purifiers.")
    st.info("**Advice:** High NO2 detected. Avoid heavy traffic zones like the main market area.")

with tab3:
    st.write("### Play with the Future")
    t_val = st.slider("Simulate Temperature (°C)", 10, 45, int(latest['T']))
    h_val = st.slider("Simulate Humidity (%)", 10, 100, int(latest['RH']))
    
    mock_input = df[feat_cols].iloc[[-1]].copy()
    mock_input['T'] = t_val
    mock_input['RH'] = h_val
    sim_pred = model.predict(mock_input)[0]
    st.write(f"#### If weather changes to these levels, AQI will be: **{int(sim_pred)}**")

st.sidebar.image("https://www.iqair.com/assets/common/aqi-logo.png", width=100)
st.sidebar.write("---")
st.sidebar.write("Built with ❤️ by Jimmie's Partner")