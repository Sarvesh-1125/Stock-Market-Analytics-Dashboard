import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Stock Analytics",layout="wide")
st.title("📈 Stock Market Analytics & Trend Prediction")
st.caption("Educational dashboard using generated market-like data.")

rng=np.random.default_rng(7)
dates=pd.date_range(end=pd.Timestamp.today().normalize(),periods=365)
returns=rng.normal(0.0005,0.018,365)
close=100*np.cumprod(1+returns)
df=pd.DataFrame({"Date":dates,"Close":close})
df["Daily Return"]=df["Close"].pct_change()
df["MA20"]=df["Close"].rolling(20).mean()
df["MA50"]=df["Close"].rolling(50).mean()
df["Volatility20"]=df["Daily Return"].rolling(20).std()*np.sqrt(252)

c1,c2,c3,c4=st.columns(4)
c1.metric("Latest Price",f"₹{df.Close.iloc[-1]:.2f}")
c2.metric("1Y Return",f"{(df.Close.iloc[-1]/df.Close.iloc[0]-1)*100:.2f}%")
c3.metric("Annualized Volatility",f"{df.Volatility20.iloc[-1]*100:.2f}%")
c4.metric("Best Day",f"{df['Daily Return'].max()*100:.2f}%")

st.subheader("Price & Moving Averages")
chart=df.melt(id_vars="Date",value_vars=["Close","MA20","MA50"],var_name="Series",value_name="Value")
st.plotly_chart(px.line(chart,x="Date",y="Value",color="Series"),use_container_width=True)

a,b=st.columns(2)
with a:
    st.subheader("Return Distribution")
    st.plotly_chart(px.histogram(df,x="Daily Return",nbins=40),use_container_width=True)
with b:
    st.subheader("Rolling Volatility")
    st.plotly_chart(px.line(df,x="Date",y="Volatility20"),use_container_width=True)

st.subheader("30-Day Trend Demonstration")
data=df.dropna()
X=np.arange(len(data)).reshape(-1,1)
model=LinearRegression().fit(X,data["Close"])
future=np.arange(len(data),len(data)+30).reshape(-1,1)
forecast=pd.DataFrame({"Date":pd.date_range(data.Date.iloc[-1]+pd.Timedelta(days=1),periods=30),
                       "Predicted Close":model.predict(future)})
st.plotly_chart(px.line(forecast,x="Date",y="Predicted Close"),use_container_width=True)
st.warning("Educational demonstration only; the forecast is not financial advice.")
