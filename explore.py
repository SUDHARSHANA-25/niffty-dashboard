import pandas as pd
import streamlit as st

st.set_page_config(page_title="Nifty Dashboard", layout="wide")
st.title("Nifty Stock Dashboard")

# 1. Load and clean
@st.cache_data
def load_data():
    df = pd.read_csv("archive/data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates().sort_values("Date")
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Daily Return %"] = df["Close"].pct_change() * 100
    df["20 Day Average"] = df["Close"].rolling(50).mean()
    df["200 Day Average"] = df["Close"].rolling(200).mean()
    return df

df = load_data()

# 2. Sidebar filter
st.sidebar.header("Filters")
min_year = int(df["Year"].min())
max_year = int(df["Year"].max())
years = st.sidebar.slider("Year range", min_year, max_year, (min_year, max_year))
filtered = df[(df["Year"] >= years[0]) & (df["Year"] <= years[1])]

# 3. Key numbers
col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest close", f"{filtered['Close'].iloc[-1]:,.2f}")
col2.metric("Highest close", f"{filtered['Close'].max():,.2f}")
col3.metric("Lowest close", f"{filtered['Close'].min():,.2f}")
col4.metric("Average daily return", f"{filtered['Daily Return %'].mean():.3f}%")

# 4. Charts
st.subheader("Closing price with moving averages")
st.line_chart(filtered.set_index("Date")[["Close", "50 Day Average", "200 Day Average"]])

st.subheader("Average closing price by year")
st.bar_chart(filtered.groupby("Year")["Close"].mean())

st.subheader("Average daily return by month")
st.bar_chart(filtered.groupby("Month")["Daily Return %"].mean())

st.subheader("Biggest one day moves")
st.dataframe(
    filtered.reindex(filtered["Daily Return %"].abs().sort_values(ascending=False).index)
    [["Date", "Close", "Daily Return %"]].head(10)
)

st.subheader("Raw data")
st.dataframe(filtered.tail(100))



