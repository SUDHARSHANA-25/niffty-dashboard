from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loading import DEFAULT_CSV_PATH, DEFAULT_ZIP_PATH, extract_zip, find_csv_files
from exploratory_analysis import add_analysis_columns
from model_training import train_and_evaluate
from prediction import predict_next_close
from preprocessing import build_quality_report, preprocess_data


st.set_page_config(page_title="Stock Market Analytics", page_icon="◈", layout="wide")
THEMES = {
    "Dark": {
        "bg": "#050505", "panel": "#121212", "raised": "#17191a", "line": "#292d2f",
        "white": "#f4f7f6", "muted": "#a0aaa8", "green": "#00ff85",
        "red": "#ff3b3b", "cyan": "#38cfff", "gold": "#f4b942",
        "sidebar": "#0c0d0e", "grid": "#25292b", "axis": "#33383a",
    },
    "Light": {
        "bg": "#f2f5f7", "panel": "#ffffff", "raised": "#e9eef1", "line": "#cbd5da",
        "white": "#17232a", "muted": "#52636b", "green": "#007a48",
        "red": "#c52d39", "cyan": "#007da3", "gold": "#986300",
        "sidebar": "#e8edf0", "grid": "#dce3e6", "axis": "#aab7bd",
    },
}
with st.sidebar:
    theme_mode = st.radio("Appearance", ["System", "Dark", "Light"], horizontal=True, key="appearance")
ACTIVE_COLORS = THEMES["Light" if theme_mode == "Light" else "Dark"]
THEME_VARIABLES = "; ".join(
    f"--{name}: {color}" for name, color in {
        "bg": ACTIVE_COLORS["bg"], "panel": ACTIVE_COLORS["panel"],
        "panel-raised": ACTIVE_COLORS["raised"], "line": ACTIVE_COLORS["line"],
        "white": ACTIVE_COLORS["white"], "muted": ACTIVE_COLORS["muted"],
        "green": ACTIVE_COLORS["green"], "red": ACTIVE_COLORS["red"],
        "cyan": ACTIVE_COLORS["cyan"], "gold": ACTIVE_COLORS["gold"],
        "sidebar": ACTIVE_COLORS["sidebar"], "grid": ACTIVE_COLORS["grid"],
        "axis": ACTIVE_COLORS["axis"],
    }.items()
)
SYSTEM_THEME_CSS = """
@media (prefers-color-scheme: light) {
  :root {
    color-scheme: light;
    --bg: #f2f5f7; --panel: #ffffff; --panel-raised: #e9eef1; --line: #cbd5da;
    --white: #17232a; --muted: #52636b; --green: #007a48; --red: #c52d39;
    --cyan: #007da3; --sidebar: #e8edf0; --grid: #dce3e6;
  }
  .js-plotly-plot .bg { fill: var(--panel) !important; }
    .js-plotly-plot rect.bg { fill: var(--panel) !important; }
  .js-plotly-plot .gridlayer path { stroke: var(--grid) !important; }
  .js-plotly-plot text { fill: var(--muted) !important; }
}
""" if theme_mode == "System" else ""
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root { color-scheme: /*COLOR_SCHEME*/; /*THEME_VARIABLES*/ }
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: var(--bg) !important;
        color: var(--white) !important;
        font-family: 'Manrope', sans-serif;
    }
    [data-testid="stHeader"] { background: var(--bg) !important; }
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: var(--white); }
    .block-container { max-width: 100%; padding: 3.6rem 2rem 2rem; }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
    h1, h2, h3 { color: var(--white) !important; letter-spacing: 0 !important; }
    h1 { font-size: 1.55rem !important; font-weight: 800 !important; }
    h2 { font-size: 1.05rem !important; font-weight: 700 !important; }
    h3 { font-size: .95rem !important; font-weight: 700 !important; }
    [data-testid="stMarkdownContainer"] code { color: var(--cyan); }
    [data-testid="stSelectbox"] > label, [data-testid="stDateInput"] > label,
    [data-testid="stTextInput"] > label, [data-testid="stToggle"] label {
        color: var(--muted) !important;
        font-size: .78rem;
    }
    [data-testid="stSelectbox"] [role="group"] {
        background: var(--panel-raised) !important;
        border: 1px solid var(--line) !important;
        border-radius: 6px;
    }
    [data-testid="stSelectbox"] [role="combobox"] {
        background: transparent !important;
        color: var(--white) !important;
    }
    [data-testid="stSelectbox"] button {
        background: transparent !important;
        color: var(--muted) !important;
        border: 0 !important;
    }
    [data-testid="stDateInput"] input, [data-testid="stTextInput"] input {
        background: var(--panel-raised) !important;
        color: var(--white) !important;
        border-color: var(--line) !important;
    }
    [data-testid="stDateInputField"] {
        background: var(--panel-raised) !important;
        color: var(--white) !important;
        border-color: var(--line) !important;
        border-radius: 6px;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
        background: var(--panel-raised) !important;
        border-color: var(--line) !important;
    }
    [data-testid="stFileUploader"] button {
        color: var(--white) !important;
        background: var(--panel) !important;
        border-color: var(--line) !important;
    }
    [data-testid="stFileUploader"] small { color: var(--muted) !important; }
    [role="listbox"], [role="option"] {
        background: var(--panel) !important;
        color: var(--white) !important;
    }
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 9px;
        padding: .7rem .85rem;
        min-height: 92px;
        box-shadow: 0 8px 26px rgba(0, 0, 0, .24);
        transition: border-color .18s ease, transform .18s ease;
    }
    [data-testid="stMetric"]:hover { border-color: var(--cyan); transform: translateY(-1px); }
    [data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .74rem; }
    [data-testid="stMetricValue"] {
        color: var(--white) !important;
        font-family: 'DM Mono', monospace;
        font-size: 1.08rem;
    }
    [data-testid="stDataFrame"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 9px;
        overflow: hidden;
    }
    [data-testid="stDownloadButton"] button, [data-testid="stButton"] button {
        color: var(--bg);
        background: var(--green);
        border: 0;
        border-radius: 6px;
        font-weight: 800;
    }
    [data-testid="stDownloadButton"] button:hover, [data-testid="stButton"] button:hover {
        filter: brightness(1.12);
    }
    hr { border-color: var(--line); }
    .terminal-header {
        display: flex; align-items: center; justify-content: space-between;
        gap: 1rem; border-bottom: 1px solid var(--line); padding: .1rem 0 .85rem;
        margin-bottom: .85rem;
    }
    .brand { display: flex; align-items: center; gap: .7rem; min-width: 0; }
    .brand-mark {
        display: grid; place-items: center; width: 34px; height: 34px;
        color: var(--green); border: 1px solid var(--line); border-radius: 8px;
        font-size: 1.1rem; flex: 0 0 auto;
    }
    .brand-name { color: var(--white); font-size: .88rem; font-weight: 800; }
    .brand-sub { color: var(--muted); font: .67rem 'DM Mono', monospace; margin-top: 2px; }
    .header-meta { display: flex; align-items: center; justify-content: flex-end; gap: .6rem; flex-wrap: wrap; }
    .status-pill, .meta-pill {
        border: 1px solid var(--line); border-radius: 999px; padding: .32rem .62rem;
        color: var(--muted); font: .68rem 'DM Mono', monospace; white-space: nowrap;
    }
    .status-pill { color: var(--cyan); border-color: var(--cyan); }
    .section-label { color: var(--muted); font: .67rem 'DM Mono', monospace; text-transform: uppercase; }
    .asset-title { color: var(--white); font-size: 1.15rem; font-weight: 800; }
    .asset-detail { color: var(--muted); font: .7rem 'DM Mono', monospace; margin-top: .15rem; }
    .panel-heading { display: flex; align-items: center; justify-content: space-between; gap: .8rem; margin-bottom: .25rem; }
    .panel-tag { color: var(--cyan); font: .65rem 'DM Mono', monospace; }
    .sidebar-note { color: var(--muted); font-size: .72rem; line-height: 1.5; }
    .kpi-card { --accent: var(--cyan); background: var(--panel); border: 1px solid var(--line); border-top: 2px solid var(--accent); border-radius: 9px; padding: .62rem .78rem; min-height: 77px; box-shadow: 0 6px 20px #0005; }
    .kpi-card[data-tone="green"] { --accent: var(--green); }
    .kpi-card[data-tone="red"] { --accent: var(--red); }
    .kpi-card[data-tone="muted"] { --accent: var(--muted); }
    .kpi-label { font: 600 .65rem 'DM Mono', monospace; color: var(--muted); }
    .kpi-value { font: 500 1.12rem 'DM Mono', monospace; color: var(--accent); padding-top: .28rem; }
    .volume-missing { background: var(--panel); border: 1px solid var(--line); border-radius: 9px; padding: 1rem; height: 190px; color: var(--muted); }
    .volume-missing strong { color: var(--white); }
    /*SYSTEM_THEME_CSS*/
    @media (max-width: 900px) {
        .block-container { padding: 3.6rem 1rem 1.5rem; }
        .terminal-header { align-items: flex-start; }
        .header-meta { max-width: 55%; }
        .meta-pill { white-space: normal; }
    }
    @media (max-width: 560px) {
        .terminal-header { flex-direction: column; }
        .header-meta { justify-content: flex-start; max-width: none; }
    }
    </style>
    """.replace("/*COLOR_SCHEME*/", "light" if theme_mode == "Light" else "dark")
    .replace("/*THEME_VARIABLES*/", THEME_VARIABLES)
    .replace("/*SYSTEM_THEME_CSS*/", SYSTEM_THEME_CSS),
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_clean_data(file_content: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_data = pd.read_csv(BytesIO(file_content))
    return raw_data, preprocess_data(raw_data)


@st.cache_resource(show_spinner="Training chronological model...")
def cached_training(content_hash: str, file_content: bytes):
    _, cleaned = load_clean_data(file_content)
    return train_and_evaluate(cleaned)


def available_csv_files() -> list[Path]:
    DEFAULT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    csv_files = find_csv_files(DEFAULT_CSV_PATH.parent)
    if not csv_files and DEFAULT_ZIP_PATH.is_file():
        csv_files = extract_zip(DEFAULT_ZIP_PATH, DEFAULT_CSV_PATH.parent)
    return csv_files


def format_price(value: object) -> str:
    return f"{float(value):,.2f}" if pd.notna(value) else "N/A"


def chart_layout(title: str, height: int = 310) -> dict[str, object]:
    return {
        "title": {"text": title, "font": {"size": 13, "color": ACTIVE_COLORS["white"]}},
        "height": height,
        "paper_bgcolor": ACTIVE_COLORS["panel"],
        "plot_bgcolor": ACTIVE_COLORS["panel"],
        "font": {"family": "Manrope, sans-serif", "color": ACTIVE_COLORS["muted"], "size": 10},
        "margin": {"l": 48, "r": 20, "t": 38, "b": 34},
        "hovermode": "x unified",
        "legend": {"orientation": "h", "y": 1.12, "x": 0, "font": {"size": 10}},
        "xaxis": {
            "gridcolor": ACTIVE_COLORS["grid"],
            "linecolor": ACTIVE_COLORS["axis"],
            "rangeslider": {"visible": False},
            "rangeselector": {
                "buttons": [
                    {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
                    {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                    {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                    {"step": "all", "label": "ALL"},
                ],
                "bgcolor": ACTIVE_COLORS["raised"],
                "activecolor": ACTIVE_COLORS["green"],
                "font": {"color": ACTIVE_COLORS["white"], "size": 9},
                "x": 1,
                "xanchor": "right",
                "y": 1.18,
                "yanchor": "top",
            },
        },
        "yaxis": {"gridcolor": ACTIVE_COLORS["grid"], "linecolor": ACTIVE_COLORS["axis"], "side": "right"},
        "hoverlabel": {"bgcolor": ACTIVE_COLORS["raised"], "bordercolor": ACTIVE_COLORS["line"], "font": {"color": ACTIVE_COLORS["white"]}},
        "uirevision": title,
    }


def make_price_figure(
    data: pd.DataFrame, chart_type: str, show_ma20: bool, show_ma50: bool
) -> go.Figure:
    figure = go.Figure()
    if chart_type == "Candlestick" and all(
        column in data.columns for column in ("Open", "High", "Low", "Close")
    ):
        figure.add_trace(
            go.Candlestick(
                x=data["Date"],
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                name="OHLC",
                increasing_line_color=ACTIVE_COLORS["green"],
                decreasing_line_color=ACTIVE_COLORS["red"],
                increasing_fillcolor=ACTIVE_COLORS["green"],
                decreasing_fillcolor=ACTIVE_COLORS["red"],
            )
        )
    elif chart_type == "Area":
        figure.add_trace(
            go.Scatter(
                x=data["Date"], y=data["Close"], name="Close", mode="lines",
                line={"color": ACTIVE_COLORS["cyan"], "width": 1.5}, fill="tozeroy",
                fillcolor="rgba(56, 207, 255, .09)" if theme_mode != "Light" else "rgba(0, 125, 163, .10)",
            )
        )
    else:
        figure.add_trace(
            go.Scatter(
                x=data["Date"], y=data["Close"], name="Close", mode="lines",
                line={"color": ACTIVE_COLORS["cyan"], "width": 1.6},
            )
        )

    for visible, column, label, color in (
        (show_ma20, "MA_20", "20-day MA", ACTIVE_COLORS["green"]),
        (show_ma50, "MA_50", "50-day MA", ACTIVE_COLORS["gold"]),
    ):
        if visible:
            figure.add_trace(
                go.Scatter(
                    x=data["Date"], y=data[column], name=label, mode="lines",
                    line={"color": color, "width": 1.15},
                )
            )

    figure.update_layout(**chart_layout("Price history · OHLC and moving averages", 350))
    figure.update_layout(xaxis_rangeslider_visible=False, dragmode="zoom")
    figure.update_yaxes(title_text="Price")
    return figure


def make_volume_figure(data: pd.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=data["Date"], y=data["Volume"], name="Volume",
            marker_color=ACTIVE_COLORS["cyan"], opacity=.76,
            hovertemplate="%{x|%Y-%m-%d}<br>Volume: %{y:,.0f}<extra></extra>",
        )
    )
    figure.update_layout(**chart_layout("Trading volume", 250), showlegend=False)
    figure.update_yaxes(title_text="Volume")
    return figure


def make_returns_figure(data: pd.DataFrame) -> go.Figure:
    colors = [ACTIVE_COLORS["green"] if value >= 0 else ACTIVE_COLORS["red"] for value in data["Daily_Return_Pct"].fillna(0)]
    figure = go.Figure(
        go.Bar(
            x=data["Date"], y=data["Daily_Return_Pct"], name="Daily return",
            marker_color=colors, opacity=.82,
            hovertemplate="%{x|%Y-%m-%d}<br>Return: %{y:.2f}%<extra></extra>",
        )
    )
    figure.add_hline(y=0, line_color=ACTIVE_COLORS["axis"], line_width=1)
    figure.update_layout(**chart_layout("Daily returns", 250), showlegend=False)
    figure.update_yaxes(title_text="Return (%)")
    return figure


def make_prediction_figure(comparison: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=comparison["Prediction_Date"], y=comparison["Actual_Close"],
            name="Actual close", mode="lines", line={"color": ACTIVE_COLORS["cyan"], "width": 1.5},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=comparison["Prediction_Date"], y=comparison["Predicted_Close"],
            name="Predicted close", mode="lines", line={"color": ACTIVE_COLORS["gold"], "width": 1.4},
        )
    )
    figure.update_layout(**chart_layout("Out-of-sample · actual vs predicted", 290), dragmode="zoom")
    figure.update_yaxes(title_text="Price")
    return figure


try:
    csv_files = available_csv_files()
except (OSError, ValueError) as error:
    st.error(f"Could not inspect the dataset folder: {error}")
    st.stop()

if not csv_files:
    st.error("No CSV found. Put the Kaggle CSV in `archive/` or its ZIP at the project root.")
    st.stop()

with st.sidebar:
    st.markdown("### TERMINAL CONTROLS")
    selected_csv = st.selectbox(
        "Dataset / stock",
        options=csv_files,
        format_func=lambda path: path.stem.replace("_", " ").title(),
    )
    uploaded_csv = st.file_uploader(
        "Upload a CSV with Volume",
        type=["csv"],
        help="Upload your real OHLCV data. Volume charts appear only if the file contains a volume column.",
    )
    st.caption("Ticker metadata is not included in this CSV.")

if uploaded_csv is not None:
    file_content = uploaded_csv.getvalue()
    dataset_name = Path(uploaded_csv.name).name
else:
    file_content = selected_csv.read_bytes()
    dataset_name = selected_csv.name
dataset_stem = Path(dataset_name).stem

try:
    raw_data, cleaned_data = load_clean_data(file_content)
    analyzed_data = add_analysis_columns(cleaned_data)
    training_result = cached_training(sha256(file_content).hexdigest(), file_content)
    next_prediction = predict_next_close(cleaned_data, training_result)
    quality_report = build_quality_report(raw_data, cleaned_data)
except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
    st.error(f"The selected CSV could not be prepared: {error}")
    st.stop()

minimum_date = analyzed_data["Date"].min().date()
maximum_date = analyzed_data["Date"].max().date()
with st.sidebar:
    selected_range = st.date_input(
        "Historical date range",
        value=(minimum_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )
    chart_type = st.selectbox("Price chart", ["Candlestick", "Line", "Area"])
    show_ma20 = st.toggle("20-day moving average", value=True)
    show_ma50 = st.toggle("50-day moving average", value=True)
    st.markdown(
        '<div class="sidebar-note">Charts and table follow this date range. '
        'Model evaluation always uses the full cleaned history.</div>',
        unsafe_allow_html=True,
    )

if isinstance(selected_range, tuple) and len(selected_range) == 2:
    start_date, end_date = selected_range
else:
    start_date = end_date = selected_range

filtered_data = analyzed_data.loc[
    analyzed_data["Date"].dt.date.between(start_date, end_date)
].copy()
latest_row = analyzed_data.iloc[-1]
previous_close = analyzed_data["Close"].iloc[-2] if len(analyzed_data) > 1 else float("nan")
daily_change = (
    (float(latest_row["Close"]) / float(previous_close) - 1) * 100
    if pd.notna(previous_close) and previous_close != 0
    else float("nan")
)
change_tone = "green" if pd.notna(daily_change) and daily_change >= 0 else "red"

st.markdown(
    f"""
    <div class="terminal-header">
      <div class="brand">
        <div class="brand-mark">◈</div>
        <div>
          <div class="brand-name">STOCK MARKET ANALYTICS</div>
          <div class="brand-sub">HISTORICAL MARKET TERMINAL</div>
        </div>
      </div>
      <div class="header-meta">
        <span class="status-pill">● HISTORICAL DATA</span>
        <span class="meta-pill">{dataset_stem.replace('_', ' ').upper()} · TICKER N/A</span>
        <span class="meta-pill">LAST DATE {maximum_date:%Y-%m-%d}</span>
      </div>
    </div>
    <div class="panel-heading">
      <div>
        <div class="asset-title">{dataset_stem.replace('_', ' ').title()}</div>
        <div class="asset-detail">{dataset_name} · {len(cleaned_data):,} CLEANED SESSIONS · TICKER NOT IN SOURCE</div>
      </div>
      <span class="panel-tag">LINEAR REGRESSION / NEXT OBSERVED SESSION</span>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi_columns = st.columns(3, gap="small")
kpis = [
    ("LATEST CLOSING PRICE", format_price(latest_row["Close"]), "cyan"),
    ("OPENING PRICE", format_price(latest_row.get("Open", float("nan"))), "muted"),
    ("DAY HIGH", format_price(latest_row.get("High", float("nan"))), "green"),
    ("DAY LOW", format_price(latest_row.get("Low", float("nan"))), "red"),
    ("DAILY CHANGE", f"{daily_change:+.2f}%" if pd.notna(daily_change) else "N/A", change_tone),
    ("TRADING VOLUME", f"{float(latest_row['Volume']):,.0f}" if "Volume" in latest_row and pd.notna(latest_row["Volume"]) else "N/A", "cyan"),
]
for index, (label, value, accent) in enumerate(kpis):
    with kpi_columns[index % 3]:
        st.markdown(
                        f"""<div class="kpi-card" data-tone="{accent}">
                            <div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>
                        </div>""",
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:.7rem'></div>", unsafe_allow_html=True)
if filtered_data.empty:
    st.warning("No observations fall within the selected date range.")
else:
    st.plotly_chart(
        make_price_figure(filtered_data, chart_type, show_ma20, show_ma50),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )

volume_column, returns_column = st.columns([1, 1], gap="small")
with volume_column:
    if "Volume" in filtered_data.columns and filtered_data["Volume"].notna().any():
        st.plotly_chart(
            make_volume_figure(filtered_data),
            width="stretch",
            config={"displaylogo": False, "scrollZoom": True},
        )
    else:
        st.markdown(
            "<div class='volume-missing'><strong>Trading volume</strong>"
            "<div style='font-size:.82rem;margin-top:1rem'>Volume is not included in this dataset.</div></div>",
            unsafe_allow_html=True,
        )
with returns_column:
    st.plotly_chart(
        make_returns_figure(filtered_data),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True},
    )

st.markdown("### MODEL PERFORMANCE")
st.caption(
    f"Chronological holdout · {training_result.training_rows:,} training rows · "
    f"{training_result.testing_rows:,} test rows · test starts {training_result.test_start_feature_date:%Y-%m-%d}"
)
metric_columns = st.columns(4, gap="small")
for column, (label, value, help_text) in zip(
    metric_columns,
    [
        ("MAE", f"{training_result.metrics['MAE']:,.2f}", "Average absolute error in price units; lower is better."),
        ("MSE", f"{training_result.metrics['MSE']:,.2f}", "Squared error; larger misses count more."),
        ("RMSE", f"{training_result.metrics['RMSE']:,.2f}", "Typical error in price units; lower is better."),
        ("R²", f"{training_result.metrics['R2']:.4f}", "1 is perfect; 0 matches a mean baseline."),
    ],
):
    column.metric(label, value, help=help_text)

prediction_left, prediction_right = st.columns([1, 2.2], gap="small")
with prediction_left:
    st.markdown("### NEXT-SESSION ESTIMATE")
    st.metric("Estimated next close", format_price(next_prediction["predicted_next_close"]))
    st.caption(f"Based on observations through {next_prediction['based_on_date']:%Y-%m-%d}. Historical estimate only; not financial advice.")
with prediction_right:
    st.plotly_chart(
        make_prediction_figure(training_result.comparison),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True},
    )

st.markdown("### HISTORICAL DATA")
search_text = st.text_input("Search visible rows", placeholder="Search date or any displayed value", label_visibility="collapsed")
display_columns = [
    column for column in ("Date", "Open", "High", "Low", "Close", "Volume", "MA_20", "MA_50", "Daily_Return_Pct")
    if column in filtered_data.columns
]
history = filtered_data[display_columns].sort_values("Date", ascending=False)
if search_text.strip():
    query = search_text.casefold().strip()
    matches = history.astype(str).apply(lambda column: column.str.casefold().str.contains(query, regex=False)).any(axis=1)
    history = history.loc[matches]
st.download_button(
    "Download filtered CSV",
    data=history.to_csv(index=False).encode("utf-8"),
    file_name=f"{dataset_stem}_filtered.csv",
    mime="text/csv",
)
st.dataframe(history.head(500), hide_index=True, width="stretch")
st.caption(f"{len(history):,} matching rows · table displays up to 500 rows.")

with st.expander("Data quality report"):
    st.json(quality_report)