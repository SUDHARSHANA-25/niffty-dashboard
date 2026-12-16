import matplotlib.pyplot as plt
import pandas as pd

from data_loading import DEFAULT_CSV_PATH, load_csv
from preprocessing import preprocess_data


def add_analysis_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Add trailing moving averages and daily percentage returns."""
    required = {"Date", "Close"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Analysis requires these columns: {', '.join(sorted(missing))}")

    analyzed = data.sort_values("Date", kind="stable").copy()
    analyzed["MA_20"] = analyzed["Close"].rolling(window=20, min_periods=20).mean()
    analyzed["MA_50"] = analyzed["Close"].rolling(window=50, min_periods=50).mean()
    analyzed["Daily_Return_Pct"] = analyzed["Close"].pct_change() * 100
    return analyzed


def create_eda_figures(data: pd.DataFrame) -> dict[str, plt.Figure | None]:
    """Create price, returns, and optional volume figures for scripts or dashboards."""
    analyzed = add_analysis_columns(data)

    price_figure, price_axis = plt.subplots(figsize=(12, 5))
    price_axis.plot(analyzed["Date"], analyzed["Close"], label="Closing price", linewidth=1)
    price_axis.plot(analyzed["Date"], analyzed["MA_20"], label="20-day moving average")
    price_axis.plot(analyzed["Date"], analyzed["MA_50"], label="50-day moving average")
    price_axis.set(title="Closing Price and Moving Averages", xlabel="Date", ylabel="Price")
    price_axis.grid(True, alpha=0.25)
    price_axis.legend()
    price_figure.tight_layout()

    returns_figure, returns_axis = plt.subplots(figsize=(12, 4))
    returns_axis.plot(analyzed["Date"], analyzed["Daily_Return_Pct"], linewidth=0.8)
    returns_axis.axhline(0, color="black", linewidth=0.8)
    returns_axis.set(title="Daily Percentage Returns", xlabel="Date", ylabel="Return (%)")
    returns_axis.grid(True, alpha=0.25)
    returns_figure.tight_layout()

    volume_figure: plt.Figure | None = None
    if "Volume" in analyzed.columns and analyzed["Volume"].notna().any():
        volume_figure, volume_axis = plt.subplots(figsize=(12, 4))
        volume_axis.bar(analyzed["Date"], analyzed["Volume"], width=1.0)
        volume_axis.set(title="Trading Volume", xlabel="Date", ylabel="Volume")
        volume_axis.grid(True, axis="y", alpha=0.25)
        volume_figure.tight_layout()

    return {
        "price": price_figure,
        "returns": returns_figure,
        "volume": volume_figure,
    }


def run_exploratory_analysis(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, plt.Figure | None]]:
    """Print a small report and return analysis-ready data and chart figures."""
    analyzed = add_analysis_columns(data)
    print("First five rows:")
    print(analyzed.head().to_string(index=False))
    print(f"\nDataset shape: {analyzed.shape}")
    print("\nStatistical summary:")
    print(analyzed.describe().to_string())
    print("\nMost recent daily percentage returns:")
    print(analyzed[["Date", "Daily_Return_Pct"]].tail(10).to_string(index=False))

    if "Volume" not in analyzed.columns or analyzed["Volume"].isna().all():
        print("\nTrading volume chart skipped: this dataset has no usable Volume column.")

    return analyzed, create_eda_figures(analyzed)


if __name__ == "__main__":
    cleaned_data = preprocess_data(load_csv(DEFAULT_CSV_PATH))
    _, figures = run_exploratory_analysis(cleaned_data)
    plt.show()