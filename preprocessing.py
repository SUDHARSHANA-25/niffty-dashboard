import re

import pandas as pd

from data_loading import DEFAULT_CSV_PATH, load_csv


COLUMN_ALIASES = {
    "Date": {"date", "datetime", "timestamp", "tradingdate"},
    "Open": {"open", "openprice"},
    "High": {"high", "highprice"},
    "Low": {"low", "lowprice"},
    "Close": {"close", "closeprice", "closingprice"},
    "Volume": {"volume", "tradingvolume"},
}
REQUIRED_COLUMNS = {"Date", "Close"}
PRICE_COLUMNS = ("Open", "High", "Low", "Close")


def _normalized_name(column: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(column).casefold())


def standardize_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Standardize common date/OHLCV labels while preserving extra columns."""
    rename_map: dict[object, str] = {}
    found: dict[str, object] = {}
    aliases = {
        canonical: {_normalized_name(alias) for alias in names}
        for canonical, names in COLUMN_ALIASES.items()
    }

    for column in data.columns:
        normalized = _normalized_name(column)
        matches = [name for name, known_names in aliases.items() if normalized in known_names]
        if not matches:
            continue
        canonical = matches[0]
        if canonical in found:
            raise ValueError(
                f"More than one column represents {canonical}: "
                f"{found[canonical]!r} and {column!r}. Keep only one."
            )
        found[canonical] = column
        rename_map[column] = canonical

    standardized = data.rename(columns=rename_map).copy()
    missing_required = REQUIRED_COLUMNS - set(standardized.columns)
    if missing_required:
        available = ", ".join(map(str, data.columns)) or "(none)"
        missing = ", ".join(sorted(missing_required))
        raise ValueError(
            f"Required column(s) not found: {missing}. "
            f"Available columns: {available}. The model needs a date and closing price."
        )
    return standardized


def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean rows needed for time-series analysis without inventing values."""
    cleaned = standardize_columns(data)
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")

    numeric_columns = [
        column for column in (*PRICE_COLUMNS, "Volume") if column in cleaned.columns
    ]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["Date", "Close"])
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.sort_values("Date", kind="stable").reset_index(drop=True)
    return cleaned


def build_quality_report(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict[str, object]:
    """Summarize removed and suspicious records for a beginner-friendly check."""
    standardized = standardize_columns(raw)
    parsed_dates = pd.to_datetime(standardized["Date"], errors="coerce")
    parsed_close = pd.to_numeric(standardized["Close"], errors="coerce")

    invalid_price_rows = 0
    if all(column in cleaned.columns for column in PRICE_COLUMNS):
        prices = cleaned[list(PRICE_COLUMNS)]
        invalid_price_rows = int(
            (
                (prices["Open"] <= 0)
                | (prices["High"] <= 0)
                | (prices["Low"] <= 0)
                | (prices["Close"] <= 0)
                | (prices["High"] < prices[["Open", "Close", "Low"]].max(axis=1))
                | (prices["Low"] > prices[["Open", "Close", "High"]].min(axis=1))
            ).fillna(False).sum()
        )

    return {
        "columns": list(cleaned.columns),
        "rows_before": len(raw),
        "rows_after": len(cleaned),
        "rows_removed": len(raw) - len(cleaned),
        "invalid_dates": int(parsed_dates.isna().sum()),
        "missing_or_invalid_close": int(parsed_close.isna().sum()),
        "duplicate_rows": int(standardized.duplicated().sum()),
        "missing_values_after_cleaning": {
            str(column): int(count)
            for column, count in cleaned.isna().sum().items()
            if count
        },
        "invalid_price_rows_kept_for_review": invalid_price_rows,
        "volume_available": "Volume" in cleaned.columns,
    }


if __name__ == "__main__":
    raw_data = load_csv(DEFAULT_CSV_PATH)
    cleaned_data = preprocess_data(raw_data)
    report = build_quality_report(raw_data, cleaned_data)

    print("Data quality report:")
    for label, value in report.items():
        print(f"- {label}: {value}")
    print("\nCleaned data preview:")
    print(cleaned_data.head())