from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from exploratory_analysis import add_analysis_columns


CANDIDATE_FEATURES = (
    "Open",
    "High",
    "Low",
    "Close",
    "MA_20",
    "MA_50",
    "Daily_Return_Pct",
)


@dataclass
class TrainingResult:
    model: LinearRegression
    feature_columns: tuple[str, ...]
    metrics: dict[str, float]
    comparison: pd.DataFrame
    training_rows: int
    testing_rows: int
    train_end_target_date: pd.Timestamp
    test_start_feature_date: pd.Timestamp


def build_supervised_data(data: pd.DataFrame) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Pair each day's available features with the next observed day's close."""
    analyzed = add_analysis_columns(data)
    feature_columns = tuple(
        column for column in CANDIDATE_FEATURES if column in analyzed.columns
    )

    supervised = analyzed[["Date", *feature_columns]].copy()
    supervised["Target_Date"] = analyzed["Date"].shift(-1)
    supervised["Target_Close"] = analyzed["Close"].shift(-1)
    supervised = supervised.dropna(
        subset=[*feature_columns, "Target_Date", "Target_Close"]
    ).reset_index(drop=True)
    return supervised, feature_columns


def train_and_evaluate(data: pd.DataFrame, test_size: float = 0.2) -> TrainingResult:
    """Train on earlier dates and evaluate on a later, untouched time period."""
    if not 0 < test_size < 0.5:
        raise ValueError("test_size must be greater than 0 and less than 0.5.")

    supervised, feature_columns = build_supervised_data(data)
    split_index = int(len(supervised) * (1 - test_size))

    # Purge the boundary row so its target cannot overlap the first test feature date.
    training = supervised.iloc[: split_index - 1]
    testing = supervised.iloc[split_index:]
    if len(training) < max(2, len(feature_columns)) or len(testing) < 2:
        raise ValueError(
            "There is not enough clean history for this split. "
            "Provide more rows so the 50-day averages and test metrics can be calculated."
        )

    model = LinearRegression()
    model.fit(training[list(feature_columns)], training["Target_Close"])
    predictions = model.predict(testing[list(feature_columns)])
    actual = testing["Target_Close"]

    metrics = {
        "MAE": float(mean_absolute_error(actual, predictions)),
        "MSE": float(mean_squared_error(actual, predictions)),
        "RMSE": float(mean_squared_error(actual, predictions) ** 0.5),
        "R2": float(r2_score(actual, predictions)),
    }
    comparison = pd.DataFrame(
        {
            "Feature_Date": testing["Date"].to_numpy(),
            "Prediction_Date": testing["Target_Date"].to_numpy(),
            "Actual_Close": actual.to_numpy(),
            "Predicted_Close": predictions,
        }
    ).reset_index(drop=True)

    return TrainingResult(
        model=model,
        feature_columns=feature_columns,
        metrics=metrics,
        comparison=comparison,
        training_rows=len(training),
        testing_rows=len(testing),
        train_end_target_date=pd.Timestamp(training["Target_Date"].iloc[-1]),
        test_start_feature_date=pd.Timestamp(testing["Date"].iloc[0]),
    )


if __name__ == "__main__":
    from data_loading import DEFAULT_CSV_PATH, load_csv
    from preprocessing import preprocess_data

    cleaned_data = preprocess_data(load_csv(DEFAULT_CSV_PATH))
    result = train_and_evaluate(cleaned_data)
    print(f"Training rows: {result.training_rows}")
    print(f"Testing rows: {result.testing_rows}")
    print(f"Last training target date: {result.train_end_target_date.date()}")
    print(f"First test feature date: {result.test_start_feature_date.date()}")
    print("\nEvaluation metrics (lower error is better):")
    print(f"MAE:  {result.metrics['MAE']:.4f} price units on average")
    print(f"MSE:  {result.metrics['MSE']:.4f} squared price units")
    print(f"RMSE: {result.metrics['RMSE']:.4f} price units")
    print(f"R2:   {result.metrics['R2']:.4f} (1 is perfect; 0 matches the mean baseline)")
    print("\nActual versus predicted next-session closes (first 10 test rows):")
    print(result.comparison.head(10).to_string(index=False))