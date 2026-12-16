import pandas as pd

from exploratory_analysis import add_analysis_columns
from model_training import TrainingResult, train_and_evaluate


def predict_next_close(
    data: pd.DataFrame, training_result: TrainingResult
) -> dict[str, pd.Timestamp | float]:
    """Estimate the next observed session's close from the latest available row."""
    analyzed = add_analysis_columns(data)
    latest = analyzed.iloc[[-1]]
    feature_columns = list(training_result.feature_columns)
    missing_features = set(feature_columns) - set(latest.columns)
    if missing_features:
        raise ValueError(
            f"Prediction data is missing model features: {', '.join(sorted(missing_features))}"
        )
    if latest[feature_columns].isna().any().any():
        raise ValueError(
            "The latest row does not have enough valid history for prediction. "
            "At least 50 chronological closing prices are needed."
        )

    predicted_close = float(training_result.model.predict(latest[feature_columns])[0])
    return {
        "based_on_date": pd.Timestamp(latest["Date"].iloc[0]),
        "predicted_next_close": predicted_close,
    }


if __name__ == "__main__":
    from data_loading import DEFAULT_CSV_PATH, load_csv
    from preprocessing import preprocess_data

    cleaned_data = preprocess_data(load_csv(DEFAULT_CSV_PATH))
    trained_model = train_and_evaluate(cleaned_data)
    prediction = predict_next_close(cleaned_data, trained_model)
    print(f"Most recent observed trading date: {prediction['based_on_date'].date()}")
    print(
        "Estimated close for the next observed trading session: "
        f"{prediction['predicted_next_close']:,.2f}"
    )
    print("This is a simple educational estimate, not financial advice.")