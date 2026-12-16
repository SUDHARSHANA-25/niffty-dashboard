# niffty-dashboard

Stock Market Data Analysis and Price Prediction using Machine Learning

## Stock Market Data Analysis and Price Prediction Using Machine Learning

This beginner-friendly project reads the Kaggle CSV already in `archive/data.csv`. It cleans the real data, explores prices and returns, evaluates a Linear Regression model on later dates, and provides a Streamlit dashboard. It does not generate or substitute stock data.

## Dataset

The inspected CSV contains 6,315 rows and the columns `Date`, `Open`, `High`, `Low`, and `Close`. It does not contain `Volume` or ticker/company metadata, so the dashboard labels volume and ticker as unavailable rather than fabricating values. Upload a real OHLCV CSV with the `Upload a CSV with Volume` control to use its volume column. The status is historical because this project does not connect to a live quote source.

The project can extract `archive.zip` into `archive/` when the expected CSV is missing. To use a different Kaggle file, place its CSV in `archive/` and select it in the dashboard. The file needs a date column and a closing-price column; common spelling and capitalization variations are recognized.

## Project files

- `data_loading.py`: find CSV files, safely extract the ZIP, and read CSV data.
- `preprocessing.py`: standardize common column labels, convert dates and prices, remove invalid required rows and exact duplicates, sort by date, and report data quality.
- `exploratory_analysis.py`: show the first five rows, shape, statistics, closing-price chart, 20/50-day moving averages, and daily percentage returns. It plots volume only when usable volume data exists.
- `model_training.py`: create next-session targets, train Linear Regression using an 80/20 chronological split, and calculate MAE, MSE, RMSE, and R-squared.
- `prediction.py`: use the latest observed row to estimate the close for the next observed trading session.
- `dashboard.py`: provide a dark Plotly terminal with candlesticks, interactive price/return/prediction charts, model metrics, searchable/downloadable history, and dataset/date controls.
- `requirements.txt`: Python packages used by the project.

## Install on Windows

Open the project folder in VS Code. In the integrated PowerShell terminal, create and activate a virtual environment, then install the packages:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, call the environment's Python directly:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run each stage

Run these commands from the project root. If the environment is activated, use `python`; otherwise replace it with `& .\.venv\Scripts\python.exe`.

```powershell
python data_loading.py
python preprocessing.py
python exploratory_analysis.py
python model_training.py
python prediction.py
```

The exploration script opens chart windows. The training script prints the chronological split, the four metrics, and a sample of actual versus predicted test closes. The prediction script prints an estimate based on the most recent date in the CSV; it cannot know the future exchange calendar.

## Run the dashboard

```powershell
python -m streamlit run dashboard.py
```

Streamlit prints a local URL, normally `http://localhost:8501`. Choose System, Dark, or Light under Appearance. Choose Candlestick, Line, or Area in the sidebar, toggle moving averages, zoom and hover over Plotly charts, search table rows, upload real OHLCV data, and download the filtered table as CSV. System mode follows the browser's system color-scheme preference. The date filter changes the visible charts and table. Model evaluation always uses the complete cleaned history so that selecting a chart window does not change the reported score.

## How the model works

Each training example uses information available through day $t$ to estimate the close on the next observed trading date $t+1$. The feature columns are the available Open, High, Low, and Close values, plus trailing moving averages and the daily return. The target is created with `Close.shift(-1)`. Date itself is not a feature.

The moving average over $k$ sessions is:

$$MA_k(t)=\frac{1}{k}\sum_{i=0}^{k-1}Close_{t-i}$$

The daily percentage return is:

$$Return_t=\left(\frac{Close_t}{Close_{t-1}}-1\right)\times 100$$

Linear Regression learns weights for the available features:

$$\hat{y}_{t+1}=b+w_1x_{1,t}+w_2x_{2,t}+\cdots+w_nx_{n,t}$$

The split is chronological, not random. One boundary example is left out so a training target does not overlap the first test feature date.

## Evaluation metrics

- **MAE**: average absolute prediction error, in price units. Lower is better.
- **MSE**: average squared error. Large misses receive more weight; its units are squared.
- **RMSE**: square root of MSE, so the error is back in price units. Lower is better.
- **R-squared (R²)**: compares the predictions with a mean-value baseline. A value of 1 is perfect, 0 matches that baseline, and a negative value is worse than it.

These metrics describe one historical test period, not guaranteed future performance. This project is for learning and is not financial advice.
