This repository contains a complete time series forecasting project using LightGBM, LSTM, and SARIMA models. The project includes data preprocessing, feature engineering, model training, evaluation, and visualization.

TimeSeries/
│
│─ main.py
│─ preprocessing.py
│─ models/
│     ├─ lgb_model.py
│     ├─ lstm_model.py
│     └─ sarima_model.py
└─ data/
    ├─ train.csv
    ├─ test.csv
    └─ features.csv
    
1. LightGBM (Gradient Boosting Regressor)

Used for non-linear relationships and fast processing of large datasets.

Key features: Lag_1, Lag_2, Rolling_4, Year, Month, Week, Store, Dept.

Results are visualized using rolling averages.

2. LSTM (Long Short-Term Memory Network)

RNN-based model designed to learn sequential time dependencies.

Inputs: lag features and rolling averages.

Architecture: 1 LSTM layer (50 units) + Dense output layer.

Visualizations show predicted vs actual sales for specific stores and departments.

3. SARIMA (Seasonal AutoRegressive Integrated Moving Average)

Classic statistical time series model considering trend and seasonality.

Parameters: order=(p,d,q) and seasonal_order=(P,D,Q,s).

Visualization: train, test, and forecast comparisons for each store and department.


How to Run

Clone the repository:
git clone https://github.com/leman-cap13/TimeSeries.git

Make sure you have the required packages installed:
pip install -r requirements.txt

Run the main scrip