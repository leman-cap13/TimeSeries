from preprocessing import load_data, feature_engineering
from models import lgb_model, lstm_model, sarima_model
import pandas as pd

# Load and preprocess
train, test, features = load_data()
data = pd.concat([train, test]).reset_index(drop=True)
data = feature_engineering(data)

train_df = data[data['Year'] < 2012]
test_df = data[data['Year'] == 2012]

X_train = train_df[['Store','Dept','Year','Month','Week','Lag_1','Lag_2','Rolling_4']]
y_train = train_df['Weekly_Sales']
X_test = test_df[['Store','Dept','Year','Month','Week','Lag_1','Lag_2','Rolling_4']]
y_test = test_df['Weekly_Sales']

# LightGBM
lgbm_model = lgb_model.train_lgb(X_train, y_train)
y_pred_lgb, rmse, score = lgb_model.evaluate_lgb(lgbm_model, X_test, y_test)
print("LightGBM RMSE:", rmse)
lgb_model.plot_lgb_total(test_df, y_pred_lgb)

# LSTM
store_id, dept_id = 1, 1
X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm, scaler_y = lstm_model.prepare_lstm_data(data, store_id=store_id, dept_id=dept_id)
lstm_model_obj = lstm_model.train_lstm(X_train_lstm, y_train_lstm)
y_pred_lstm = lstm_model.predict_lstm(lstm_model_obj, X_test_lstm, scaler_y)
y_test_real = scaler_y.inverse_transform(y_test_lstm)
lstm_model.plot_lstm(y_test_real, y_pred_lstm, store_id, dept_id)

# SARIMA
data_sd = data[(data['Store']==store_id) & (data['Dept']==dept_id)].sort_values('Date')
ts = data_sd.set_index('Date')['Weekly_Sales']
train_size = int(0.8*len(ts))
train_ts, test_ts = ts[:train_size], ts[train_size:]
sarima_model_obj = sarima_model.train_sarima(train_ts)
forecast = sarima_model.forecast_sarima(sarima_model_obj, start=test_ts.index[0], end=test_ts.index[-1])
sarima_model.plot_sarima(train_ts, test_ts, forecast, store_id, dept_id)
