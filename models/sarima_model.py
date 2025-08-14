from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt

def train_sarima(ts, order=(1,1,1), seasonal_order=(1,1,1,52)):
    model = SARIMAX(ts, order=order, seasonal_order=seasonal_order)
    model_fit = model.fit(disp=False)
    return model_fit

def forecast_sarima(model_fit, start, end):
    return model_fit.predict(start=start, end=end)

def plot_sarima(train_ts, test_ts, forecast, store, dept):
    plt.figure(figsize=(12,4))
    plt.plot(train_ts.index, train_ts, label='Train', color='blue')
    plt.plot(test_ts.index, test_ts, label='Actual', color='green')
    plt.plot(forecast.index, forecast, label='Forecast', color='orange')
    plt.title(f'SARIMA Forecast: Store {store}, Dept {dept}')
    plt.xlabel('Date')
    plt.ylabel('Weekly Sales')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
