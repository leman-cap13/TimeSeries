import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

def train_lgb(X_train, y_train):
    model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_lgb(model, X_test, y_test):
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    score = model.score(X_test, y_test)
    return y_pred, rmse, score

def plot_lgb_total(test_df, y_pred):
    df_plot = test_df.copy()
    df_plot = df_plot.reset_index(drop=True)
    df_plot['Predicted'] = y_pred
    total_plot = df_plot.groupby('Date')[['Weekly_Sales','Predicted']].sum()
    total_plot['Weekly_Sales_Roll'] = total_plot['Weekly_Sales'].rolling(4).mean()
    total_plot['Predicted_Roll'] = total_plot['Predicted'].rolling(4).mean()
    
    plt.figure(figsize=(15,5))
    plt.plot(total_plot.index, total_plot['Weekly_Sales_Roll'], label='Actual', color='blue', linewidth=2)
    plt.plot(total_plot.index, total_plot['Predicted_Roll'], label='Predicted', color='orange', linewidth=2)
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)
    plt.title('Total Weekly Sales (Smoothed) - LightGBM')
    plt.xlabel('Date')
    plt.ylabel('Weekly Sales')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
