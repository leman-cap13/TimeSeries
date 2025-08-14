import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

def prepare_lstm_data(data, features=['Lag_1','Lag_2','Rolling_4'], target='Weekly_Sales', store_id=1, dept_id=1, train_ratio=0.8):
    df = data[(data['Store']==store_id) & (data['Dept']==dept_id)].sort_values('Date')
    X = df[features].values
    y = df[target].values

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(X).reshape((X.shape[0], 1, X.shape[1]))
    y_scaled = scaler_y.fit_transform(y.reshape(-1,1))

    train_size = int(len(X_scaled)*train_ratio)
    X_train, X_test = X_scaled[:train_size], X_scaled[train_size:]
    y_train, y_test = y_scaled[:train_size], y_scaled[train_size:]
    return X_train, X_test, y_train, y_test, scaler_y

def train_lstm(X_train, y_train, epochs=50, batch_size=16):
    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dense(1))
    model.compile(optimizer=Adam(0.01), loss='mse')
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1, shuffle=False)
    return model

def predict_lstm(model, X_test, scaler_y):
    y_pred_scaled = model.predict(X_test)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    return y_pred

def plot_lstm(y_test_real, y_pred, store, dept):
    plt.figure(figsize=(12,4))
    plt.plot(y_test_real, label='Actual', color='blue')
    plt.plot(y_pred, label='Predicted', color='orange')
    plt.title(f'LSTM Forecast: Store {store}, Dept {dept}')
    plt.xlabel('Weeks')
    plt.ylabel('Weekly Sales')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
