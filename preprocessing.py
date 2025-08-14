import pandas as pd

def load_data(train_path='data/train.csv', test_path='data/test.csv', features_path='data/features.csv'):
    train = pd.read_csv(train_path, parse_dates=['Date'])
    test = pd.read_csv(test_path, parse_dates=['Date'])
    features = pd.read_csv(features_path)
    return train, test, features

def feature_engineering(df):
    df = df.reset_index(drop=True)
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week
    df['Lag_1'] = df.groupby('Store')['Weekly_Sales'].shift(1)
    df['Lag_2'] = df.groupby('Store')['Weekly_Sales'].shift(2)
    df['Rolling_4'] = df.groupby('Store')['Weekly_Sales'].shift(1).rolling(4).mean()
    df = df.dropna()
    return df



