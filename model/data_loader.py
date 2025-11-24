import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
    def fetch_data(self, symbol, period="1y"):
        """Fetch historical stock data from Yahoo Finance"""
        try:
            stock = yf.Ticker(symbol)
            data = stock.history(period=period)
            if data.empty:
                raise ValueError(f"No data found for symbol: {symbol}")
            return data
        except Exception as e:
            raise Exception(f"Error fetching data: {str(e)}")
    
    def prepare_data(self, data, lookback=30):
        """Prepare data for LSTM training"""
        # Use only 'Close' price
        close_prices = data['Close'].values.reshape(-1, 1)
        
        # Normalize the data
        scaled_data = self.scaler.fit_transform(close_prices)
        
        # Create training data
        X, y = [], []
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        
        # Reshape X for LSTM [samples, time steps, features]
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        return X, y, close_prices
    
    def create_prediction_data(self, data, lookback=30):
        """Create data for future predictions"""
        close_prices = data['Close'].values.reshape(-1, 1)
        scaled_data = self.scaler.transform(close_prices)
        
        X_pred = []
        X_pred.append(scaled_data[-lookback:, 0])
        X_pred = np.array(X_pred)
        X_pred = np.reshape(X_pred, (X_pred.shape[0], X_pred.shape[1], 1))
        
        return X_pred, close_prices