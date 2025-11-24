import numpy as np
from .data_loader import DataLoader
from .model_builder import LSTMModel
import pandas as pd

class StockPredictor:
    def __init__(self, lookback=30):
        self.lookback = lookback
        self.data_loader = DataLoader()
        self.model = None
        self.is_trained = False
        self.current_symbol = None
        
    def train_model(self, symbol, epochs=20):
        """Train model on specific stock symbol"""
        try:
            # Fetch and prepare data
            data = self.data_loader.fetch_data(symbol, period="1y")
            X, y, close_prices = self.data_loader.prepare_data(data, self.lookback)
            
            # Build and train model
            self.model = LSTMModel(self.lookback)
            self.model.build_model()
            history = self.model.train(X, y, epochs=epochs, batch_size=16)
            
            self.is_trained = True
            self.current_symbol = symbol
            
            return history, data
        except Exception as e:
            raise Exception(f"Training failed: {str(e)}")
    
    def predict_future(self, days=30):
        """Predict future stock prices"""
        if not self.is_trained:
            raise Exception("Model must be trained first")
            
        try:
            # Get recent data for prediction
            data = self.data_loader.fetch_data(self.current_symbol, period="1y")
            X_pred, close_prices = self.data_loader.create_prediction_data(data, self.lookback)
            
            # Generate predictions
            predictions = []
            current_batch = X_pred
            
            for _ in range(days):
                current_pred = self.model.predict(current_batch, verbose=0)
                predictions.append(float(current_pred[0, 0]))
                
                # Update batch for next prediction
                current_batch = np.append(
                    current_batch[:, 1:, :],
                    current_pred.reshape(1, 1, 1),
                    axis=1
                )
            
            # Inverse transform predictions
            predictions = np.array(predictions).reshape(-1, 1)
            predictions = self.data_loader.scaler.inverse_transform(predictions)
            
            # Convert to Python native types
            predictions = [float(pred[0]) for pred in predictions]
            
            # Create dates for predictions
            last_date = data.index[-1]
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=days,
                freq='D'
            )
            
            return predictions, future_dates, data
        except Exception as e:
            raise Exception(f"Prediction failed: {str(e)}")