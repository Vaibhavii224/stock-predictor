from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np

class LSTMModel:
    def __init__(self, lookback=30):
        self.lookback = lookback
        self.model = None
        
    def build_model(self):
        """Build LSTM model architecture"""
        self.model = Sequential([
            LSTM(32, return_sequences=True, input_shape=(self.lookback, 1)),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16),
            Dense(1)
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mean_squared_error',
            metrics=['mae']
        )
        
        return self.model
    
    def train(self, X_train, y_train, epochs=20, batch_size=16, validation_split=0.1):
        """Train the LSTM model"""
        early_stop = EarlyStopping(
            monitor='val_loss', 
            patience=5,
            restore_best_weights=True
        )
        
        history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=1
        )
        
        return history
    
    def predict(self, X, verbose=0):
        """Make predictions"""
        return self.model.predict(X, verbose=verbose)