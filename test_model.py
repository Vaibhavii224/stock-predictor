from model.predictor import StockPredictor
import matplotlib.pyplot as plt

# Test with a small training (fewer epochs for testing)
print("🧠 Testing model training...")
try:
    predictor = StockPredictor(lookback=30)  # Smaller lookback for faster testing
    history, data = predictor.train_model("AAPL", epochs=5)  # Just 5 epochs for testing
    
    print("✅ Model trained successfully!")
    print(f"Training history keys: {history.history.keys()}")
    print(f"Final loss: {history.history['loss'][-1]:.4f}")
    
    # Test prediction
    predictions, future_dates, historical_data = predictor.predict_future(days=7)
    print("✅ Predictions generated successfully!")
    print(f"Predicted prices for next 7 days: {predictions}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()