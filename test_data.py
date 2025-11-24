from model.data_loader import DataLoader

# Test data loading
loader = DataLoader()
try:
    data = loader.fetch_data("AAPL", period="1mo")
    print("✅ Data fetched successfully!")
    print(f"Data shape: {data.shape}")
    print(f"Columns: {data.columns.tolist()}")
    print(f"Latest price: ${data['Close'].iloc[-1]:.2f}")
except Exception as e:
    print(f"❌ Error: {e}")