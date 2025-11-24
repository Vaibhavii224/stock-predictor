import os
import json
import numpy as np
from flask import Flask, render_template, request, jsonify
from model.predictor import StockPredictor
import plotly
import plotly.graph_objects as go

app = Flask(__name__)

# Popular stock symbols - International and Indian
STOCK_SYMBOLS = {
    # US Stocks
    'AAPL': 'Apple Inc.',
    'GOOGL': 'Alphabet Inc. (Google)',
    'MSFT': 'Microsoft Corporation',
    'AMZN': 'Amazon.com Inc.',
    'TSLA': 'Tesla Inc.',
    'META': 'Meta Platforms Inc. (Facebook)',
    'NFLX': 'Netflix Inc.',
    'NVDA': 'NVIDIA Corporation',
    
    # Indian Stocks (NSE)
    'RELIANCE.NS': 'Reliance Industries Ltd',
    'TCS.NS': 'Tata Consultancy Services',
    'INFY.NS': 'Infosys Ltd',
    'HDFCBANK.NS': 'HDFC Bank Ltd',
    'HINDUNILVR.NS': 'Hindustan Unilever Ltd',
    'ITC.NS': 'ITC Ltd',
    'SBIN.NS': 'State Bank of India',
    'BHARTIARTL.NS': 'Bharti Airtel Ltd',
    'KOTAKBANK.NS': 'Kotak Mahindra Bank',
    'ICICIBANK.NS': 'ICICI Bank Ltd',
    
    # Tata Group Companies
    'TATAMOTORS.NS': 'Tata Motors Ltd',
    'TATASTEEL.NS': 'Tata Steel Ltd',
    'TATAPOWER.NS': 'Tata Power Ltd',
    'TITAN.NS': 'Titan Company Ltd',
    'TATACONSUM.NS': 'Tata Consumer Products',
    
    # Other Popular Indian Stocks
    'ONGC.NS': 'Oil and Natural Gas Corporation',
    'ZOMATO.NS': 'Zomato Ltd',
    'ADANIPORTS.NS': 'Adani Ports and SEZ',
    'WIPRO.NS': 'Wipro Ltd',
    'LT.NS': 'Larsen & Toubro Ltd',
    'MARUTI.NS': 'Maruti Suzuki India',
    'AXISBANK.NS': 'Axis Bank Ltd',
    'ASIANPAINT.NS': 'Asian Paints Ltd',
    'DMART.NS': 'Avenue Supermarts (D-Mart)',
    
    # Tech Stocks
    'TECHM.NS': 'Tech Mahindra Ltd',
    'HCLTECH.NS': 'HCL Technologies Ltd',
    
    # Automobile
    'M&M.NS': 'Mahindra & Mahindra Ltd',
    'BAJAJ-AUTO.NS': 'Bajaj Auto Ltd',
    'HEROMOTOCO.NS': 'Hero MotoCorp Ltd',
    
    # Pharma
    'SUNPHARMA.NS': 'Sun Pharmaceutical Ltd',
    'DRREDDY.NS': 'Dr. Reddy\'s Laboratories',
    'CIPLA.NS': 'Cipla Ltd',
    
    # FMCG
    'NESTLEIND.NS': 'Nestle India Ltd',
    'BRITANNIA.NS': 'Britannia Industries Ltd',
    
    # Energy
    'NTPC.NS': 'NTPC Ltd',
    'POWERGRID.NS': 'Power Grid Corporation'
}

@app.route('/')
def index():
    return render_template('index.html', symbols=STOCK_SYMBOLS)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        symbol = request.form.get('symbol')
        days = int(request.form.get('days', 30))
        
        if symbol not in STOCK_SYMBOLS:
            return jsonify({'error': 'Invalid stock symbol'}), 400
        
        print(f"🚀 Starting prediction for {symbol}...")
        
        # Create new predictor instance for each request
        predictor = StockPredictor(lookback=30)
        
        # Train model with reduced parameters for speed
        history, historical_data = predictor.train_model(symbol, epochs=20)
        print("✅ Model training completed")
        
        # Generate predictions
        predictions, future_dates, data = predictor.predict_future(days=min(days, 30))
        print("✅ Predictions generated")
        
        # Create visualization
        fig = go.Figure()
        
        # Historical data (last 90 days for cleaner chart)
        recent_data = historical_data.tail(90)
        fig.add_trace(go.Scatter(
            x=recent_data.index,
            y=recent_data['Close'],
            mode='lines',
            name='Historical Prices',
            line=dict(color='#2563eb')
        ))
        
        # Predictions
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=predictions,
            mode='lines+markers',
            name='Predicted Prices',
            line=dict(color='#dc2626', dash='dash')
        ))
        
        # Determine currency symbol based on stock
        currency_symbol = '₹' if '.NS' in symbol else '$'
        currency_text = 'INR' if '.NS' in symbol else 'USD'
        
        fig.update_layout(
            title=f'{STOCK_SYMBOLS[symbol]} ({symbol}) Stock Price Prediction',
            xaxis_title='Date',
            yaxis_title=f'Price ({currency_text})',
            hovermode='x unified',
            showlegend=True,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
        )
        
        # Convert plot to JSON
        graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        
        # Convert all NumPy values to Python native types
        last_price = float(historical_data['Close'].iloc[-1])
        predicted_prices = [float(price) for price in predictions]
        
        # Calculate changes
        price_change = predicted_prices[-1] - last_price
        percent_change = ((predicted_prices[-1] - last_price) / last_price) * 100
        
        stats = {
            'current_price': last_price,
            'predicted_price_final': predicted_prices[-1],
            'price_change': price_change,
            'percent_change': percent_change,
            'prediction_dates': [date.strftime('%Y-%m-%d') for date in future_dates],
            'predicted_prices': predicted_prices,
            'currency_symbol': currency_symbol,
            'is_indian_stock': '.NS' in symbol
        }
        
        print(f"✅ Successfully completed prediction for {symbol}")
        
        return jsonify({
            'graphJSON': graphJSON,
            'stats': stats,
            'symbol': symbol,
            'company_name': STOCK_SYMBOLS[symbol]
        })
        
    except Exception as e:
        print(f"❌ Error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/symbols')
def get_symbols():
    return jsonify(STOCK_SYMBOLS)

@app.route('/health')
def health():
    return jsonify({"status": "healthy", "message": "Stock Predictor API is running"})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug_mode = os.environ.get('DEBUG', 'False').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug_mode)