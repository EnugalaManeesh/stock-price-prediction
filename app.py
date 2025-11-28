from flask import Flask, render_template, request, jsonify
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

def load_model():
    return LinearRegression()

model = load_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    last_prices = np.array(data['last_prices']).reshape(-1, 1)
    days = np.arange(len(last_prices)).reshape(-1, 1)
    model.fit(days, last_prices)
    future_day = np.array([[len(last_prices)]])
    pred = model.predict(future_day)[0][0]
    return jsonify({'prediction': float(pred)})

if __name__ == "__main__":
    app.run(debug=True)
