from flask import Flask, request, jsonify
import pandas as pd
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
import joblib
import os

app = Flask(__name__)
MODEL_FILE = "cycle_model.pkl"

# Train or load model
if not os.path.exists(MODEL_FILE):
    data = {
        "stress": [2, 3, 4, 1, 2, 3, 2, 4],
        "sleep_hours": [7, 6, 5, 8, 7, 6, 7, 5],
        "cycle_length": [28, 29, 27, 30, 28, 29, 28, 27]
    }
    df = pd.DataFrame(data)
    X = df[["stress", "sleep_hours"]]
    y = df["cycle_length"]

    model = LinearRegression()
    model.fit(X, y)
    joblib.dump(model, MODEL_FILE)
else:
    model = joblib.load(MODEL_FILE)

# API Endpoint
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    stress = data.get("stress")
    sleep_hours = data.get("sleep_hours")
    last_period_str = data.get("last_period")

    predicted_cycle = model.predict([[stress, sleep_hours]])
    predicted_cycle_length = round(predicted_cycle[0])

    last_period_date = datetime.strptime(last_period_str, "%Y-%m-%d")
    next_period_date = last_period_date + timedelta(days=predicted_cycle_length)

    return jsonify({
        "predicted_cycle_length": predicted_cycle_length,
        "next_period_date": next_period_date.strftime("%Y-%m-%d")
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)