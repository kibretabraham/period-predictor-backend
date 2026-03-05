import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Example dataset
data = {
    "stress": [2, 3, 4, 1, 2, 3, 2, 4],
    "sleep_hours": [7, 6, 5, 8, 7, 6, 7, 5],
    "cycle_length": [28, 29, 27, 30, 28, 29, 28, 27]
}

df = pd.DataFrame(data)

# Features and target
X = df[["stress", "sleep_hours"]]
y = df["cycle_length"]

# Train the model
model = LinearRegression()
model.fit(X, y)

# Save the trained model as cycle_model.pkl
joblib.dump(model, "cycle_model.pkl")

print("cycle_model.pkl created successfully!")