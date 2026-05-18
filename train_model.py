import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

# Sample dataset (you can improve later)
data = {
    "age": [25, 45, 35, 50, 23, 40, 60, 48],
    "bmi": [22, 30, 28, 35, 20, 32, 36, 31],
    "glucose": [85, 150, 120, 160, 90, 140, 180, 155],
    "bp": [80, 90, 85, 95, 75, 88, 100, 92],
    "risk": [0, 1, 0, 1, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[["age", "bmi", "glucose", "bp"]]
y = df["risk"]

model = LogisticRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("✅ model.pkl created")
