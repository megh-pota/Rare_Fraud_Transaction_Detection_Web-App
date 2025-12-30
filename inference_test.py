import joblib
import numpy as np
import pandas as pd

# Load artifacts
model = joblib.load("model/fraud_model.pkl")
scaler = joblib.load("model/scaler.pkl")
feature_names = joblib.load("model/feature_names.pkl")

# Create dummy transaction with correct schema
sample_input = pd.DataFrame(
    np.random.rand(1, len(feature_names)),
    columns=feature_names
)

# Predict
prediction = model.predict(sample_input)

print("Fraud" if prediction[0] == 1 else "Normal")


# Why use Features Names ?
# I ensure the inference input has the same feature names
# and order as the training data by preserving the schema.
# This avoids feature mismatch issues in production.