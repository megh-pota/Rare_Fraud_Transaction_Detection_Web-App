import requests

url = "http://127.0.0.1:5000/predict"

payload = {
    "features": [0.1] * 30   # MUST match number of features
}

response = requests.post(url, json=payload)

print("Status code:", response.status_code)
print("Raw response:", response.text)

# Only parse JSON if response is OK
if response.headers.get("Content-Type") == "application/json":
    print("JSON:", response.json())

# Explain Error
"""I built an end-to-end fraud detection system using classical machine learning.
I trained the model in Google Colab, handled class imbalance, saved the model artifacts, and exposed predictions through a Flask REST API.
During integration, I debugged a data type issue in the target variable that caused prediction errors, fixed it at the preprocessing stage, retrained the model, and redeployed the API successfully."""

"""#Since the model was trained with feature names,
# I ensured the inference input uses the same schema by reconstructing a Pandas DataFrame in the Flask API.
# This avoids feature mismatch issues and ensures consistent predictions."""