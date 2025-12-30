from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model/fraud_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

@app.route("/")
def home():
    return jsonify({"status": "Fraud Detection API is running"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if data is None or "features" not in data:
            return jsonify({"error": "Missing 'features' in request"}), 400

        features = data["features"]

        if len(features) != len(feature_names):
            return jsonify({
                "error": f"Expected {len(feature_names)} features, got {len(features)}"
            }), 400

        input_df = pd.DataFrame([features], columns=feature_names)

        prediction = model.predict(input_df)

        fraud_value = int(float(prediction[0]))

        return jsonify({"fraud": fraud_value})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)

# I exposed the trained model through a REST API using Flask for real-time predictions.

#Since the model was trained with feature names,
# I ensured the inference input uses the same schema by reconstructing a Pandas DataFrame in the Flask API.
# This avoids feature mismatch issues and ensures consistent predictions.

# why created 2 files app.py and response.py
"""I followed a client–server separation approach.
app.py is responsible for serving the trained ML model through a REST API.
response.py works as a client that sends HTTP requests to the /predict endpoint.
This allowed me to test the API independently without mixing server logic and request logic in the same file."""