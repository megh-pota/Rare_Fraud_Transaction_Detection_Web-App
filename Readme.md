# 🚨 Rare Fraud Transaction Detection – Machine Learning Web Application

## 📌 Overview
This project is an **end-to-end Machine Learning web application** that detects **rare fraudulent credit card transactions** using **classical machine learning techniques**.  
The trained model is deployed through a **Flask REST API** and tested using a separate client script.

The project focuses on **real-world ML engineering practices**, including data preprocessing, handling imbalanced datasets, model persistence, API deployment, and debugging production-level issues.

---

## 🎯 Problem Statement
Fraud detection is a challenging machine learning problem because fraudulent transactions occur very rarely compared to normal transactions.  
The objective of this project is to **identify fraud cases accurately while minimizing missed frauds**, making recall and ROC-AUC more important than accuracy.

---

## 🧠 Key Concepts Used
- Binary Classification  
- Imbalanced Dataset Handling  
- Feature Scaling  
- Model Comparison & Selection  
- Model Persistence  
- REST API Development  
- Client–Server Architecture  

---

## 🛠️ Tech Stack
- **Language:** Python  
- **Libraries:** NumPy, Pandas, scikit-learn, imbalanced-learn  
- **Model Persistence:** joblib  
- **Backend:** Flask  
- **Environment:** Local Virtual Environment / Google Colab  
- **API Testing:** Python Requests  

---

## 📂 Project Structure
Rare_Fraud_Transaction_Detection_Web-App/
│
├── app.py # Flask API for model inference
├── response.py # Client script to test the API
├── fraud_model.pkl # Trained ML model
├── scaler.pkl # Feature scaler
├── feature_names.pkl # Feature schema used during training
├── requirements.txt # Project dependencies
└── README.md # Project documentation


---

## 🔍 Dataset
- **Source:** Kaggle – Credit Card Fraud Detection Dataset  
- **Type:** Numerical, anonymized transaction features  
- **Target Column:** `Class`  
  - `0` → Normal transaction  
  - `1` → Fraudulent transaction  
- **Challenge:** Highly imbalanced dataset (fraud cases < 1%)

---

## ⚙️ Model Development
1. Dataset loading and inspection  
2. Cleaning and correcting the target column (`Class`)  
3. Feature scaling for fair learning  
4. Baseline model: Logistic Regression  
5. Final model: Random Forest  
6. Evaluation using Recall, F1-score, and ROC-AUC  
7. Saving trained model and artifacts using `joblib`

---

## 🚀 API Workflow
- The trained model is loaded inside a Flask application (`app.py`)
- A `/predict` endpoint accepts POST requests with transaction features
- Input data is validated and converted into the correct feature schema
- The model performs inference
- Prediction is returned as a JSON response

---

## 🧪 API Testing
The `response.py` file acts as a **client** that:
- Sends POST requests to the `/predict` endpoint
- Simulates real-world consumers such as frontend applications or external services
- Validates API responses independently from the server

---

## 🛠️ Working Explanation (End-to-End Flow)

1. **Dataset Loading**  
   The transaction dataset is loaded and analyzed. Fraud cases are significantly fewer than normal cases.

2. **Data Preprocessing**  
   The target column is cleaned and converted to numeric format. Feature scaling is applied to ensure consistent learning.

3. **Model Training & Selection**  
   Multiple models are trained and compared. Random Forest is selected based on superior recall and ROC-AUC.

4. **Model Saving**  
   The trained model, scaler, and feature names are saved for reuse without retraining.

5. **API Development**  
   A lightweight Flask API exposes the `/predict` endpoint for real-time predictions.

6. **Client Testing**  
   A separate client script sends requests to the API and receives predictions.

7. **Prediction Output**  
   - `0` → Normal transaction  
   - `1` → Fraudulent transaction  

---

## ✅ Key Design Decisions
- **Simple API, Smart Model:** ML complexity is handled during training, not in the API  
- **Separation of Concerns:** Training, API, and testing logic are independent  
- **Production Mindset:** Saved artifacts, schema validation, and robust error handling  

---

## 🧠 Issues Faced & Fixes
- Dataset path differences between Kaggle and Colab  
- Feature name mismatch during inference  
- Incorrect target data types causing prediction errors  
- API method mismatch (GET vs POST)  
- JSON parsing and response handling errors  

All issues were fixed at the **root cause level**, followed by retraining and redeployment.

---

## 📈 Future Improvements
- Hyperparameter tuning  
- Advanced imbalance techniques (SMOTE, cost-sensitive learning)  
- Model monitoring and drift detection  
- Frontend integration  
- Cloud deployment  

---

## 🏁 Conclusion
This project demonstrates a **complete machine learning lifecycle**, from data preprocessing and model training to deployment and API testing.  
It reflects **real-world ML engineering practices** and is suitable for **ML Intern / Fresher / Entry-Level roles**.

---

## 👤 Author
**Megh Pota**  
Aspiring Machine Learning Engineer / Data Scientist
