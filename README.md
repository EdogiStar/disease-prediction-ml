# Disease Prediction ML Service

A FastAPI-based machine learning service that predicts diseases from user-provided symptoms using a trained Decision Tree classifier.

## Features

- Decision Tree disease prediction
- 132 supported symptoms
- Input validation and symptom normalization
- Duplicate and invalid symptom handling
- Prediction confidence score
- Health check endpoint
- REST API with FastAPI
- Model training and evaluation pipeline

## Tech Stack

- Python
- FastAPI
- Scikit-learn
- Pandas
- Joblib
- Uvicorn

## API Endpoints

Method| Endpoint| Description
GET| "/"| API status
GET| "/health"| Health check
GET| "/symptoms"| Get available symptoms
POST| "/predict"| Predict a disease

## Project Structure

disease-prediction-ml/
├── data/
│   ├── Training.csv
│   └── Testing.csv
├── model/
│   └── disease_model.pkl
├── api.py
├── train.py
├── predict.py
├── requirements.txt
└── .gitignore

### Running Locally

pip install -r requirements.txt

### Train the model:

python train.py

### Start the API:

uvicorn api:app --reload

### Model Performance

The Decision Tree achieved 97.62% accuracy on the provided test dataset.

«This system provides machine-learning predictions for educational and informational purposes and is not a substitute for professional medical diagnosis.»

### Author 

Isah Muhammad Alhaji 