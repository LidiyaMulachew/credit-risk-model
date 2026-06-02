from fastapi import FastAPI
import pandas as pd
import joblib

from src.api.pydantic_models import CustomerInput, PredictionOutput

app = FastAPI(title="Credit Risk API")

# =========================
# LOAD MODEL (FIXED PATH)
# =========================
model = joblib.load("random_forest_model.pkl")


# =========================
# HEALTH CHECK
# =========================
@app.get("/")
def home():
    return {"message": "Credit Risk API is running"}


# =========================
# PREDICT ENDPOINT
# =========================
@app.post("/predict", response_model=PredictionOutput)
def predict(data: CustomerInput):

    input_df = pd.DataFrame([data.dict()])

    # probability of class 1 (HIGH RISK)
    prediction_proba = model.predict_proba(input_df)[0][1]

    prediction_class = 1 if prediction_proba > 0.5 else 0

    return PredictionOutput(
        risk_probability=float(prediction_proba),
        risk_class=int(prediction_class)
    )