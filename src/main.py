from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

MODEL_PATH = Path("models/churn_model.joblib")

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="allow")

    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "Yes"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 85.0
    TotalCharges: float = 1020.0


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(customer: CustomerFeatures) -> dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=500, detail="Model file not found at models/churn_model.joblib")

    payload = customer.model_dump()
    payload.pop("customerID", None)
    payload.pop("Churn", None)

    df = pd.DataFrame([payload])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    try:
        prob = float(model.predict_proba(df)[0, 1])
        pred = int(prob >= 0.5)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Inference failed: {exc}") from exc

    return {
        "churn_prediction": pred,
        "churn_label": "Yes" if pred == 1 else "No",
        "churn_probability": round(prob, 4),
    }

