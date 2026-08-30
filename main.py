import pandas as pd
import numpy as np
import io
import joblib
from fastapi import FastAPI, HTTPException, Depends, File, UploadFile
from functools import lru_cache
from pydantic import BaseModel, Field
from schemas import PredictionInput, PredictionOutput

app = FastAPI(
    title="Loan Approval System API",
    description="This API allows users to submit loan applications and receive predictions on whether their loan will be approved or rejected based on various financial and personal factors.",
    version="1.0.0"
)

MODEL_VERSION = "v1.0"
@lru_cache()
def get_model():
    try:
        return joblib.load("loan_model.joblib")
    except FileNotFoundError:
        raise RuntimeError("loan_model.joblib not found — train the model first")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput, model = Depends(get_model)):

    total_assets = (data.residential_assets_value + data.commercial_assets_value + data.luxury_assets_value + data.bank_asset_value)
    income_to_loan_ratio = (data.income_annum / data.loan_amount)

    features = np.array([[
        data.no_of_dependents, 
        data.education,
        data.self_employed,
        data.income_annum,
        data.loan_amount,
        data.loan_term,
        data.cibil_score,
        data.residential_assets_value,
        data.commercial_assets_value,
        data.luxury_assets_value,
        data.bank_asset_value,
        total_assets,
        income_to_loan_ratio 
        ]])

    try:
        prediction = model.predict(features)[0]
    except Exception as e:
        raise HTTPException(status_code = 500, detail=f"Inference failed: {str(e)}")
        prediction = int(prediction),
        model_version = MODEL_VERSION

    return PredictionOutput(
        prediction = int(prediction)
        model_version = MODEL_VERSION
    )

async def upload_csv(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed : {str(e)}")

    return {"filename": file.filename, "rows": len(df), "columns":list(df.columns)}