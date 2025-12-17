import json
import joblib
import pandas as pd
from fastapi import FastAPI
from pathlib import Path

app = FastAPI(title="GOT House Classifier")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = "model.joblib"
FEATURES_PATH = "feature_columns.json"

model = joblib.load(MODEL_PATH)

with open(FEATURES_PATH, "r", encoding="utf-8") as f:
    FEATURE_COLUMNS = json.load(f)["columns"]


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: dict):
    df = pd.DataFrame([payload])

    df = pd.get_dummies(df, dummy_na=True)
    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    pred = model.predict(df)[0]
    return {"prediction": pred}
