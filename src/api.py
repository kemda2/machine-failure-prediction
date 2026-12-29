from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from train import MODEL_PATH, prepare_features


class MachineReading(BaseModel):
    """One machine reading. Out-of-range values are rejected."""

    type: Literal["L", "M", "H"] = Field(examples=["L"])
    air_temperature: float = Field(ge=250, le=350, description="Kelvin", examples=[300.0])
    process_temperature: float = Field(ge=250, le=400, description="Kelvin", examples=[310.0])
    rotational_speed: float = Field(ge=0, le=5000, description="rpm", examples=[1400])
    torque: float = Field(ge=0, le=150, description="Nm", examples=[55.0])
    tool_wear: float = Field(ge=0, le=500, description="Minutes", examples=[210])


class Prediction(BaseModel):
    failure_probability: float


@asynccontextmanager
async def lifespan(app):
    """Load the model once, when the service starts."""
    if not MODEL_PATH.exists():
        raise RuntimeError(f"{MODEL_PATH} not found. Run 'python src/train.py' first.")
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="Machine Failure Prediction API", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    """Send visitors to the interactive documentation."""
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(reading: MachineReading) -> Prediction:
    X = prepare_features(pd.DataFrame([reading.model_dump()]))
    probability = app.state.model.predict_proba(X)[0, 1]
    return Prediction(failure_probability=round(float(probability), 4))