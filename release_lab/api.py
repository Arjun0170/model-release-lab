"""Read a promoted model at startup and serve predictions."""
from contextlib import asynccontextmanager
import os
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .data import FEATURES


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    app.state.bundle = joblib.load(path) if path.is_file() else None
    yield


app = FastAPI(title="Model Release Lab", version="0.1.0", lifespan=lifespan)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    features: list[float] = Field(min_length=len(FEATURES), max_length=len(FEATURES))


def bundle():
    if app.state.bundle is None:
        raise HTTPException(status_code=503, detail="No promoted model loaded")
    return app.state.bundle


@app.get("/health")
def health():
    bundle()
    return {"status": "ready"}


@app.get("/metadata")
def metadata():
    return bundle()["metadata"]


@app.post("/predict")
def predict(request: PredictionRequest):
    model = bundle()["model"]
    probability = float(model.predict_proba([request.features])[0, 1])
    return {"prediction": int(probability >= 0.5), "probability": probability}
