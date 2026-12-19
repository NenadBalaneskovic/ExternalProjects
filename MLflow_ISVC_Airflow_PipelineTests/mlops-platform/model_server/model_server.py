"""FastAPI-Modellserver: laedt das Modell mit Alias 'production' aus der MLflow Registry.
Startet auch dann, wenn noch kein Modell existiert (503 bei /predict)."""
import os
import threading
from typing import List

import mlflow
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "IrisModel")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")

mlflow.set_tracking_uri(TRACKING_URI)
app = FastAPI(title="Iris Model Server")

_lock = threading.Lock()
_state = {"model": None, "version": None, "error": "noch nicht geladen"}


def load_model() -> None:
    """Laedt das aktuelle Production-Modell; setzt Fehlerstatus statt zu crashen."""
    try:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
        with _lock:
            _state.update(model=model, version=mv.version, error=None)
    except Exception as exc:  # noqa: BLE001
        with _lock:
            _state.update(model=None, version=None, error=str(exc))


class PredictRequest(BaseModel):
    data: List[List[float]]


@app.on_event("startup")
def _startup() -> None:
    load_model()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _state["model"] is not None,
            "version": _state["version"], "error": _state["error"]}


@app.post("/reload")
def reload_model():
    load_model()
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail=_state["error"])
    return {"status": "reloaded", "version": _state["version"]}


@app.post("/predict")
def predict(req: PredictRequest):
    with _lock:
        model, version = _state["model"], _state["version"]
    if model is None:
        raise HTTPException(status_code=503, detail=f"Kein Modell geladen: {_state['error']}")
    preds = model.predict(req.data)
    return {"model_version": version, "predictions": [int(p) for p in preds]}
