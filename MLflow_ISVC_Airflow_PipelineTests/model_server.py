from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import mlflow
from mlflow import pyfunc

# Tracking-URI setzen (wichtig!)
mlflow.set_tracking_uri("http://127.0.0.1:5000")

app = FastAPI()

# Modell aus MLflow Registry laden
model = pyfunc.load_model("models:/IrisModel/1")

# Root-Route für Browser-Zugriff
@app.get("/")
def root():
    return {"message": "Model server is running"}

class Input(BaseModel):
    data: list

@app.post("/predict")
def predict(input: Input):
    arr = np.array(input.data)
    preds = model.predict(arr)
    return {"predictions": preds.tolist()}

print("Server-Datei model_server.py erzeugt.")
