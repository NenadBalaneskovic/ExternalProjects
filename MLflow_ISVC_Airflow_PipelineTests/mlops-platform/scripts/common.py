import os
import sys
import time
import urllib.request

import mlflow

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "IrisModel")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "iris")
ALIAS = os.getenv("MODEL_ALIAS", "production")


def wait_for_mlflow(timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(f"{TRACKING_URI}/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    sys.exit(f"MLflow unter {TRACKING_URI} nicht erreichbar")


wait_for_mlflow()
mlflow.set_tracking_uri(TRACKING_URI)
