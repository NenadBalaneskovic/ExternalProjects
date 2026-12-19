"""Registriert das Modell eines Runs. Letzte stdout-Zeile = Versionsnummer."""
import sys
import time

import mlflow
from mlflow import MlflowClient

from common import MODEL_NAME


def main(run_id: str) -> None:
    mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    client = MlflowClient()
    for _ in range(30):
        if client.get_model_version(MODEL_NAME, mv.version).status == "READY":
            break
        time.sleep(1)
    print(mv.version)


if __name__ == "__main__":
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        sys.exit("Usage: register_model.py <run_id>")
    main(sys.argv[1].strip())
