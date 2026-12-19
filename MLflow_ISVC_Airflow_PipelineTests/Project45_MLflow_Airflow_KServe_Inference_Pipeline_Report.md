# Project 45: MLflow-Airflow-ISVC-Pipeline (KServe-like)

The goal of this project is to automate the complete life cycle of a machine-learning model on a single laptop: training, experiment tracking, model registration, promotion and deployment of the model into a running inference service. Instead of executing these steps by hand in a notebook, an Apache Airflow DAG orchestrates them, MLflow records every run and versions every model, and a small FastAPI service loads whichever model version currently carries the `production` alias. The whole platform runs as three rootless Podman containers on Fedora Linux and is started with a single command.

The project revives an older attempt that never ran to completion. That earlier version had been developed on Windows with a Podman virtual machine, had accumulated port-proxy problems, and relied on components (`mlflow:latest`, deprecated registry stages, a shared artifact directory) that fail in subtle ways. The revitalized version described here has been executed end-to-end: the DAG `iris_mlops_end_to_end` completes with four green tasks in 17 seconds, a model version is registered and aliased, and the inference service answers `/health` and `/reload` correctly.

The name of the project contains "KServe". It is important to be precise about what that means in the current implementation: the inference tier is a lightweight FastAPI service that mimics the *contract* of a KServe predictor (health endpoint, predict endpoint, hot reload of the registered model) so that the same MLflow registry and the same Airflow logic can later drive a real KServe `InferenceService`. The migration itself is future work and is discussed thoroughly in Section VI.

# 🏛️ I. Motivation: Why Orchestrate the MLflow Life Cycle with Airflow

A trained model is only a small part of a productive machine-learning system. The surrounding tasks — data preparation, repeatable training, bookkeeping, versioning, deployment and monitoring — dominate the engineering effort (Sculley et al., 2015). Doing them manually produces three recurring problems:

* **No reproducibility.** Without recorded parameters, metrics and artifacts, a result cannot be traced back to the run that created it.
* **No controlled promotion.** Without a registry, "which model is in production?" is answered by a file name or by memory.
* **No automatic deployment.** A retrained model that never reaches the serving process has no effect.

We address each of them with one dedicated component and tie the components together with an orchestrator:

| Concern | Component | Role in this project |
|---|---|---|
| Orchestration, scheduling, retries | Apache Airflow 2.9.3 | Runs the four-task DAG daily or on demand |
| Experiment tracking & model registry | MLflow 2.17.2 | Stores runs, metrics, artifacts, model versions and aliases |
| Inference | FastAPI + MLflow pyfunc | Serves `models:/IrisModel@production` and reloads it on request |
| Runtime | Podman + podman-compose on Fedora | Three containers on one native Linux network |

## 🧠 The Core Subsystem: A Four-Stage Promotion Loop

Every execution of the DAG performs the same loop:

### A. Training and Tracking

A RandomForest classifier is trained on the Iris data set. Parameters (`n_estimators`, `max_depth`), the test accuracy and the serialized model are logged to the MLflow tracking server. The ID of the run is handed to the next task.

### B. Registration

The model artifact of that run is registered under the name `IrisModel`. MLflow assigns the next version number automatically, so every DAG run produces an immutable, traceable model version.

### C. Gated Promotion

The new version only receives the alias `production` if its accuracy is **at least as good** as the accuracy of the version currently holding that alias (or if no production version exists yet). Otherwise the previous version stays in production and the decision is written to the task log.

### D. Deployment by Reload

The last task calls `POST /reload` on the inference service, which resolves the alias again, downloads the new artifact through the MLflow artifact proxy and swaps the model in memory without restarting the container.

## 💻 Data Flow at a Glance

```text
[ Airflow DAG: iris_mlops_end_to_end ]
        │
        ▼
 train_model ──(run_id via XCom)──> register_model ──(version via XCom)──> promote_model ──> reload_model_server
     │                                   │                                    │                     │
     ▼                                   ▼                                    ▼                     ▼
 MLflow Tracking  ───────────────>  MLflow Registry  ───────────────>  alias "production"   FastAPI /reload
 (params, metrics, model)           IrisModel v<N>                      (if accuracy ≥ current)  loads models:/IrisModel@production
```

## 🚀 Technical Implementation Roadmap

* **Phase 1: Platform.** Build three container images (MLflow server, model server, Airflow) and connect them through `podman-compose`.
* **Phase 2: Pipeline.** Implement the DAG and the four task scripts; pass data between tasks via XCom.
* **Phase 3: Verification.** Execute the DAG, inspect Airflow and MLflow, and test the inference endpoints.

---

# II. Project Structure

## 1. Architecture Overview

```text
                         Browser / curl
        ┌──────────────────┬──────────────────┬──────────────────┐
        ▼                  ▼                  ▼
   :8080 Airflow      :5000 MLflow       :9000 Model Server
 (webserver+scheduler) (tracking+registry) (FastAPI, /predict)
        │                  ▲                  │
        │   HTTP (tracking, artifact proxy)   │
        └──────────────────┴──────────────────┘
                  Podman network (DNS names:
                  mlflow, model-server, airflow)
```

Inside the Podman network the containers address each other by service name (`http://mlflow:5000`, `http://model-server:9000`). Only the three ports above are published to the host.

## 2. Directory Layout

```text
mlops-platform/
├── docker-compose.yml          # three services + three named volumes
├── Makefile                    # make up | down | logs | ps | trigger | test | clean
├── smoke_test.sh               # health check and two test predictions
├── README.md
│
├── dags/
│   └── iris_mlops_dag.py       # DAG: train -> register -> promote -> reload
│
├── scripts/                    # executed by the DAG inside the Airflow container
│   ├── common.py               # tracking URI, model name, experiment, alias
│   ├── train_model.py          # trains and logs; prints run_id as last line
│   ├── register_model.py       # registers the run's model; prints version
│   ├── promote_model.py        # sets alias "production" if not worse
│   └── reload_server.py        # POST /reload with retries
│
├── airflow/Dockerfile          # Airflow 2.9.3 (Python 3.11) + isolated ML venv
├── mlflow_server/Dockerfile    # MLflow 2.17.2 server with artifact proxy
└── model_server/
    ├── Dockerfile
    └── model_server.py         # FastAPI: /health, /predict, /reload
```

## 3. Design Decisions that Make the Pipeline Run

The earlier attempt failed in ways that are easy to reproduce but hard to diagnose. The following decisions address those failure modes directly.

| Problem in the earlier design | Decision in this version | Reason |
|---|---|---|
| MLflow wrote artifacts to a path (`/mlflow/mlruns`) that only existed inside the MLflow container; Airflow tried to write the same path locally | `--serve-artifacts` with `--artifacts-destination` | Clients upload and download artifacts over HTTP through the tracking server (`mlflow-artifacts:/` URIs); no shared file system is needed |
| `mlflow` and `scikit-learn` installed next to Airflow can clash with Airflow's own pinned dependencies | A separate virtual environment (`/home/airflow/mlenv`) inside the Airflow image; tasks use `BashOperator` | ML code and Airflow never share a dependency set |
| Model registry *stages* (`Staging`/`Production`) | Model *aliases* (`production`) | Stages are deprecated in MLflow 2.x and removed in MLflow 3; aliases are the supported mechanism |
| Selecting "the latest run" with `search_runs` | `run_id` and `version` are passed via XCom (last stdout line of each script) | Deterministic and free of race conditions between concurrent runs |
| `mlflow:latest` and unpinned `pip install` | Exact version pins for MLflow, scikit-learn, NumPy, pandas, SQLAlchemy | pip silently resolves newer releases that may be incompatible (see Section V.3) |
| Model server crashed when no model existed | Server starts without a model and reports state in `/health`; `/predict` answers `503` | The service is deployable *before* the first training run |
| Windows host with a Podman VM and port proxy | Native rootless Podman on Fedora | Real Linux networking, all published ports work simultaneously |
| SELinux denials on bind mounts | `:Z` relabel flag on bind mounts, named volumes for state | Works with SELinux enforcing, no `setsebool` changes necessary |

---

# III. 🎨 Interfaces, Observability, and Operations

## 1. Airflow: Orchestration View

Airflow exposes the pipeline in several complementary views:

* **DAG list** — the DAG `iris_mlops_end_to_end` with its schedule (`@daily`), tags and run history.
* **Grid and Graph** — one column per run, one row per task; failed attempts are red, retries orange, the successful run green.
* **Gantt** — timing of the four tasks and the delay between them.
* **Audit Log** — a timestamped record of every task state transition.
* **Cluster Activity** — health of the metadata database and scheduler, plus aggregate run and task states.

## 2. MLflow: Tracking and Registry View

* **Experiments** — experiment `iris` with one row per run; the *Models* column links to the registered version.
* **Run page** — parameters, metrics, source script, run ID and the registered model reference.
* **Artifacts** — the serialized model (`MLmodel`, `model.pkl`, `conda.yaml`, `python_env.yaml`, `requirements.txt`) under the proxied path `mlflow-artifacts:/…`.
* **Models** — registered model `IrisModel` with the alias badge `@ production`.

## 3. Inference Service: API View

The model server publishes interactive OpenAPI documentation at `/docs`. Three endpoints exist:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Reports `status`, `model_loaded`, the loaded `version` and the last `error` |
| `/reload` | POST | Resolves `models:/IrisModel@production` again and swaps the in-memory model |
| `/predict` | POST | Body `{"data": [[sepal_l, sepal_w, petal_l, petal_w], …]}`; returns the model version and integer class predictions |

## 4. Command-Line Operations

```text
make up        # build images and start all services in the background
make ps        # show running containers
make trigger   # trigger the DAG from the command line
make test      # run smoke_test.sh (health + two predictions)
make logs      # follow logs of all services
make down      # stop services (data volumes are kept)
make clean     # stop services and delete all volumes
```

---

# IV. Implementation

## 🚀 Part 1/5: Container Platform

### 1. Compose File

The three services share one default network. State lives in named volumes, so `make down` keeps experiments, registry and Airflow history, while `make clean` resets everything.

```yaml
# docker-compose.yml
services:

  mlflow:
    build: ./mlflow_server
    ports:
      - "5000:5000"
    volumes:
      - mlflow_data:/mlflow
    restart: unless-stopped

  model-server:
    build: ./model_server
    environment:
      MLFLOW_TRACKING_URI: http://mlflow:5000
      MODEL_NAME: IrisModel
      MODEL_ALIAS: production
    ports:
      - "9000:9000"
    depends_on:
      - mlflow
    restart: unless-stopped

  airflow:
    build: ./airflow
    environment:
      MLFLOW_TRACKING_URI: http://mlflow:5000
      MODEL_SERVER_URL: http://model-server:9000
      AIRFLOW__CORE__EXECUTOR: SequentialExecutor
      AIRFLOW__CORE__LOAD_EXAMPLES: "False"
      AIRFLOW__DATABASE__SQL_ALCHEMY_CONN: sqlite:////opt/airflow/db/airflow.db
      AIRFLOW__WEBSERVER__SECRET_KEY: lokaler-dev-key-bitte-aendern
      AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION: "False"
      _AIRFLOW_ADMIN_USER: admin
      _AIRFLOW_ADMIN_PASSWORD: admin
    volumes:
      - ./dags:/opt/airflow/dags:ro,Z
      - ./scripts:/opt/airflow/scripts:ro,Z
      - airflow_db:/opt/airflow/db
      - airflow_logs:/opt/airflow/logs
    ports:
      - "8080:8080"
    depends_on:
      - mlflow
      - model-server
    command:
      - bash
      - -c
      - |
        airflow db migrate &&
        (airflow users create --username "$$_AIRFLOW_ADMIN_USER" --password "$$_AIRFLOW_ADMIN_PASSWORD" \
           --firstname Admin --lastname User --role Admin --email admin@example.com || true) &&
        airflow scheduler &
        exec airflow webserver --port 8080
    restart: unless-stopped

volumes:
  mlflow_data:
  airflow_db:
  airflow_logs:
```

### 2. MLflow Server Image

```dockerfile
# mlflow_server/Dockerfile
FROM python:3.11-slim
RUN pip install --no-cache-dir mlflow==2.17.2 numpy==1.26.4 sqlalchemy==2.0.36
WORKDIR /mlflow
EXPOSE 5000
# --serve-artifacts: clients upload artifacts over HTTP (no shared file system needed)
CMD ["mlflow", "server", \
     "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", \
     "--serve-artifacts"]
```

### 3. Airflow Image with an Isolated ML Environment

```dockerfile
# airflow/Dockerfile
FROM apache/airflow:2.9.3-python3.11

USER root
RUN mkdir -p /opt/airflow/db /opt/airflow/logs \
 && chown -R airflow:0 /opt/airflow/db /opt/airflow/logs
USER airflow

# Separate venv for ML code => no dependency conflicts with Airflow
RUN python -m venv /home/airflow/mlenv \
 && /home/airflow/mlenv/bin/pip install --no-cache-dir \
      mlflow==2.17.2 scikit-learn==1.5.2 numpy==1.26.4 pandas==2.2.3 sqlalchemy==2.0.36 requests
```

## 🌌 Part 2/5: The Airflow DAG

The DAG consists of four `BashOperator` tasks that call Python scripts in the ML virtual environment. Data flows between tasks through XCom: a `BashOperator` pushes the **last line written to stdout** as its return value, and downstream tasks pull it with a Jinja template.

```python
# dags/iris_mlops_dag.py
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PY = "/home/airflow/mlenv/bin/python"
SCRIPTS = "/opt/airflow/scripts"

default_args = {"retries": 2, "retry_delay": timedelta(seconds=20)}

with DAG(
    dag_id="iris_mlops_end_to_end",
    start_date=datetime(2024, 1, 1),
    schedule="@daily",
    catchup=False,
    default_args=default_args,
    tags=["mlops", "iris"],
) as dag:

    train = BashOperator(
        task_id="train_model",
        bash_command=f"{PY} {SCRIPTS}/train_model.py",
    )
    register = BashOperator(
        task_id="register_model",
        bash_command=f"{PY} {SCRIPTS}/register_model.py "
                     "{{ ti.xcom_pull(task_ids='train_model') }}",
    )
    promote = BashOperator(
        task_id="promote_model",
        bash_command=f"{PY} {SCRIPTS}/promote_model.py "
                     "{{ ti.xcom_pull(task_ids='register_model') }}",
    )
    reload_server = BashOperator(
        task_id="reload_model_server",
        bash_command=f"{PY} {SCRIPTS}/reload_server.py",
    )

    train >> register >> promote >> reload_server
```

Each task is retried twice with a 20-second delay. This is deliberately modest: it absorbs short outages of a dependency but does not hide a permanently broken service (compare the failure chronicle in Section V.3).

## 🛠️ Part 3/5: The Task Scripts

### 1. Shared Configuration (`scripts/common.py`)

```python
import os
import mlflow

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "IrisModel")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "iris")
ALIAS = os.getenv("MODEL_ALIAS", "production")

mlflow.set_tracking_uri(TRACKING_URI)
```

### 2. Training (`scripts/train_model.py`)

```python
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from common import EXPERIMENT


def main() -> None:
    mlflow.set_experiment(EXPERIMENT)
    iris = load_iris()
    X_tr, X_te, y_tr, y_te = train_test_split(
        iris.data, iris.target, test_size=0.2, stratify=iris.target
    )
    with mlflow.start_run() as run:
        params = {"n_estimators": 100, "max_depth": 5}
        model = RandomForestClassifier(**params).fit(X_tr, y_tr)
        acc = accuracy_score(y_te, model.predict(X_te))
        mlflow.log_params(params)
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, artifact_path="model")
        print(f"accuracy={acc:.4f}")
        print(run.info.run_id)  # LAST line -> XCom


if __name__ == "__main__":
    main()
```

### 3. Registration (`scripts/register_model.py`)

```python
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
    print(mv.version)  # LAST line -> XCom


if __name__ == "__main__":
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        sys.exit("Usage: register_model.py <run_id>")
    main(sys.argv[1].strip())
```

### 4. Gated Promotion (`scripts/promote_model.py`)

```python
import sys

from mlflow import MlflowClient

from common import ALIAS, MODEL_NAME


def accuracy_of(client: MlflowClient, version) -> float:
    return client.get_run(client.get_model_version(MODEL_NAME, version).run_id).data.metrics["accuracy"]


def main(version: str) -> None:
    client = MlflowClient()
    new_acc = accuracy_of(client, version)
    try:
        cur = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
        cur_acc = accuracy_of(client, cur.version)
    except Exception:  # no production alias yet
        cur, cur_acc = None, -1.0

    if new_acc >= cur_acc:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
        before = "-" if cur is None else f"v{cur.version} acc={cur_acc:.4f}"
        print(f"Promoted v{version} (acc={new_acc:.4f}, previously {before})")
    else:
        print(f"Keeping v{cur.version} (acc={cur_acc:.4f}) -- v{version} is worse ({new_acc:.4f})")


if __name__ == "__main__":
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        sys.exit("Usage: promote_model.py <version>")
    main(sys.argv[1].strip())
```

### 5. Deployment Trigger (`scripts/reload_server.py`)

```python
import os
import sys
import time

import requests

URL = os.getenv("MODEL_SERVER_URL", "http://localhost:9000")


def main() -> None:
    last = None
    for attempt in range(1, 6):
        try:
            r = requests.post(f"{URL}/reload", timeout=60)
            if r.ok:
                print(r.json())
                return
            last = f"HTTP {r.status_code}: {r.text}"
        except requests.RequestException as exc:
            last = str(exc)
        print(f"Attempt {attempt} failed: {last}")
        time.sleep(5)
    sys.exit(f"Reload finally failed: {last}")


if __name__ == "__main__":
    main()
```

## 🌐 Part 4/5: The Inference Service

The model server never crashes because of a missing model. At start-up and on every `/reload` it tries to resolve the `production` alias; the outcome is stored in a small state object that `/health` reports.

```dockerfile
# model_server/Dockerfile
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.115.4 "uvicorn[standard]==0.32.0" \
    mlflow==2.17.2 scikit-learn==1.5.2 numpy==1.26.4 pandas==2.2.3 sqlalchemy==2.0.36
COPY model_server.py .
EXPOSE 9000
CMD ["uvicorn", "model_server:app", "--host", "0.0.0.0", "--port", "9000"]
```

```python
# model_server/model_server.py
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
_state = {"model": None, "version": None, "error": "not loaded yet"}


def load_model() -> None:
    """Loads the current production model; records an error state instead of crashing."""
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
        raise HTTPException(status_code=503, detail=f"No model loaded: {_state['error']}")
    preds = model.predict(req.data)
    return {"model_version": version, "predictions": [int(p) for p in preds]}
```

## 🧪 Part 5/5: Makefile and Smoke Test

```makefile
COMPOSE ?= podman-compose
.PHONY: up down logs ps trigger test clean
up:
	$(COMPOSE) up -d --build
down:
	$(COMPOSE) down
logs:
	$(COMPOSE) logs -f --tail=100
ps:
	podman ps
trigger:
	podman exec $$(podman ps -qf name=airflow) airflow dags trigger iris_mlops_end_to_end
test:
	./smoke_test.sh
clean:
	$(COMPOSE) down -v
```

```bash
#!/usr/bin/env bash
# smoke_test.sh
set -e
curl -s http://localhost:9000/health; echo
curl -s -X POST http://localhost:9000/predict -H 'Content-Type: application/json' \
     -d '{"data": [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3]]}'; echo
```

---

# V. Running Instructions and Verification

## 1. Prerequisites

* Fedora Linux (tested with rootless Podman).
* `podman` and `podman-compose`:

```bash
sudo dnf install -y podman podman-compose
```

* Free host ports 5000 (MLflow), 8080 (Airflow) and 9000 (model server). A quick check:

```bash
ss -tlnp | grep -E '5000|8080|9000'
```

## 2. Start the Platform

```bash
cd mlops-platform
make up        # builds three images (several minutes the first time)
make ps        # all three containers should be "Up"
curl -s localhost:5000/health; echo     # expected: OK
```

| Service | URL | Login |
|---|---|---|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5000 | — |
| Model server | http://localhost:9000/docs | — |

## 3. Failure Chronicle: Why the First Attempts Failed

The first execution attempts of the DAG failed, and the way they failed is instructive because the visible symptom was far away from the root cause.

**Symptom.** The task `train_model` failed after retries with `ConnectionRefusedError: [Errno 111]` while calling `http://mlflow:5000/api/2.0/mlflow/experiments/get-by-name`. The name `mlflow` was resolved correctly, so Podman networking and DNS were healthy; nothing was listening on port 5000.

**Root cause.** `podman ps -a` showed the MLflow container in a permanent restart loop (`Up 1 second`). The container log contained:

```text
ImportError: cannot import name 'FallbackAsyncAdaptedQueuePool' from 'sqlalchemy.pool'
ERROR mlflow.cli: Error initializing backend store
```

MLflow 2.17.2 only constrains SQLAlchemy loosely; at image build time `pip` selected a SQLAlchemy release whose `sqlalchemy.pool` module is incompatible with this MLflow version. The server therefore aborted while initializing its SQLite backend store, long before it could bind to its port.

**Fix.** Pin `sqlalchemy==2.0.36` in all three images that install MLflow and rebuild without cache:

```bash
podman-compose down
podman-compose build --no-cache
podman-compose up -d
```

After the rebuild the log showed the Alembic migrations of the MLflow database followed by `Listening at: http://0.0.0.0:5000`, and the next DAG run succeeded.

**General lesson.** A `Connection refused` between two containers on a working network is almost always a *crashed or not-yet-ready server*, not a networking problem. The first diagnostic command should be `podman ps -a` followed by the logs of the server, not a change of the client.

## 4. Executing the Pipeline

1. Open http://localhost:8080 and log in with `admin` / `admin`.
2. Open the DAG `iris_mlops_end_to_end` (it is unpaused at creation).
3. Click *Trigger DAG*, or run `make trigger`.
4. Watch the Grid view until all four tasks are green.

![Figure 11: Airflow login page](Figures/fig11.png)

![Figure 12: DAG list with the unpaused DAG iris_mlops_end_to_end, its run history and the daily schedule](Figures/fig12.png)

![Figure 13: DAG run list: the successful manual run (17 s)](Figures/fig13.png)

### Observed Results

| Observation | Value |
|---|---|
| DAG run state | success |
| DAG run duration | 17 s (queued 19:21:48, ended 19:22:07 UTC) |
| Task durations | `train_model` 4 s; `register_model`, `promote_model`, `reload_model_server` 1 s each |
| Logged parameters | `n_estimators = 100`, `max_depth = 5` |
| Logged metric | `accuracy = 0.9333…` (28 of 30 test samples) |
| Registered model | `IrisModel`, version 1, alias `production` |
| Server state after reload | `model_loaded: true`, `version: "1"` |

![Figure 14: Grid and graph view: four tasks, all successful in the latest run, earlier failed attempts in red and orange](Figures/fig14.png)

![Figure 15: Run details: status, run ID, run type, duration, data interval](Figures/fig15.png)

![Figure 16: Gantt view: sequential execution of the four tasks](Figures/fig16.png)

![Figure 17: Audit log: running and success events per task](Figures/fig17.png)

![Figure 18: Task instance list: four successful BashOperator tasks with durations and job IDs](Figures/fig18.png)

## 5. Verifying MLflow

Open http://localhost:5000. The experiment `iris` contains the run created by Airflow (`Created by: airflow`), and the *Models* tab shows `IrisModel` with the alias `@ production` on version 1.

![Figure 2: MLflow experiment "iris" with the run and its registered model IrisModel v1](Figures/fig2.png)

![Figure 3: Run overview: status, run ID, source script train_model.py, parameters and the metric accuracy](Figures/fig3.png)

![Figure 4: Model metrics chart for accuracy (0.93)](Figures/fig4.png)

![Figure 5: Artifacts of the run: MLmodel, conda.yaml, model.pkl, python_env.yaml, requirements.txt under mlflow-artifacts:/](Figures/fig5.png)

![Figure 6: Registered Models: IrisModel, latest version 1, alias production](Figures/fig6.png)

![Figure 7: Model version page: source run, alias production, deprecated stage "None"](Figures/fig7.png)

## 6. Verifying the Inference Service

Open http://localhost:9000/docs and execute the endpoints, or use the smoke test:

```bash
make test
```

Typical responses after the first successful run:

```json
{"status": "ok", "model_loaded": true, "version": "1", "error": null}
{"status": "reloaded", "version": "1"}
```

![Figure 8: OpenAPI documentation of the Iris Model Server (/health, /reload, /predict)](Figures/fig8.png)

![Figure 9: Response of GET /health with model_loaded = true and version 1](Figures/fig9.png)

![Figure 10: Response of POST /reload: status "reloaded", version "1"](Figures/fig10.png)

For a direct prediction call:

```bash
curl -s -X POST http://localhost:9000/predict \
  -H 'Content-Type: application/json' \
  -d '{"data": [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3]]}'
```

## 7. Platform Health

The *Cluster Activity* page confirms that the metadata database and the scheduler are healthy. The Triggerer shows `UNKNOWN` because the container deliberately does not start one (no deferrable operators are used). The aggregated charts also preserve the failed early attempts, which is the expected audit trail of the debugging session described in V.3. The *Jobs* list shows two generations of scheduler and task jobs because the containers were rebuilt and recreated (different hostnames).

![Figure 19: Cluster Activity: healthy metadatabase and scheduler, DAG run and task instance statistics](Figures/fig19.png)

![Figure 1: Airflow job list: task jobs and scheduler jobs across the container rebuild](Figures/fig1.png)

## 8. Daily Operation and Troubleshooting

| Situation | Command / action |
|---|---|
| Show running containers | `make ps` or `podman ps -a` |
| Logs of one service | `podman logs --tail 60 $(podman ps -aqf name=mlflow)` |
| Follow all logs | `make logs` |
| Re-run the DAG | `make trigger` or *Trigger DAG* in the UI |
| Stop, keep data | `make down` |
| Full reset (deletes volumes) | `make clean` |
| Rebuild after changing a Dockerfile | `podman-compose build --no-cache && podman-compose up -d` |
| Airflow is not reachable right after start | Wait about one minute (database migration) |

---

# VI. Project Characterization and Future Work

## VI.1 From Vision to Implementation: An Honest Gap Analysis

| Dimension | Originally envisioned | Actually implemented | Why it changed |
|---|---|---|---|
| Inference tier | A KServe `InferenceService` on Kubernetes | A FastAPI service with a KServe-like contract (health, predict, reload) | A single-laptop deployment needs no cluster. The registry and orchestration logic are independent of the serving tier, which keeps the migration open |
| Runtime | Docker Compose, later a Podman VM on Windows | Rootless Podman with `podman-compose` on Fedora | Native Linux networking removed the VM and port-proxy layer that caused erratic behavior in the earlier attempt |
| Model life cycle | Registry *stages* (Staging → Production) | Registry *aliases* (`production`) with an accuracy gate | Stages are deprecated; the gate adds a minimal safeguard against promoting a worse model |
| Task execution | `PythonOperator` importing scripts into Airflow's interpreter | `BashOperator` calling scripts in an isolated virtual environment | Eliminates dependency conflicts between Airflow and the ML libraries |
| Artifact storage | Shared local directory `mlruns` | MLflow artifact proxy over HTTP | A path that exists in only one container is invisible to the others |
| Data | A static public toy data set | The same (Iris, 150 samples) | The project validates the *platform*, not the model |
| Monitoring | "Monitoring, retries and scheduling" via Airflow | Retries, scheduling and Airflow's views — **no** model or data monitoring | Operational monitoring exists; there is no drift or performance monitoring of the served model |

Stating this table plainly matters: a report that still describes capabilities the system does not have is a worse engineering artifact than one that documents a narrower, verified system.

## VI.2 Engineering Lessons Learned

**Pin everything that resolves transitively.** The decisive failure of the project was not a bug in the pipeline but a dependency resolved at build time. Direct version pins for MLflow alone were insufficient because the incompatible package (SQLAlchemy) was only a transitive dependency. Exact pins for the packages that interact with each other — or a constraints file — turn a non-reproducible image build into a reproducible one.

**Diagnose from the server side.** The error appeared in the client (`train_model`), but the cause was a crash-looping server. A refused connection on a working network is a statement about the *listener*.

**Keep the orchestrator and the workload apart.** Running ML code in its own virtual environment costs a few lines in the Dockerfile and removes an entire class of dependency conflicts with Airflow's own constraint set.

**Make every component deployable in an empty state.** The model server starts without a model and reports that fact. This decouples the start-up order from the first training run and makes `/health` a meaningful readiness signal.

**Pass data between tasks explicitly.** Using the run ID and model version from XCom instead of "the most recent run" keeps each DAG run internally consistent, even when two runs overlap.

## VI.3 Quantitative and Qualitative Characterization of the Current System

**Latency.** A complete DAG run takes about 17 seconds on the test machine: 4 s for training and logging, and roughly 1 s for each of the remaining three tasks. Scheduler latency between tasks (visible in the Gantt chart) is a noticeable share of the wall-clock time and is typical for Airflow's polling-based scheduling.

**Statistical meaning of the metric.** The accuracy of 0.9333 is computed on a 30-sample test split of a 150-sample data set. One misclassified sample changes the accuracy by 3.3 percentage points. The split is not seeded, so repeated runs produce different test sets and therefore different accuracies. The promotion gate compares two such noisy numbers; it demonstrates the *mechanism* of gated promotion but is not a statistically sound model-selection criterion.

**Operational limits.**

* Airflow uses SQLite and the `SequentialExecutor`. The Airflow UI itself warns that this combination is not for production; it allows exactly one task at a time.
* MLflow also uses SQLite and a local artifact directory in a single volume — adequate for one user, but without concurrency, backup or access control.
* Credentials (`admin` / `admin`) and the Flask secret key are development defaults stored in the compose file.
* None of the three services requires authentication, and the published ports are bound to all interfaces of the host.
* There is no automated test of the DAG or of the scripts beyond the manual smoke test.

**What the pipeline guarantees — and what not.** It guarantees that every deployed model version can be traced to a tracked run with known parameters and metric, that a worse model does not replace a better one, and that the serving process follows the registry without a restart. It does not guarantee that the model is *good* in an absolute sense, that the input data are valid, or that the served model keeps its quality over time.

## VI.4 Relationship to the Preceding Notebook

The starting point was a notebook, `DAG_pipeline.ipynb`, that contained the design discussion, an initial set of scripts, a Docker-Compose draft and a long debugging session on Windows with a Podman virtual machine. The architecture of that notebook — Airflow orchestrating MLflow and a FastAPI reload endpoint — has been kept. The execution layer has been redesigned: the container images, the artifact handling, the registry mechanism, the task execution model and the platform. The notebook's own assessment that its files were "consistent and functional" turned out to be too optimistic, which is a reminder that a review of source files cannot replace executing the system.

## VI.5 Future Work

1. **Real KServe deployment.** Replace the FastAPI service by a KServe `InferenceService` that loads the model from the MLflow artifact store (`storageUri`), and change the last DAG task from `POST /reload` to a rollout of a new revision. The registry and the promotion logic remain unchanged. A first end-to-end KServe script (cluster, S3-backed MLflow bucket, Istio ingress) already exists in a separate project.

2. **Production-grade metadata stores.** Replace SQLite by PostgreSQL for Airflow and MLflow, use `LocalExecutor` (or `CeleryExecutor`/`KubernetesExecutor`), and store artifacts in an S3-compatible object store such as MinIO.

3. **Statistically sound promotion.** Seed the split or use cross-validation, evaluate on a fixed held-out set that every candidate sees, and promote only if the improvement exceeds the estimated variance (for example, by a confidence interval or a paired test).

4. **Readiness handling.** Replace the start-order hint `depends_on` by explicit health checks and let the task scripts wait for the tracking server before the first call. This turns the failure described in V.3 from a retry-exhausting error into a short delay.

5. **Real data and data validation.** Add a `load_data` task with schema and range checks, versioned data (for example DVC or a dated snapshot in the artifact store) and a validation step that can stop the pipeline before training.

6. **Monitoring.** Export request counts, latency and prediction distributions from the model server (Prometheus) and add a drift check against the training distribution. Trigger the DAG not only by schedule but also by a monitoring alert.

7. **Safe rollout and rollback.** Add a canary stage (serve the new version for a share of requests), a post-deploy test that compares predictions on a reference set, and an automatic rollback by resetting the alias to the previous version.

8. **Security.** Remove default credentials, put the services behind an authenticating reverse proxy, bind published ports to `127.0.0.1` and manage secrets outside the compose file.

9. **Automated tests.** Unit tests for the scripts, a DAG import test (`DagBag`) and a CI job that builds the images, starts the stack and runs the smoke test.

10. **Optional AutoML step.** Extend the training task with a hyperparameter search (for example with FLAML), logging each trial as a nested MLflow run.

## VI.6 Summary Assessment

The project delivers a complete, executable MLOps loop on a laptop: an Airflow DAG trains a model, MLflow records and versions it, a metric-gated promotion sets the `production` alias, and an inference service reloads the promoted model — all started by one command and verified end-to-end. Measured against the original vision it is narrower: the serving tier is a KServe-style stand-in, the data set is a toy, the model selection criterion is statistically weak, and there is no model monitoring. Measured against its purpose — a reproducible, debuggable reference platform whose parts can be exchanged one by one for production-grade components — it is appropriately scoped. The most valuable outcome of the revitalization was methodological: the system started working only after the failure had been traced from a distant client-side symptom to a crash-looping server and a single unpinned transitive dependency.

---

# VII. References  

1. Books, Links, Articles

[1] Sculley, D. et al., "Hidden Technical Debt in Machine Learning Systems", Advances in Neural Information Processing Systems 28 (NeurIPS 2015).

[2] Kreuzberger, D., Kühl, N., & Hirschl, S., "Machine Learning Operations (MLOps): Overview, Definition, and Architecture", IEEE Access 11 (2023).

[3] Zaharia, M. et al., "Accelerating the Machine Learning Lifecycle with MLflow", IEEE Data Engineering Bulletin 41(4) (2018).

[4] Apache Software Foundation, "Apache Airflow Documentation" (version 2.9), https://airflow.apache.org/docs/.

[5] MLflow Project, "MLflow Documentation: Tracking Server, Model Registry and Artifact Proxy (--serve-artifacts)" (version 2.17), https://mlflow.org/docs/.

[6] KServe Project, "KServe Documentation: InferenceService and Model Serving", https://kserve.github.io/website/.

[7] Pedregosa, F. et al., "Scikit-learn: Machine Learning in Python", Journal of Machine Learning Research 12 (2011).

[8] Breiman, L., "Random Forests", Machine Learning 45 (2001).  

2. 
   * [![Jupyter Notebook | English](https://img.shields.io/badge/Jupyter%20Notebook-English-yellowblue?logoColor=blue&labelColor=yellow)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/5770f836d672d21dd430df0c04e72a20518bd54c/MLflow_ISVC_Airflow_PipelineTests/MLflow_KServerSimulation_ENG.ipynb)
   * [![MLflow_Airflow_ISVC_Tests_Report | English](https://img.shields.io/badge/MLflow_Airflow_ISVC_Report-English-yellowblue?logoColor=blue&labelColor=red)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/d5dcb20411a98e4fa4b055157351d916654d4756/MLflow_ISVC_Airflow_PipelineTests/Project45_MLflow_Airflow_KServe_Inference_Pipeline_Report.pdf)
