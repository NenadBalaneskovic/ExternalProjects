
# Project 43: Tests of EvidentlyAI's Data Drift Detection

---

We intend to validate automated data drift monitoring using **EvidentlyAI** (`0.7.23`) orchestrated via **Apache Airflow** (`2.10.2`) inside a local **Podman** container stack on Windows 11 before deploying the pipeline to air-gapped target server environments. Rather than keeping drift computations locked inside ad-hoc Jupyter notebook cells, we decouple the statistical evaluation engine (`drift_job.py`) from both the interactive experimentation layer (`EvidentlAI_Tests.ipynb`) and the scheduled orchestration layer (`dags/drift_dag.py`). The pipeline ingests a benchmark tabular dataset (`sklearn.datasets.fetch_california_housing`), computes multi-metric distributional shifts across 8 numerical features, and exports a standardized GitHub-Flavored Markdown report (`outputs/drift_report.md`).

This proof-of-concept (PoC) resolves a critical MLOps engineering challenge: verifying dependency compatibility (`pandas < 3` vs. `evidently 0.7.x`), container bind-mount path resolution across Windows/WSL2, and Airflow DAG scanning hygiene (`.airflowignore` checkpoint filtering) in an isolated local sandbox prior to production rollout. Below, we present the architectural rationale, mathematical formulations, containerized infrastructure setup, operational runbook, and an honest post-mortem of engineering lessons learned.

# 🏛️ I. Motivation: Why Decoupled Drift Orchestration Makes Sense

In production machine learning systems, silent model degradation frequently stems from covariate shift—changes in the statistical distribution of incoming inference features relative to the training baseline. Building an automated drift detection pipeline requires separating three distinct operational concerns:

* **Shared Statistical Core (`drift_job.py`):** Centralizes dataset loading, schema definition, Evidently `Report` execution, and Markdown serialization in a single importable module. Both interactive notebook cells and headless Airflow workers invoke the exact same function (`run_drift_job`), eliminating code drift between exploration and production.


* **Interactive Sandbox (`EvidentlAI_Tests.ipynb`):** Provides immediate visual inspection of raw metric dictionaries (`119` total metrics across 8 features), threshold calibration, and CLI/subprocess DAG verification without waiting for scheduler polling cycles.


* **Containerized Orchestration (`dags/drift_dag.py` + Podman):** Mirrors the target Linux server topology (used within numerous air-gapped environments) on a Windows 11 host without polluting the local Conda environment (`py312`) with Linux-native Airflow daemons.



## 🧠 The Core Subsystem: Multi-Method Drift Matrix & Container Pipeline

We enforce a dual-stage diagnostic and orchestration flow across our local PoC stack:

### A. Statistical Drift Evaluation Layer (EvidentlyAI v0.7.23)

Rather than relying on a single hypothesis test—which can become overly sensitive on large sample sizes—we evaluate each feature across complementary statistical distance and divergence metrics:

* **Normed Wasserstein Distance (Earth Mover's Distance):** Measures geometric transport cost between reference and current distributions (default threshold: `0.10`).


* **Population Stability Index (PSI):** Quantifies binned distributional shift severity (`PSI < 0.1` stable, `0.1–0.25` moderate, `> 0.25` severe).


* **Jensen-Shannon Divergence (JSD):** Provides a symmetric, bounded ($[0, \ln 2]$) information-theoretic measure of distribution overlap.


* **Kolmogorov-Smirnov (KS) Two-Sample Test:** Evaluates maximum empirical cumulative distribution function (ECDF) distance ($p < 0.05$ rejection criterion).



### B. Containerized Execution & Telemetry Flow

```text
[ California Housing Dataset ] ──> [ drift_job.py (Evidently 0.7.23) ] ──> [ Multi-Metric Evaluation ]
                                              ▲                                        │
                                              │ (PythonOperator)                       ▼
[ Podman Compose Stack ] ──────> [ Airflow Scheduler & Webserver ]       [ outputs/drift_report.md ]
  (Postgres 16 + Airflow 2.10.2)        (localhost:8080)                  (Host-Mounted Markdown)

```

```mermaid
flowchart LR
    A[Reference & Current Datasets<br/>California Housing] --> B[drift_job.py<br/>EvidentlyAI 0.7.23]
    C[Jupyter Notebook<br/>EvidentlAI_Tests.ipynb] -->|Direct Import| B
    D[Airflow DAG<br/>evidentlyAI_data_drift_poc] -->|PythonOperator| B
    B --> E{Drift Thresholds<br/>Wasserstein / PSI / JS / KS}
    E -->|6/8 Columns Drifted| F[outputs/drift_report.md<br/>Bind-Mounted to Host]
    D <--> G[(PostgreSQL 16<br/>Metadata DB)]

```

---

# II. Project Structure & System Architecture

## 1. System Vision & Architectural Rationale

Our objective is to establish a reproducible, container-isolated MLOps drift pipeline on Windows 11 using **Podman** and `podman-compose`. By bind-mounting the host project folder (`D:\EvidentlyAI_Tests\drift-poc`) into `/opt/project` across both the Airflow scheduler and webserver containers, any Markdown report generated inside the Linux container is immediately persisted and readable on the Windows host filesystem.

```text
   [ Windows 11 Host: D:\EvidentlyAI_Tests\drift-poc ]
                         │
               (WSL2 Bind Mount: /opt/project)
                         ▼
   +---------------------------------------------------+
   |            PODMAN COMPOSE NETWORK                 |
   |                                                   |
   |  +------------------+      +-------------------+  |
   |  |  postgres:16     |<────>|  airflow-init     |  |
   |  |  (Metadata DB)   |      |  (DB Migrate)     |  |
   |  +------------------+      +-------------------+  |
   |          ▲                           │            |
   |          │                           ▼            |
   |  +------------------+      +-------------------+  |
   |  | airflow-webserver|      | airflow-scheduler |  |
   |  | (UI :8080)       |      | (LocalExecutor)   |  |
   |  +------------------+      +-------------------+  |
   |                                      │            |
   |                                      ▼            |
   |                       [ run_evidently_drift_report ]
   |                                      │            |
   |                                      ▼            |
   |                       [ /opt/project/outputs/     |
   |                         drift_report.md ]         |
   +---------------------------------------------------+

```

## 2. Production Directory Topology

To prevent Airflow's DAG bag scanner from executing Jupyter autosave checkpoints as duplicate DAGs, we enforce strict folder isolation and explicit `.airflowignore` rules:

```text
D:\EvidentlyAI_Tests\
├── EvidentlAI_Tests.ipynb          # Interactive PoC notebook (Cell 1: Drift, Cell 2: Airflow CLI)
└── drift-poc/                      # Container-mounted project root (/opt/project)
    ├── requirements.txt            # Pinned dependencies (evidently>=0.7.0,<0.8.0; pandas<3)
    ├── drift_job.py                # Shared core logic: dataset split, Evidently Report, MD writer
    ├── dags/
    │   ├── .airflowignore          # Excludes .ipynb_checkpoints from Airflow DAG discovery
    │   └── drift_dag.py            # Airflow DAG definition (dag_id: evidentlyAI_data_drift_poc)
    ├── outputs/
    │   └── drift_report.md         # Generated multi-method drift report (host & container synced)
    └── podman/
        └── compose.yaml            # Multi-service Podman stack (Postgres + Airflow 2.10.2)

```

---

# III. Mathematical Formulation of EvidentlyAI Drift Metrics

To evaluate distributional divergence between a reference window $P$ ($n_{\text{ref}} = 8,965$ rows) and a current production window $Q$ ($n_{\text{cur}} = 11,675$ rows), `drift_job.py` computes four complementary statistical measures per numerical feature $X_k$:

### 1. Normed Wasserstein-1 Distance

For one-dimensional empirical cumulative distribution functions $F_P$ and $F_Q$, the Wasserstein-1 (Earth Mover's) distance normalized by the reference standard deviation $\sigma_P$ is defined as:

$$W_1^{\text{norm}}(P, Q) = \frac{1}{\sigma_P} \int_{-\infty}^{+\infty} \left\vert{} F_P(x) - F_Q(x) \right\vert{} \, dx$$

A feature is flagged as drifted when $W_1^{\text{norm}}(P, Q) > \tau_W$ (with default threshold $\tau_W = 0.10$).

### 2. Population Stability Index (PSI)

Partitioning the feature support into $B$ quantile bins with reference proportions $p_i$ and current proportions $q_i$:

$$\text{PSI}(P, Q) = \sum_{i=1}^{B} (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right)$$

### 3. Jensen-Shannon Divergence (JSD)

Using the mixture distribution $M = \frac{1}{2}(P + Q)$ and Kullback-Leibler divergence $D_{\text{KL}}$:

$$\text{JSD}(P \parallel Q) = \frac{1}{2} D_{\text{KL}}(P \parallel M) + \frac{1}{2} D_{\text{KL}}(Q \parallel M)$$

### 4. Two-Sample Kolmogorov-Smirnov (KS) Statistic

$$D_{n,m} = \sup_{x} \left\vert{} F_{P,n}(x) - F_{Q,m}(x) \right\vert{}$$

The global dataset drift share is aggregated via `DriftedColumnsCount(drift_share=0.5)`, flagging dataset-level drift whenever at least $50\%$ of monitored columns exceed their individual thresholds.

---

# IV. Implementation

## 1. Environment & Dependency Specification (`requirements.txt`)

To guarantee ABI compatibility between `evidently` (`0.7.23`) and `pandas` (avoiding the `pandas 3.x` `infer_dtype_from_object` import breakage), dependencies are strictly pinned:

```text
evidently>=0.7.0,<0.8.0
pandas>=2.0.0,<3.0.0
numpy>=1.24.0,<3.0.0
scipy>=1.10.0,<2.0.0
scikit-learn>=1.3.0,<2.0.0
ipykernel>=6.25.0

```

## 2. Podman Compose Infrastructure (`podman/compose.yaml`)

We deploy a four-container stack (`postgres:16-alpine` plus `airflow-init`, `airflow-scheduler`, and `airflow-webserver` built on `apache/airflow:2.10.2-python3.12`) using `LocalExecutor` and explicit long-syntax Windows bind 
mounts (`type: bind`):

```yaml
services:
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: airflow
      POSTGRES_PASSWORD: airflow
      POSTGRES_DB: airflow
    ports:
      - "5432:5432"
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U airflow"]
      interval: 5s
      timeout: 5s
      retries: 5

  airflow-init:
    image: apache/airflow:2.10.2-python3.12
    depends_on:
      postgres:
        condition: service_healthy
    environment:
      AIRFLOW__CORE__EXECUTOR: LocalExecutor
      AIRFLOW__DATABASE__SQL_ALCHEMY_CONN: postgresql+psycopg2://airflow:airflow@postgres/airflow
      AIRFLOW__CORE__LOAD_EXAMPLES: "false"
      _PIP_ADDITIONAL_REQUIREMENTS: "evidently scikit-learn scipy"
    command: >
      bash -c "
        airflow db migrate &&
        airflow users create --username admin --password admin --firstname Local --lastname Admin --role Admin --email admin@example.com || true
      "

  airflow-scheduler:
    image: apache/airflow:2.10.2-python3.12
    depends_on:
      airflow-init:
        condition: service_completed_successfully
    environment:
      AIRFLOW__CORE__EXECUTOR: LocalExecutor
      AIRFLOW__DATABASE__SQL_ALCHEMY_CONN: postgresql+psycopg2://airflow:airflow@postgres/airflow
      AIRFLOW__CORE__LOAD_EXAMPLES: "false"
      AIRFLOW__CORE__DAGS_FOLDER: /opt/project/dags
      _PIP_ADDITIONAL_REQUIREMENTS: "evidently scikit-learn scipy"
    volumes:
      - type: bind
        source: D:/EvidentlyAI_Tests/drift-poc
        target: /opt/project
    command: scheduler

  airflow-webserver:
    image: apache/airflow:2.10.2-python3.12
    depends_on:
      airflow-init:
        condition: service_completed_successfully
    environment:
      AIRFLOW__CORE__EXECUTOR: LocalExecutor
      AIRFLOW__DATABASE__SQL_ALCHEMY_CONN: postgresql+psycopg2://airflow:airflow@postgres/airflow
      AIRFLOW__CORE__LOAD_EXAMPLES: "false"
      AIRFLOW__CORE__DAGS_FOLDER: /opt/project/dags
      _PIP_ADDITIONAL_REQUIREMENTS: "evidently scikit-learn scipy"
    volumes:
      - type: bind
        source: D:/EvidentlyAI_Tests/drift-poc
        target: /opt/project
    ports:
      - "8080:8080"
    command: webserver

```

This YAML file defines a four-service Compose stack (`postgres`, `airflow-init`, `airflow-scheduler`, and `airflow-webserver`) designed to run **Apache Airflow 2.10.2 (Python 3.12)** with **EvidentlyAI** for a local proof-of-concept (`drift-poc`) on Windows 11 using Podman. Below is a thorough technical breakdown of how it works, its strengths for rapid local testing, and the operational risks and edge cases revealed by your logs and test runs.

---

### 1. Service Topology & Startup Dependency Graph

The stack orchestrates four containers connected over a shared Compose network, ordered strictly via `depends_on` conditions:

```text
[ postgres:16-alpine ] ──(healthcheck: pg_isready)──▶ [ airflow-init ]
                                                            │
                                           (service_completed_successfully)
                                                            │
                     ┌──────────────────────────────────────┴──────────────────────────────────────┐
                     ▼                                                                             ▼
        [ airflow-scheduler ]                                                         [ airflow-webserver ]
  (LocalExecutor, /opt/project/dags)                                           (UI on localhost:8080, /opt/project)
  (Bind mount: D:/EvidentlyAI_Tests/drift-poc)                                 (Bind mount: D:/EvidentlyAI_Tests/drift-poc)

```

* **`postgres` (`postgres:16-alpine`):** Acts as Airflow's metadata database (`airflow` user/password/database). Its `pg_isready -U airflow` healthcheck (`5s` interval, `5s` timeout, `5` retries) prevents `airflow-init` from running migrations before Postgres accepts connections.


* **`airflow-init` (`apache/airflow:2.10.2-python3.12`):** A one-shot initialization container that runs `airflow db migrate` and idempotently creates the `admin` user (`|| true` ensures re-runs do not fail if the user already exists). Once finished, it exits with code `0` (`Exited (0)`).


* **`airflow-scheduler` (`apache/airflow:2.10.2-python3.12`):** Runs the scheduler daemon configured with `LocalExecutor`. Under `LocalExecutor`, task instances execute as subprocesses inside the scheduler container itself rather than on separate Celery/Kubernetes workers—ideal for a lightweight single-machine PoC.


* **`airflow-webserver` (`apache/airflow:2.10.2-python3.12`):** Exposes the Airflow web UI on host port `8080` (`0.0.0.0:8080->8080/tcp`).

### 2. Configuration, Storage & Networking Choices

#### Environment & Executor Configuration

* **Stateless / Ephemeral Secrets:** Credentials (`airflow` / `airflow` and `admin` / `admin`) and the SQLAlchemy connection string (`postgresql+psycopg2://airflow:airflow@postgres/airflow`) are hardcoded in plaintext. That is acceptable for an isolated local PoC, but should be moved to a `.env` file / secret store before any shared or deployment within air-gapped environments.


* **`AIRFLOW__CORE__LOAD_EXAMPLES: "false"`:** Suppresses Airflow's built-in example DAGs, keeping the UI focused on `evidentlyAI_data_drift_poc`.


* **`AIRFLOW__CORE__DAGS_FOLDER: /opt/project/dags`:** Overrides the default `/opt/airflow/dags` directory on both `airflow-scheduler` and `airflow-webserver` so both daemons scan the mounted project's `dags/` folder directly.



#### Volume Mounts & Host-Container Synchronization

* **Explicit Bind Mounts (`type: bind`):** Both `airflow-scheduler` and `airflow-webserver` mount `D:/EvidentlyAI_Tests/drift-poc` to `/opt/project`. Using the long bind-mount syntax avoids drive-letter colon parsing ambiguity on Windows with Podman. Because `/opt/project` is mounted on both containers, DAG code edits, `.airflowignore` changes, and report writes to `/opt/project/outputs/drift_report.md` immediately reflect on `D:\EvidentlyAI_Tests\drift-poc\outputs\drift_report.md`.


* **Missing Named Volume for Postgres:** Notice that `postgres` does not declare a persistent `volumes:` entry in this YAML. Stopping/removing containers with `down` keeps the Podman network/state depending on flags, while `down -v` (or recreating without a named volume) will wipe Airflow metadata/run history.



#### Port Exposure

* **`8080:8080` on `airflow-webserver`:** Exposes the web UI on `http://localhost:8080`.


* **`5432:5432` on `postgres`:** Publishes PostgreSQL to the host machine. Unless external host tools need direct SQL access to the Airflow metadata DB, omitting host port mapping for `postgres` reduces local port conflicts and attack surface.

### 3. Critical Operational & Dependency Caveats

Several real-world behaviors from your session logs and notebook highlight important subtleties in how this YAML behaves:

1. **Dynamic `_PIP_ADDITIONAL_REQUIREMENTS` vs. Dependency Drift:**
All three Airflow services specify `_PIP_ADDITIONAL_REQUIREMENTS: "evidently scikit-learn scipy"` without version pins. At container startup, Airflow's entrypoint installs these packages at runtime, which slows container startup and can pull incompatible versions—as seen when `pandas 3.1.2` caused an `ImportError` with `evidently 0.7.23`, requiring a manual `python -m pip install --no-cache-dir --upgrade "evidently" "pandas<3" scikit-learn scipy` (and also triggered pip dependency-conflict warnings against `apache-airflow-providers-snowflake` and `apache-airflow-providers-google`).


* *Recommendation:* Pin exact compatible versions (e.g., `evidently==0.7.23`, `pandas==2.3.3`) or build a custom `Containerfile` / `Dockerfile` from `apache/airflow:2.10.2-python3.12` so dependencies are pre-baked and identical across images.




2. **`airflow-init` vs. Scheduler/Webserver Package Sync:**
In the YAML, `airflow-scheduler` and `airflow-webserver` depend on `airflow-init` completing (`service_completed_successfully`), and each container runs its own startup install logic. If you ever patch packages inside one running container via `podman exec`, you must keep the other running containers in sync or rebuild.


3. **Unpinned `postgres:16-alpine` Tag:**
Using `postgres:16-alpine` tracks the latest `16.x` Alpine patch at pull time. Pinning a specific patch/minor or digest is safer for long-term reproducibility across environments.
4. **DAG Discovery & `.airflowignore` Complementarity:**
While the YAML sets `AIRFLOW__CORE__DAGS_FOLDER: /opt/project/dags`, it does not by itself prevent Airflow from parsing `.ipynb_checkpoints` inside `/opt/project/dags`—which is why placing `.airflowignore` in `dags/` (and cleaning up checkpoint files) was essential to prevent `No module named 'drift_job'` errors when checkpoint DAGs ran from a nested path.


#### Summary Assessment

As a **local Windows 11 + Podman proof-of-concept**, this `compose.yaml` is clean, minimal, and effective: it wires up Postgres health gating, `LocalExecutor`, `localhost:8080` UI access, and two-way bind mounts between `D:/EvidentlyAI_Tests/drift-poc` and `/opt/project`. Its main weaknesses are **unpinned runtime package installation** (risking `pandas`/`evidently` version clashes), **hardcoded dev credentials**, and **host port exposure on Postgres**.

## 3. Pythonic Implementation (`dags/drift_job.py`)

````python
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import fetch_california_housing

from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift
from evidently.presets import DataDriftPreset, DataSummaryPreset


# Methoden, die zusätzlich vergleichend gerechnet werden sollen:
# (method_name, threshold, drift_direction)
# drift_direction: "gte" -> Drift bei score >= threshold (Distanzen/PSI)
#                 "lt"  -> Drift bei score < threshold  (p-Werte wie KS-Test)
COMPARISON_METHODS: list[tuple[str, float, str]] = [
    ("wasserstein", 0.10, "gte"),
    ("psi", 0.10, "gte"),
    ("jensenshannon", 0.10, "gte"),
    ("ks", 0.05, "lt"),
]


def load_demo_datasets() -> tuple[pd.DataFrame, pd.DataFrame, DataDefinition]:
    """Lädt den California-Housing-Datensatz und erzeugt Reference- sowie Current-Daten mit Drift."""
    housing = fetch_california_housing(as_frame=True)
    df: pd.DataFrame = housing.frame.copy()

    reference_df = df[df["Longitude"] <= -119.5].reset_index(drop=True)
    current_df = df[df["Longitude"] > -119.5].reset_index(drop=True)

    # Gezielter Drift auf MedInc zur Demonstration
    if "MedInc" in current_df.columns and not current_df.empty:
        current_df["MedInc"] = current_df["MedInc"] * 1.35 + 1.2

    feature_cols = [c for c in df.columns if c != "MedHouseVal"]
    schema = DataDefinition(numerical_columns=feature_cols)
    return reference_df, current_df, schema


def _is_drift_detected(
    score: float | None,
    threshold: float | None,
    direction: str,
) -> bool | None:
    if score is None or threshold is None:
        return None
    if direction == "lt":
        return score < threshold
    return score >= threshold


def _run_evidently_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    schema: DataDefinition,
) -> dict[str, Any]:
    """Führt DataDriftPreset + verschiedene ValueDrift-Methoden aus."""
    ref_dataset = Dataset.from_pandas(reference_df, data_definition=schema)
    cur_dataset = Dataset.from_pandas(current_df, data_definition=schema)

    metrics: list[Any] = [
        DataDriftPreset(),
        DataSummaryPreset(),
    ]

    for col in schema.numerical_columns or []:
        for method_name, thresh, _ in COMPARISON_METHODS:
            metrics.append(
                ValueDrift(
                    column=col,
                    method=method_name,
                    threshold=thresh,
                )
            )

    report = Report(metrics=metrics)
    result = report.run(cur_dataset, ref_dataset)

    if hasattr(result, "dict"):
        return result.dict()
    if hasattr(report, "as_dict"):
        return report.as_dict()
    raise RuntimeError("Kein Dict aus Evidently-Ergebnis erzeugbar.")


def _parse_all_metrics(
    result_dict: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extrahiert Dataset-Summary und alle einzelnen Drift-Einträge."""
    summary: dict[str, Any] = {
        "count": None,
        "share": None,
        "drift_share": None,
    }
    entries: list[dict[str, Any]] = []

    direction_map = {m_name: direction for m_name, _, direction in COMPARISON_METHODS}

    for m in result_dict.get("metrics", []):
        if not isinstance(m, dict):
            continue

        name = str(m.get("metric_name", ""))
        cfg = m.get("config") if isinstance(m.get("config"), dict) else {}
        val = m.get("value")

        if name.startswith("DriftedColumnsCount"):
            if isinstance(val, dict):
                summary["count"] = val.get("count")
                summary["share"] = val.get("share")
            summary["drift_share"] = cfg.get("drift_share")
            continue

        if name.startswith("ValueDrift"):
            col = cfg.get("column")
            if col is None:
                continue

            method_raw = str(cfg.get("method", "–"))
            thresh = float(cfg["threshold"]) if isinstance(cfg.get("threshold"), (int, float)) else None
            score = float(val) if isinstance(val, (int, float)) else None

            # Methodenschlüssel für Vergleichstabelle ableiten
            method_key = method_raw.lower()
            if "wasserstein" in method_key:
                short_method = "wasserstein"
            elif "psi" in method_key or "population stability" in method_key:
                short_method = "psi"
            elif "jensen" in method_key:
                short_method = "jensenshannon"
            elif "kolmogorov" in method_key or method_key == "ks":
                short_method = "ks"
            else:
                short_method = method_raw

            direction = direction_map.get(short_method, "gte")
            detected = _is_drift_detected(score, thresh, direction)

            entries.append(
                {
                    "feature": str(col),
                    "short_method": short_method,
                    "method_label": method_raw,
                    "drift_detected": detected,
                    "drift_label": (
                        "Ja" if detected is True else ("Nein" if detected is False else "–")
                    ),
                    "score": score,
                    "score_str": f"{score:.4f}" if score is not None else str(val),
                    "threshold": thresh,
                    "threshold_str": f"{thresh:.4f}" if thresh is not None else "–",
                    "rule": "< threshold" if direction == "lt" else ">= threshold",
                }
            )

    return summary, entries


def write_markdown_report(
    output_path: Path,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    result_dict: dict[str, Any],
) -> Path:
    """Schreibt einen Markdown-Report mit Methodenvergleich und Detail-Metriken."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    summary, entries = _parse_all_metrics(result_dict)

    share_txt = (
        f"{float(summary['share']):.2%}"
        if isinstance(summary.get("share"), (int, float))
        else "–"
    )
    count_txt = (
        f"{int(float(summary['count']))}"
        if isinstance(summary.get("count"), (int, float))
        else "–"
    )

    lines: list[str] = [
        "# Evidently Data Drift Report (Multi-Method PoC)",
        "",
        f"- **Erstellt (UTC):** {now_utc}",
        "- **Datensatz:** `sklearn.datasets.fetch_california_housing`",
        f"- **Reference Rows:** {len(reference_df)}",
        f"- **Current Rows:** {len(current_df)}",
        f"- **Preset DriftedColumnsCount:** {count_txt} ({share_txt})",
        f"- **Einzelne Drift-Berechnungen gesamt:** {len(entries)}",
        "",
        "## Angewandte Methoden & Schwellenwert-Logik",
        "",
        "| Methode | Typ / Kennzahl | Standard-Threshold | Drift-Bedingung |",
        "|---|---|---:|---|",
        "| `wasserstein` | Normierte Wasserstein-Distanz | `0.1000` | `score >= threshold` |",
        "| `psi` | Population Stability Index | `0.1000` | `score >= threshold` |",
        "| `jensenshannon` | Jensen-Shannon-Distanz | `0.1000` | `score >= threshold` |",
        "| `ks` | Kolmogorov–Smirnov-Test (p-Wert) | `0.0500` | `p_value < threshold` |",
        "",
        "## Vergleichstabelle pro Feature (Score / Drift)",
        "",
    ]

    # Features in Reihenfolge ihres ersten Auftretens sammeln
    features: list[str] = []
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for e in entries:
        if e["feature"] not in features:
            features.append(e["feature"])
        lookup[(e["feature"], e["short_method"])] = e

    method_cols = [m for m, _, _ in COMPARISON_METHODS]
    if features:
        header = "| Feature | " + " | ".join(f"`{m}`" for m in method_cols) + " |"
        align = "|---|" + "|".join("---:" for _ in method_cols) + "|"
        lines.extend([header, align])

        for feat in features:
            cells: list[str] = []
            for m in method_cols:
                item = lookup.get((feat, m))
                if item:
                    mark = "Ja" if item["drift_detected"] is True else (
                        "Nein" if item["drift_detected"] is False else "–"
                    )
                    cells.append(f"{item['score_str']} ({mark})")
                else:
                    cells.append("–")
            lines.append(f"| `{feat}` | " + " | ".join(cells) + " |")
    else:
        lines.append("_Keine Drift-Einträge gefunden._")

    lines.extend(
        [
            "",
            "## Detailtabelle aller Drift-Metriken",
            "",
            "| Feature | Methode (Evidently) | Drift | Score | Threshold | Regel |",
            "|---|---|---|---:|---:|---|",
        ]
    )

    for e in entries:
        lines.append(
            f"| `{e['feature']}` | {e['method_label']} | {e['drift_label']} | "
            f"{e['score_str']} | {e['threshold_str']} | {e['rule']} |"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_drift_job(output_file: str | Path = "outputs/drift_report.md") -> Path:
    ref_df, cur_df, schema = load_demo_datasets()
    res_dict = _run_evidently_drift(ref_df, cur_df, schema)
    return write_markdown_report(Path(output_file), ref_df, cur_df, res_dict)


if __name__ == "__main__":
    out = run_drift_job()
    print(f"Report geschrieben nach: {out.resolve()}")

````

This Python script (`drift_job.py`) is the **core data-drift engine** for the `drift-poc` project. It loads a benchmark dataset, constructs reference and current slices (including synthetic drift), executes EvidentlyAI (`0.7.x` style `DataDefinition`, `Dataset`, `Report`, and `ValueDrift` metrics), normalizes heterogeneous statistical outputs into a unified drift rule model, and serializes a Markdown report.

Below is a thorough technical breakdown of its design, data flow, statistical semantics, and edge cases.

### 1. End-to-End Execution Pipeline

The module is organized into five clean, single-responsibility stages orchestrated by `run_drift_job()` (and runnable standalone via `__main__`):

```text
[ load_demo_datasets() ]
  ├── fetch_california_housing(as_frame=True)
  ├── Split by Longitude (-119.5) -> reference_df / current_df
  ├── Inject synthetic drift on current_df["MedInc"] (* 1.35 + 1.2)
  └── Build DataDefinition(numerical_columns=feature_cols) [excl. MedHouseVal]
          │
          ▼
[ _run_evidently_drift() ]
  ├── Wrap in Evidently Dataset.from_pandas(..., data_definition=schema)
  ├── Combine DataDriftPreset() + DataSummaryPreset()
  ├── Append ValueDrift(column, method, threshold) for every col × COMPARISON_METHODS
  └── report.run(cur_dataset, ref_dataset) -> dict
          │
          ▼
[ _parse_all_metrics() ]
  ├── Extract DriftedColumnsCount summary (count, share, drift_share)
  ├── Parse ValueDrift entries & map Evidently method strings -> short keys
  └── Evaluate drift via _is_drift_detected(score, threshold, direction)
          │
          ▼
[ write_markdown_report() ]
  └── Render UTC timestamp, dataset metadata, threshold table, per-feature
      comparison matrix, and full metric detail table -> outputs/drift_report.md

```

### 2. Dataset Construction & Synthetic Drift Design

`load_demo_datasets()` builds a realistic geographic split from the California Housing dataset:

* **Spatial Split:** Rows with `Longitude <= -119.5` form `reference_df`, and `Longitude > -119.5` form `current_df`. Splitting by geography naturally induces real-world covariate shift across spatial and demographic features (`Latitude`, `Longitude`, `HouseAge`, etc.) rather than random noise.
* **Synthetic Drift Injection:** On `current_df["MedInc"]`, the script applies an affine transformation (`* 1.35 + 1.2`) when `current_df` is non-empty. This guarantees a strong, deterministic shift in median income so test runs reliably verify drift detection behavior.
* **Schema Definition:** Excludes `"MedHouseVal"` (the target column) from `numerical_columns` and passes the remaining columns into `DataDefinition(numerical_columns=feature_cols)`.

### 3. Multi-Method Drift Semantics & Threshold Direction

A key strength of this file is how it handles **asymmetric drift semantics** across statistical tests via `COMPARISON_METHODS` and `_is_drift_detected()`:

* `wasserstein` (`threshold = 0.10`, `direction = "gte"`): Drift is flagged when `score >= 0.10`.
* `psi` (`threshold = 0.10`, `direction = "gte"`): Drift is flagged when `score >= 0.10`.
* `jensenshannon` (`threshold = 0.10`, `direction = "gte"`): Drift is flagged when `score >= 0.10`.
* `ks` (`threshold = 0.05`, `direction = "lt"`): Because Kolmogorov–Smirnov here is evaluated against a p-value threshold (`0.05`), drift is flagged when `p_value < 0.05` (`"lt"`).

In `_parse_all_metrics()`, `method_raw` from Evidently's `config.method` is normalized via substring matching (`"wasserstein"`, `"psi"` / `"population stability"`, `"jensen"`, `"kolmogorov"` / `"ks"`) into canonical keys (`wasserstein`, `psi`, `jensenshannon`, `ks`). This decouples report formatting from minor naming variations in Evidently's metric config labels.

### 4. Markdown Report Generation

`write_markdown_report()` creates parent directories automatically (`mkdir(parents=True, exist_ok=True)`), stamps the run in UTC (`datetime.now(timezone.utc)`), and produces three structured sections:

1. **Header & Dataset Summary:** Reports row counts for reference and current sets, `DriftedColumnsCount` (`count` and percentage `share`), and total parsed drift entries.
2. **Methods & Threshold Logic Table:** Documents each method, metric type, threshold, and comparison rule (`>= threshold` vs. `< threshold`).
3. **Pivoted Feature × Method Comparison Table & Full Detail Table:** Preserves first-seen feature order and prints `score (Ja/Nein)` per method alongside a complete row-by-row dump of all parsed `ValueDrift` entries.

### 5. Edge Cases, Limitations & Potential Improvements

While clean and maintainable for a PoC, several subtle behaviors are worth noting:

1. **Duplicate / Overlapping Metrics in `Report(metrics=...)`:**
`DataDriftPreset()` and `DataSummaryPreset()` already include drift/summary metrics, and the loop appends `ValueDrift` for every `(col, method)` pair. That produces a rich set of metrics (and explains why `119` total metrics appear in raw output), though if `DataDriftPreset` already runs default drift tests on those columns, you may be computing overlapping drift evaluations per column.
2. **Input Argument Order in `report.run(cur_dataset, ref_dataset)`:**
Evidently expects `(current_data, reference_data)` as positional arguments to `report.run(...)`. Here `cur_dataset` is first and `ref_dataset` is second, which matches Evidently's signature—just be careful not to transpose them if refactoring.
3. **Pivoted Table Assumes One Entry per `(feature, short_method)`:**
`lookup[(e["feature"], e["short_method"])] = e` overwrites earlier entries if the same `(feature, short_method)` appears more than once (for instance, if a preset metric and a custom `ValueDrift` metric share the same `short_method` key). Using a list or explicitly filtering/labeling preset vs. custom metrics avoids silent overwrites.
4. **Hardcoded Demo Data & Output Path:**
`load_demo_datasets()` always fetches California Housing and applies a fixed `Longitude` split and `MedInc` transform, and `run_drift_job()` defaults to `"outputs/drift_report.md"`. For production or Airflow parameterization, accepting optional `reference_df`, `current_df`, `schema`, and `output_file` arguments (while keeping the current defaults for local PoC runs) makes the module much easier to reuse.
5. **Non-Empty Check on `reference_df` as Well:**
`load_demo_datasets()` checks `if "MedInc" in current_df.columns and not current_df.empty:`; adding a guard for empty DataFrames or `None` values in `score`/`threshold` keeps the pipeline resilient on edge-case slices.

#### Overall Assessment

This is a **well-structured, readable PoC module** that cleanly separates data/metric generation from Airflow scheduling and notebook exploration, handles `lt` vs. `gte` drift rules explicitly, and outputs a clear Markdown artifact. Its main areas for hardening are **avoiding duplicate metric keys in the lookup dictionary** and **parameterizing inputs/paths** when moving beyond a static demo dataset.


## 4. Airflow DAG Implementation (`drift-poc/drift_dag.py`)

The DAG resolves `PROJECT_ROOT` dynamically relative to `__file__`, injects `/opt/project` into `sys.path`, and delegates execution to `drift_job.run_drift_job`:

```python
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# Add drift-poc project root to sys.path so drift_job is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _execute_drift_job() -> str:
    from drift_job import run_drift_job

    output_file = PROJECT_ROOT / "outputs" / "drift_report.md"
    written_path = run_drift_job(output_file=output_file)
    return str(written_path.resolve())


with DAG(
    dag_id="evidentlyAI_data_drift_poc",
    description="Führt den exemplarischen Evidently Data-Drift-Job aus und schreibt den Markdown-Report.",
    start_date=datetime(2026, 12, 1),
    schedule=None,  # Triggered manually via Airflow UI, CLI, or notebook
    catchup=False,
    tags=["evidently", "drift", "poc", "metric_report"],
) as dag:
    run_drift_task = PythonOperator(
        task_id="run_evidently_drift_report",
        python_callable=_execute_drift_job,
    )

```

This DAG file (`dags/drift_dag.py`) is the **orchestration bridge** between Apache Airflow (`2.10.2`) and your standalone drift evaluation module (`drift_job.py`). It defines a single-task DAG (`evidentlyAI_data_drift_poc`) that delegates execution to a callable `_execute_drift_job()` via a `PythonOperator` and writes the resulting Markdown report to `outputs/drift_report.md`.

Below is a thorough technical breakdown of how the DAG is structured, why certain design choices work well, and what operational nuances and failure modes to watch for.

### 1. Execution Flow & Module-Level vs. Task-Level Imports

The file separates **DAG topology definition** (evaluated every time Airflow parses the DAG file) from **heavy runtime logic** (executed only when the task actually runs):

```text
[ DAG File Parse (Scheduler / Webserver) ]
  ├── Top-level imports: sys, datetime, Path, DAG, PythonOperator
  ├── Compute PROJECT_ROOT = Path(__file__).resolve().parent.parent
  ├── Insert PROJECT_ROOT into sys.path (if absent)
  └── Instantiate DAG("evidentlyAI_data_drift_poc") + PythonOperator
          │
          ▼  (Only when task runs)
[ Task Execution: _execute_drift_job() ]
  ├── Lazy import: from drift_job import run_drift_job
  ├── Resolve output_file = PROJECT_ROOT / "outputs" / "drift_report.md"
  ├── Call run_drift_job(output_file=output_file)
  └── Return str(written_path.resolve()) -> XCom ("return_value")

```

* **Lazy Import Inside `_execute_drift_job()`:** Importing `run_drift_job` *inside* the task callable rather than at the top of the file keeps DAG parsing fast and prevents top-level `pandas` / `evidently` / `scikit-learn` import overhead or errors from breaking the DAG bag scan.


* **XCom Return Value:** Returning `str(written_path.resolve())` automatically pushes the output path to XCom under `return_value`—matching what appears in the Airflow UI XCom tab (`/opt/project/outputs/drift_report.md`).

### 2. Path Resolution & Bind-Mount Behavior

* **`PROJECT_ROOT = Path(__file__).resolve().parent.parent`:** Assuming the file lives at `<project_root>/dags/drift_dag.py`, `.parent` is `<project_root>/dags` and `.parent.parent` is `<project_root>`.


* **Container vs. Host Paths:** In your Podman setup, `D:/EvidentlyAI_Tests/drift-poc` is mounted at `/opt/project`, so `PROJECT_ROOT` resolves to `/opt/project` inside the container, and `output_file` resolves to `/opt/project/outputs/drift_report.md` (which maps directly to `D:\EvidentlyAI_Tests\drift-poc\outputs\drift_report.md` on the host).


* **Why `.ipynb_checkpoints` Broke It Earlier:** When Jupyter created a checkpoint copy under `dags/.ipynb_checkpoints/drift_dag-checkpoint.py` and Airflow scanned it without `.airflowignore`, `.parent.parent` pointed one level deeper than expected and `drift_job` was not on `sys.path` from that location, causing `No module named 'drift_job'`. Keeping `.airflowignore` in `dags/` prevents this.

### 3. DAG Metadata, Scheduling & Task Configuration

* **`dag_id="evidentlyAI_data_drift_poc"`:** Clearly identifies the PoC DAG in the Airflow UI and logs. *(Note: camelCase `dag_id`s are valid in Airflow, though `snake_case` like `evidently_data_drift_poc` is often slightly more uniform across CLI scripts and notebooks.)*


* **`start_date=datetime(2026, 12, 1)` and `catchup=False`:** Sets a concrete anchor date and disables historical backfill runs when unpaused or scheduled.


* **`schedule=None`:** Configured for manual or external triggering (via Airflow UI, CLI, or notebook) rather than a cron/interval schedule.


* **`PythonOperator` (`task_id="run_evidently_drift_report"`):** Executes `_execute_drift_job` synchronously inside the executor worker (`LocalExecutor` in your Podman stack), completing in roughly 8 seconds for the California Housing PoC.

### 4. Edge Cases, Limitations & Potential Hardening

For a local PoC, this DAG is concise and reliable. When evolving it toward air-gapped environments or recurring runs, consider these points:

1. **Top-Level `sys.path.insert` Mutation:** Mutating `sys.path` at module import time affects the worker process globally for that parse/run cycle. It works cleanly here for a single project, though packaging `drift-poc` or configuring `PYTHONPATH` is cleaner in multi-project Airflow deployments.
2. **Overwrite Semantics on `outputs/drift_report.md`:** Every run writes to the exact same path (`PROJECT_ROOT / "outputs" / "drift_report.md"`), overwriting the previous report. If you want historical snapshots per execution, you can either archive timestamped/run-scoped copies or pass an `output_file` path derived from Airflow context (`{{ ds }}` / `run_id`).


3. **Timezone Awareness on `start_date`:** `datetime(2026, 12, 1)` is a naive `datetime` object; Airflow interprets naive `start_date`s using the configured default timezone (`UTC` unless changed). Using a timezone-aware `datetime` (e.g., `datetime(2026, 12, 1, tzinfo=timezone.utc)`) makes timezone intent explicit.
4. **Retry & Alerting Defaults:** No `default_args` (`retries`, `retry_delay`, `email_on_failure`) are defined on the `DAG`. Adding modest retries (e.g., `retries=1`) can help if a transient I/O or dataset fetch hiccup occurs in production.

#### Overall Assessment

This DAG file does **one job cleanly**: it bridges Airflow's task runner into `drift_job.run_drift_job()` using lazy imports and relative project-root resolution so the same core module can be tested interactively and run in Airflow. Its main follow-ups for air-gapped environments are **report versioning/parameterization** (if you need run-by-run history instead of overwriting a single file) and **standardizing `default_args` / timezone-aware dates**.

## 5. Notebook Verification & CLI Orchestration (`EvidentlAI_Tests.ipynb`)

Cell 1 validates the standalone `drift_job.py` execution and inspects the returned Evidently metric payload (`119` metrics total):

````python
import sys
from pathlib import Path
import evidently

poc_dir = Path.cwd() / "drift-poc"
if str(poc_dir) not in sys.path:
    sys.path.insert(0, str(poc_dir))

from drift_job import run_drift_job

print("Evidently-Version:", evidently.__version__)
report_path = run_drift_job(poc_dir / "outputs" / "drift_report.md")
print("Report erstellt:", report_path.resolve())
````

Output: 

````text
Evidently-Version: 0.7.23
Report erstellt: D:\EvidentlyAI_Tests\drift-poc\outputs\drift_report.md
````

```python
import sys
from pathlib import Path
import evidently

poc_dir = Path.cwd() / "drift-poc"
if str(poc_dir) not in sys.path:
    sys.path.insert(0, str(poc_dir))

from drift_job import run_drift_job, load_demo_datasets, _run_evidently_drift

print("Evidently-Version:", evidently.__version__)
report_path = run_drift_job(poc_dir / "outputs" / "drift_report.md")
print("Report erstellt:", report_path.resolve())

ref_df, cur_df, schema = load_demo_datasets()
res = _run_evidently_drift(ref_df, cur_df, schema)
print("Anzahl Metrics:", len(res.get("metrics", [])))

```

Output:

````text
Anzahl Metrics: 119
{'id': '15e89f895b482f9b84ba7274ed18a106', 'metric_name': 'DriftedColumnsCount(drift_share=0.5)', 'config': {'type': 'evidently:metric_v2:DriftedColumnsCount', 'drift_share': 0.5}, 'value': {'count': 6.0, 'share': 0.75}}
{'id': '7eaa5265e96215aaa7e0fe8846ff99a3', 'metric_name': 'ValueDrift(column=MedInc,method=Wasserstein distance (normed),threshold=0.1)', 'config': {'type': 'evidently:metric_v2:ValueDrift', 'column': 'MedInc', 'method': 'Wasserstein distance (normed)', 'threshold': 0.1}, 'value': 1.4416258161332036}
{'id': '91403d00460f634620b437d74f5f8a3e', 'metric_name': 'ValueDrift(column=HouseAge,method=Wasserstein distance (normed),threshold=0.1)', 'config': {'type': 'evidently:metric_v2:ValueDrift', 'column': 'HouseAge', 'method': 'Wasserstein distance (normed)', 'threshold': 0.1}, 'value': 0.13456114920452775}
{'id': '0562fe7ece5a18e762e22586cffed45e', 'metric_name': 'ValueDrift(column=AveRooms,method=Wasserstein distance (normed),threshold=0.1)', 'config': {'type': 'evidently:metric_v2:ValueDrift', 'column': 'AveRooms', 'method': 'Wasserstein distance (normed)', 'threshold': 0.1}, 'value': 0.12682564637812857}
{'id': '610a2febaeeb477edb10c63d0ac37ddd', 'metric_name': 'ValueDrift(column=AveBedrms,method=Wasserstein distance (normed),threshold=0.1)', 'config': {'type': 'evidently:metric_v2:ValueDrift', 'column': 'AveBedrms', 'method': 'Wasserstein distance (normed)', 'threshold': 0.1}, 'value': 0.043745020105970846}
{'id': '8fefa76036a9faf99b80a0c9eaaf771c', 'metric_name': 'ValueDrift(column=Population,method=Wasserstein distance (normed),threshold=0.1)', 'config': {'type': 'evidently:metric_v2:ValueDrift', 'column': 'Population', 'method': 'Wasserstein distance (normed)', 'threshold': 0.1}, 'value': 0.23205749856078903}
{'id': '3f180994f33c038052a6ff01d11cd0c3', 'metric_name': 'ValueDrift(column=AveOccup,method=Wasserstein distance (normed),threshold=0.1)', 'config': {'type': 'evidently:metric_v2:ValueDrift', 'column': 'AveOccup', 'method': 'Wasserstein distance (normed)', 'threshold': 0.1}, 'value': 0.0341526780953323}
{'id': 'f3856e932797adef285dc3aa6acb4818', 'metric_name': 'ValueDrift(column=Latitude,method=Wasserstein distance (normed),threshold=0.1)', 'config': {'type': 'evidently:metric_v2:ValueDrift', 'column': 'Latitude', 'method': 'Wasserstein distance (normed)', 'threshold': 0.1}, 'value': 3.396079531358911}
````

This snippet shows two notebook test cells executing the shared `drift_job.py` module locally against the California Housing dataset using **EvidentlyAI `0.7.23**`. The first cell verifies end-to-end report generation (`drift_report.md`), while the second cell inspects the raw dictionary returned by `_run_evidently_drift(...)`, confirming both the overall drift summary and the normed Wasserstein distances across individual numerical features.

### 1. Execution & Path Mechanics in the Notebook

Both code blocks follow the same initialization pattern to bridge the notebook (`EvidentlAI_Tests.ipynb`) and the subproject (`drift-poc`):

* **Dynamic `sys.path` Injection:** `poc_dir = Path.cwd() / "drift-poc"` is prepended to `sys.path` if not already present, allowing imports from `drift_job` even when the notebook runs from `D:\EvidentlyAI_Tests`.


* **End-to-End Report Generation (Block 1):** Calls `run_drift_job(poc_dir / "outputs" / "drift_report.md")`, which runs the full pipeline and writes the formatted Markdown artifact to `D:\EvidentlyAI_Tests\drift-poc\outputs\drift_report.md` under Evidently `0.7.23`.


* **Programmatic Metric Inspection (Block 2):** In addition to calling `run_drift_job(...)` again, it invokes `load_demo_datasets()` and `_run_evidently_drift(ref_df, cur_df, schema)` directly to inspect the raw result dictionary (`res`) rather than only reading the rendered Markdown file.

### 2. Why `Anzahl Metrics: 119` Is Returned

`len(res.get("metrics", []))` evaluates to **`119`** because a single `Report(metrics=[...])` run combines multiple metric layers across all 8 numerical features (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude` — excluding `MedHouseVal`):

* `DataDriftPreset()` expands into dataset-level drift indicators and per-column drift metrics/tests.
* `DataSummaryPreset()` expands into summary/statistical metrics across the dataset and columns.
* The explicit loop over `schema.numerical_columns` and `COMPARISON_METHODS` appends `ValueDrift(column=col, method=method_name, threshold=thresh)` for each column and comparison method.



Because Evidently v2-style metric definitions (`evidently:metric_v2:...`) expand presets into granular metric entries in `result["metrics"]`, the total list length (`119`) is much larger than the 8 top-level `ValueDrift` items printed in the snippet.

### 3. Interpreting the Printed Metric Outputs

The output displays `DriftedColumnsCount` followed by the first seven `ValueDrift` entries using `method=Wasserstein distance (normed)` and `threshold=0.1`:

| Metric / Feature | Reported Value | Threshold / Rule | Interpretation |
| --- | --- | --- | --- |
| **`DriftedColumnsCount(drift_share=0.5)`** | `count: 6.0`, `share: 0.75` | `drift_share = 0.5` | **6 out of 8 features (`75%`)** drifted—exceeding the `50%` dataset drift share criterion.|
| **`Latitude`** | `3.3961` | `>= 0.1` (normed Wasserstein) | **Strong drift:** The geographic split by `Longitude` (`<= -119.5` vs. `> -119.5`) strongly shifts latitude distributions as well.|
| **`MedInc`** | `1.4416` | `>= 0.1` (normed Wasserstein) | **Strong drift:** Reflects both the spatial split and the explicit synthetic shift (`* 1.35 + 1.2`) applied to `current_df["MedInc"]`.|
| **`Population`** | `0.2321` | `>= 0.1` (normed Wasserstein) | **Moderate drift:** Exceeds the `0.1` Wasserstein threshold by more than $2\times$.|
| **`HouseAge`** | `0.1346` | `>= 0.1` (normed Wasserstein) | **Mild-to-moderate drift:** Crosses the `0.1` threshold (`0.1346 > 0.1`).|
| **`AveRooms`** | `0.1268` | `>= 0.1` (normed Wasserstein) | **Mild-to-moderate drift:** Slightly above the `0.1` threshold (`0.1268 > 0.1`).|
| **`AveBedrms`** | `0.0437` | `>= 0.1` (normed Wasserstein) | **No drift (under this metric/threshold):** Well below `0.1`.|
| **`AveOccup`** | `0.0342` | `>= 0.1` (normed Wasserstein) | **No drift (under this metric/threshold):** Well below `0.1`.|

*(Note: The 8th numerical feature, `Longitude`, is not among the first 8 entries printed because `DriftedColumnsCount` occupies the first slot, followed by 7 `ValueDrift` entries—and `Longitude` itself has the strongest shift under the spatial split.)*

### 4. Key Takeaways & Caveats from This Output

* **Validation of Local Setup Before Airflow:** Seeing `Evidently-Version: 0.7.23`, `119` metrics, and `drift_report.md` generated locally confirms that the core statistical logic and Evidently API (`Dataset.from_pandas`, `DataDefinition`, `Report`, `ValueDrift`, `DriftedColumnsCount`) work as expected before containerizing with Podman and Airflow.


* **Metric & Threshold Sensitivity:** Whether a feature is flagged depends on both the statistical measure and the chosen threshold (`0.1` for normed Wasserstein here). Features near `0.1` (`HouseAge` at `0.1346`, `AveRooms` at `0.1268`) sit close to the boundary, whereas `Latitude` (`3.3961`) and `MedInc` (`1.4416`) show unmistakable shift.


* **Redundant Work in Cell 2:** Cell 2 calls `run_drift_job(...)` (which already loads data, runs the report, and writes the `.md` file) and *then* calls `load_demo_datasets()` and `_run_evidently_drift(...)` a second time just to inspect `res`. For faster interactive exploration, you can either inspect `_run_evidently_drift(...)` directly without re-writing the report every time, or have `run_drift_job` return both the path and parsed summary/results.

## 6. Generated md-report (`drift_report.md`)

````markdown
# Evidently Data Drift Report (Multi-Method PoC)

- **Erstellt (UTC):** 2026-12-01 12:00:43 UTC
- **Datensatz:** `sklearn.datasets.fetch_california_housing`
- **Reference Rows:** 8965
- **Current Rows:** 11675
- **Preset DriftedColumnsCount:** 6 (75.00%)
- **Einzelne Drift-Berechnungen gesamt:** 40

## Angewandte Methoden & Schwellenwert-Logik

| Methode | Typ / Kennzahl | Standard-Threshold | Drift-Bedingung |
|---|---|---:|---|
| `wasserstein` | Normierte Wasserstein-Distanz | `0.1000` | `score >= threshold` |
| `psi` | Population Stability Index | `0.1000` | `score >= threshold` |
| `jensenshannon` | Jensen-Shannon-Distanz | `0.1000` | `score >= threshold` |
| `ks` | Kolmogorov–Smirnov-Test (p-Wert) | `0.0500` | `p_value < threshold` |

## Vergleichstabelle pro Feature (Score / Drift)

| Feature | `wasserstein` | `psi` | `jensenshannon` | `ks` |
|---|---:|---:|---:|---:|
| `MedInc` | 1.4416 (Ja) | 2.0693 (Ja) | 0.4349 (Ja) | 0.0000 (Ja) |
| `HouseAge` | 0.1346 (Ja) | 0.1252 (Ja) | 0.1239 (Ja) | 0.0000 (Ja) |
| `AveRooms` | 0.1268 (Ja) | 0.0156 (Nein) | 0.0196 (Nein) | 0.0000 (Ja) |
| `AveBedrms` | 0.0437 (Nein) | 0.0150 (Nein) | 0.0193 (Nein) | 0.0001 (Ja) |
| `Population` | 0.2321 (Ja) | 0.0421 (Nein) | 0.0636 (Nein) | 0.0000 (Ja) |
| `AveOccup` | 0.0342 (Nein) | 0.0203 (Nein) | 0.0136 (Nein) | 0.0000 (Ja) |
| `Latitude` | 3.3961 (Ja) | 14.5330 (Ja) | 0.7894 (Ja) | 0.0000 (Ja) |
| `Longitude` | 4.1153 (Ja) | 14.9352 (Ja) | 0.8232 (Ja) | 0.0000 (Ja) |

## Detailtabelle aller Drift-Metriken

| Feature | Methode (Evidently) | Drift | Score | Threshold | Regel |
|---|---|---|---:|---:|---|
| `MedInc` | Wasserstein distance (normed) | Ja | 1.4416 | 0.1000 | >= threshold |
| `HouseAge` | Wasserstein distance (normed) | Ja | 0.1346 | 0.1000 | >= threshold |
| `AveRooms` | Wasserstein distance (normed) | Ja | 0.1268 | 0.1000 | >= threshold |
| `AveBedrms` | Wasserstein distance (normed) | Nein | 0.0437 | 0.1000 | >= threshold |
| `Population` | Wasserstein distance (normed) | Ja | 0.2321 | 0.1000 | >= threshold |
| `AveOccup` | Wasserstein distance (normed) | Nein | 0.0342 | 0.1000 | >= threshold |
| `Latitude` | Wasserstein distance (normed) | Ja | 3.3961 | 0.1000 | >= threshold |
| `Longitude` | Wasserstein distance (normed) | Ja | 4.1153 | 0.1000 | >= threshold |
| `MedInc` | wasserstein | Ja | 1.4416 | 0.1000 | >= threshold |
| `MedInc` | psi | Ja | 2.0693 | 0.1000 | >= threshold |
| `MedInc` | jensenshannon | Ja | 0.4349 | 0.1000 | >= threshold |
| `MedInc` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `HouseAge` | wasserstein | Ja | 0.1346 | 0.1000 | >= threshold |
| `HouseAge` | psi | Ja | 0.1252 | 0.1000 | >= threshold |
| `HouseAge` | jensenshannon | Ja | 0.1239 | 0.1000 | >= threshold |
| `HouseAge` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `AveRooms` | wasserstein | Ja | 0.1268 | 0.1000 | >= threshold |
| `AveRooms` | psi | Nein | 0.0156 | 0.1000 | >= threshold |
| `AveRooms` | jensenshannon | Nein | 0.0196 | 0.1000 | >= threshold |
| `AveRooms` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `AveBedrms` | wasserstein | Nein | 0.0437 | 0.1000 | >= threshold |
| `AveBedrms` | psi | Nein | 0.0150 | 0.1000 | >= threshold |
| `AveBedrms` | jensenshannon | Nein | 0.0193 | 0.1000 | >= threshold |
| `AveBedrms` | ks | Ja | 0.0001 | 0.0500 | < threshold |
| `Population` | wasserstein | Ja | 0.2321 | 0.1000 | >= threshold |
| `Population` | psi | Nein | 0.0421 | 0.1000 | >= threshold |
| `Population` | jensenshannon | Nein | 0.0636 | 0.1000 | >= threshold |
| `Population` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `AveOccup` | wasserstein | Nein | 0.0342 | 0.1000 | >= threshold |
| `AveOccup` | psi | Nein | 0.0203 | 0.1000 | >= threshold |
| `AveOccup` | jensenshannon | Nein | 0.0136 | 0.1000 | >= threshold |
| `AveOccup` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `Latitude` | wasserstein | Ja | 3.3961 | 0.1000 | >= threshold |
| `Latitude` | psi | Ja | 14.5330 | 0.1000 | >= threshold |
| `Latitude` | jensenshannon | Ja | 0.7894 | 0.1000 | >= threshold |
| `Latitude` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `Longitude` | wasserstein | Ja | 4.1153 | 0.1000 | >= threshold |
| `Longitude` | psi | Ja | 14.9352 | 0.1000 | >= threshold |
| `Longitude` | jensenshannon | Ja | 0.8232 | 0.1000 | >= threshold |
| `Longitude` | ks | Ja | 0.0000 | 0.0500 | < threshold |
````

This generated Markdown report (`drift_report.md`) is the **empirical output artifact** produced by the Airflow-scheduled run (`2026-12-01 12:00:43 UTC`) of `drift_job.py` on `sklearn.datasets.fetch_california_housing`. It compares a reference split of **8,965 rows** against a current split of **11,675 rows** across 8 numerical features and four statistical drift methods (`wasserstein`, `psi`, `jensenshannon`, and `ks`).

Below is a thorough interpretation of the report's headline results, feature-level statistical behavior, and structural artifacts visible in the detail table.

### 1. Executive Summary & Dataset-Level Verdict

* **Dataset Drift Detected (`6 of 8` features / `75.00%`):** Under Evidently's `DataDriftPreset` (`DriftedColumnsCount` with a `50%` column-share threshold and default normed Wasserstein threshold of `0.1000`), **6 out of 8 features** exhibit drift (`MedInc`, `HouseAge`, `AveRooms`, `Population`, `Latitude`, and `Longitude`), while **2 features** (`AveBedrms` and `AveOccup`) remain stable under the default criterion.


* **Total Parsed Entries (`40` calculations):** The detail table contains **40 rows** rather than $8 \times 4 = 32$ because `DataDriftPreset()` emits its own 8 default `ValueDrift` entries (`Wasserstein distance (normed)`) alongside the $8 \times 4 = 32$ explicit `ValueDrift` entries added by the comparison loop.

### 2. Feature-by-Feature Statistical Interpretation

Grouping the 8 features by how consistently the four statistical methods agree reveals three distinct behavioral regimes:

| Drift Regime | Features | `wasserstein` ($\ge 0.10$) | `psi` ($\ge 0.10$) | `jensenshannon` ($\ge 0.10$) | `ks` ($p < 0.05$) | Statistical Interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| **1. Unanimous Severe Shift** | `Longitude`, `Latitude`, `MedInc` | `1.44` – `4.12` (Ja) | `2.07` – `14.94` (Ja) | `0.43` – `0.82` (Ja) | `0.0000` (Ja) | All four methods strongly agree; driven by the hard spatial split (`Longitude <= -119.5` vs. `> -119.5`) and synthetic income scaling (`* 1.35 + 1.2`).|
| **2. Unanimous Mild/Moderate Shift** | `HouseAge` | `0.1346` (Ja) | `0.1252` (Ja) | `0.1239` (Ja) | `0.0000` (Ja) | All four metrics cross their thresholds just above the `0.10` boundary, indicating genuine regional differences in building age.|
| **3. Metric Divergence (Large-$N$ Sensitivity)** | `Population`, `AveRooms` | `0.1268` – `0.2321` (Ja) | `0.0156` – `0.0421` (Nein) | `0.0196` – `0.0636` (Nein) | `0.0000` (Ja) | Wasserstein and KS flag drift due to tail/location shifts and large sample power ($N \approx 20.6\text{k}$), whereas binned PSI and JSD remain well below `0.10`.|
| **4. Stable / KS-Only False Alarm** | `AveBedrms`, `AveOccup` | `0.0342` – `0.0437` (Nein) | `0.0150` – `0.0203` (Nein) | `0.0136` – `0.0193` (Nein) | `0.0000` – `0.0001` (Ja) | Practically unchanged distributions (`PSI < 0.025`, `Wasserstein < 0.045`), yet KS still rejects ($p \le 0.0001$) purely because huge sample sizes detect tiny empirical CDF differences.|

### 3. Key Methodological Insights from the Report

1. **Why `ks` Flags Every Single Feature (`8 / 8`):**
With $n_{\text{ref}} = 8,965$ and $n_{\text{cur}} = 11,675$, the two-sample Kolmogorov–Smirnov test has extremely high statistical power. Even negligible differences in `AveOccup` (`Wasserstein = 0.0342`, `PSI = 0.0203`) yield $p = 0.0000 < 0.05$. In production MLOps monitoring, relying solely on unadjusted KS p-values on large tabular datasets leads to chronic alert fatigue.


2. **Why `psi` and `jensenshannon` Act as Effective Noise Filters:**
Population Stability Index (`psi`) and Jensen-Shannon divergence (`jensenshannon`) agree on every single feature (`4/8` drifted, `4/8` stable). In particular, standard industry heuristics treat $\text{PSI} < 0.10$ as insignificant shift—correctly filtering out `AveRooms` (`0.0156`), `AveBedrms` (`0.0150`), `Population` (`0.0421`), and `AveOccup` (`0.0203`) while highlighting `MedInc` (`2.0693`), `Latitude` (`14.5330`), and `Longitude` (`14.9352`) as extreme shifts.


3. **Why `wasserstein` Bridges Magnitude and Sensitivity:**
Normed Wasserstein distance captures tail and scale shifts that coarse quantile binning in PSI can smooth over (e.g., `Population` has `wasserstein = 0.2321` vs. `psi = 0.0421`), making it a strong primary metric when paired with PSI/JSD as secondary confirmation.


4. **Explaining the `40` Rows in the Detail Table:**
The first 8 rows of the detail table list `Wasserstein distance (normed)` (from `DataDriftPreset()`), followed by 32 rows (`8 features × 4 methods`) from the explicit `ValueDrift` loop (`wasserstein`, `psi`, `jensenshannon`, `ks`). Notice that the values for `Wasserstein distance (normed)` and `wasserstein` match to four decimal places (e.g., `MedInc = 1.4416`, `Longitude = 4.1153`), confirming numerical consistency between Evidently's preset defaults and explicit `ValueDrift` calls.

#### Summary Assessment

This report validates both the **statistical soundness** and the **operational value** of multi-method drift evaluation: it cleanly separates true structural shifts (`Longitude`, `Latitude`, `MedInc`, `HouseAge`) from large-sample p-value noise (`AveBedrms`, `AveOccup`), while confirming end-to-end execution inside the containerized Airflow stack.

---

# V. Running Instructions, UI Walkthrough & Empirical Results

## 1. Step-by-Step Operational Runbook

1. **Start Podman Machine & Compose Stack:**
```powershell
podman machine start
cd D:\EvidentlyAI_Tests\drift-poc
podman-compose -f .\podman\compose.yaml config
podman-compose -f .\podman\compose.yaml up -d

```


2. **Verify Container Health & Initialization:**
```powershell
podman ps -a
podman logs -f podman_airflow-init_1

```


Wait until `podman_airflow-init_1` exits with `Exited (0)` and `podman_airflow-webserver_1`, `podman_airflow-scheduler_1`, and `podman_postgres_1` report `Up`.


3. **Authenticate in the Airflow Localhost UI:**
Navigate to `http://localhost:8080` and sign in with `admin` / `admin`.

![fig0](fig0.png)


4. **Enable & Trigger `evidentlyAI_data_drift_poc`:**
Toggle the DAG to **Active**, open the DAG view, and click **Trigger DAG**. Once the task `run_evidently_drift_report` finishes (`success` in ~8–9 seconds), inspect the **XCom** tab to confirm the return value `/opt/project/outputs/drift_report.md`.

![fig1](fig1.png)

![fig5](fig5.png)


5. **Inspect Execution Telemetry, Logs & Calendar Views:**
* **Task Instance Duration & Details:** Confirms `PythonOperator` execution with `all_success` trigger rule and a total duration of `7.82s` (`0.19s` queued).

![fig2](fig2.png)

![fig3](fig3.png)

![fig4](fig4.png)


* **Task Duration Scatter & Calendar History:** Tracks single-run execution latency (`~8s`) and 100% green run status on `2026-12-01`.

![fig6](fig6.png)

![fig7](fig7.png)

![fig8](fig8.png)


* **Event Log & List DAG Run Audit:** Verifies scheduler CLI execution (`manual__2026-12-01T12:00:34.812543+00:00`) from `trigger` -> `running` -> `success`.

![fig9](fig9.png)

![fig10](fig10.png)




1. **Clean Shutdown:**
```powershell
podman-compose -f .\podman\compose.yaml down
podman machine stop

```



## 2. Empirical Drift Detection Results (California Housing Benchmark)

Running `evidently==0.7.23` on the benchmark split ($8,965$ reference rows vs. $11,675$ current rows across 8 features) flagged **6 of 8 columns (`75.0%`)** as drifted under the normed Wasserstein threshold (`0.1000`), 
triggering dataset-level drift (`drift_share = 0.50`):

| Feature | Normed Wasserstein ($\tau = 0.10$) | Drift Detected? | Multi-Method Observations (PSI / JSD / KS-Test) |
| --- | --- | --- | --- |
| **`Latitude`** | `3.3961` | **Yes** | Severe geographic shift ($\text{PSI} > 14.5$, KS $p \le 0.0001$) |
| **`Longitude`** | High (`> 0.10`) | **Yes** | Severe geographic shift ($\text{PSI} > 14.5$, KS $p \le 0.0001$) |
| **`MedInc`** | `1.4416` | **Yes** | Strong income distribution shift ($\text{PSI} \approx 2.07$, KS $p \le 0.0001$) |
| **`Population`** | `0.2321` | **Yes** | Exceeds Wasserstein threshold; conservative under PSI (`0.0421`) and JSD (`0.0636`) |
| **`HouseAge`** | `0.1346` | **Yes** | Moderate shift across Wasserstein, PSI, JSD, and KS ($p < 0.05$) |
| **`AveRooms`** | `0.1268` | **Yes** | Exceeds Wasserstein threshold; conservative under PSI (`0.0156`) and JSD (`0.0196`) |
| **`AveBedrms`** | `0.0437` | **No** | Below Wasserstein threshold (`< 0.10`) |
| **`AveOccup`** | `0.0342` | **No** | Below Wasserstein threshold (`< 0.10`) |

---

# VI. Engineering Lessons Learned & Rollout Roadmap (with respect to air-gapped environments)

## 1. Gap Analysis: Initial Plan vs. Actual Implementation

| Dimension | Initially Envisioned | Actually Implemented & Validated | Root Cause of Change |
| --- | --- | --- | --- |
| **Container Runtime** | Standard Docker Compose shorthand volume mounts (`D:/...:/opt/project`) | Podman Compose with explicit long-syntax bind mounts (`type: bind`) | Short-syntax Windows drive colons (`D:`) triggered `ValueError: unknown mount option /opt/project` in `podman-compose`. |
| **Package Installation** | Runtime `_PIP_ADDITIONAL_REQUIREMENTS` in `compose.yaml` | Explicit container `python -m pip install` pinning `pandas<3` (`2.3.3`) | Default `pip` pulled `pandas 3.1.2`, causing `ImportError: cannot import name 'infer_dtype_from_object'` in `evidently 0.7.23`; direct `pip` binary also failed with `Permission denied` for user `airflow`. |
| **DAG Discovery** | Placing `drift_dag.py` in `dags/` without ignore rules | Added `dags/.airflowignore` excluding `.ipynb_checkpoints` | Jupyter created `dags/.ipynb_checkpoints/drift_dag-checkpoint.py`, which Airflow executed from a deeper subdirectory, breaking `Path(__file__).resolve().parent.parent` and raising `No module named 'drift_job'`. |

## 2. Key Engineering Lessons Learned

* **Large-Sample Sensitivity Divergence Across Metrics:** On datasets with $\sim 10^4$ rows, the two-sample Kolmogorov-Smirnov test rejects the null hypothesis ($p \le 0.0001$) on nearly every feature, even when distributional changes are practically negligible. Pairing KS with **PSI** and **Jensen-Shannon divergence** provides vital operational filtering—for example, `AveRooms` (`PSI = 0.0156`) and `Population` (`PSI = 0.0421`) are flagged by Wasserstein/KS yet remain well below standard PSI alert thresholds.


* **Runtime `pip` vs. Immutable Container Images:** Installing dependencies dynamically via `_PIP_ADDITIONAL_REQUIREMENTS` introduces startup latency and exposes production deployments to upstream major-version breakages (such as `pandas 3.x`).


* **Checkpoint Hygiene in Mounted Volumes:** Whenever a host directory is bind-mounted into an Airflow `dags/` folder while JupyterLab/Notebook is active on the host, `.airflowignore` is mandatory to prevent checkpoint execution errors.



## 3. Production Rollout Checklist for air-gapped environments

1. **Bake a Custom `Containerfile` / `Dockerfile`:** Extend `apache/airflow:2.10.2-python3.12` with `pip install --no-cache-dir -r requirements.txt` (`evidently==0.7.23`, `pandas==2.3.3`) rather than relying on runtime `_PIP_ADDITIONAL_REQUIREMENTS`.


2. **Version-Control `.airflowignore`:** Commit `.airflowignore` inside both the repository root and `dags/` so hidden checkpoint or cache folders are never parsed by the air-gapped environment scheduler.


3. **Parameterize Data Sources & Output Paths:** Refactor `drift_job.py` to accept reference/current dataset URIs and output report destinations via Airflow `Variable`s, `dag_run.conf`, or environment variables.


4. **Automate Alerting & Storage Hooks:** Extend `dags/drift_dag.py` with a downstream branching or notification task (`ShortCircuitOperator` / Slack or email webhook) triggered whenever `DriftedColumnsCount` breaches the `0.50` share threshold.



---

# VII. Final Verdict and Future Improvements

## 1. Final Verdict

Project 43 ("Tests of EvidentlyAI's Data Drift Detection") successfully demonstrates a **reproducible, container-isolated MLOps drift monitoring pipeline** that bridges interactive data science exploration with production-style workflow orchestration. By decoupling the core statistical evaluation engine (`drift_job.py`) from both the Jupyter experimentation environment (`EvidentlAI_Tests.ipynb`) and the Apache Airflow orchestration layer (`dags/drift_dag.py`), the proof-of-concept eliminates code duplication while keeping execution fast (~8–9 seconds end-to-end inside a local Podman Compose stack).

Measured against its initial engineering objectives, the PoC confirms three critical capabilities prior to rollout on air-gapped environments:

* **Cross-Platform Container Parity on Windows 11:** Running Apache Airflow `2.10.2` (Python `3.12`) alongside `postgres:16-alpine` in Podman with explicit long-syntax bind mounts (`D:/EvidentlyAI_Tests/drift-poc` $\rightarrow$ `/opt/project`) mirrors a Linux server runtime without polluting the local `py312` Conda environment, while automatically syncing generated Markdown reports (`outputs/drift_report.md`) back to the Windows host.


* **Multi-Method Statistical Triangulation:** Evaluating 8 numerical features across four complementary drift measures (`wasserstein`, `psi`, `jensenshannon`, and `ks`) proves essential on large tabular datasets ($n_{\text{ref}} = 8,965$, $n_{\text{cur}} = 11,675$). While the two-sample Kolmogorov–Smirnov test triggers on every feature ($p \le 0.0001$) due to high statistical power at $N \approx 20.6\text{k}$, pairing it with normed Wasserstein distance, PSI, and Jensen-Shannon divergence cleanly separates severe structural shifts (`Longitude`, `Latitude`, `MedInc`, `HouseAge`) from practically negligible fluctuations (`AveBedrms`, `AveOccup`).


* **Operational Hygiene Discovered Under Realistic Conditions:** The local sandbox caught three real failure modes before production deployment—Windows drive-colon mount syntax parsing in `podman-compose`, `pandas 3.x` ABI incompatibility with `evidently 0.7.23`, and Airflow DAG-bag scanning of `.ipynb_checkpoints`—each resolved with concrete, repeatable fixes.

In short, the architecture is sound, empirically verified against live Airflow runs and XCom/event logs, and ready for hardening into a production service on air-gapped environments.

## 2. Future Improvements & Production Roadmap (air-gapped environments)

To transition Project 43 from a single-node local proof-of-concept into a durable, enterprise-grade drift monitoring service on air-gapped environments, we prioritize seven concrete enhancements:

1. **Immutable Custom Container Image (`Containerfile` / `Dockerfile`):**
Replace runtime `_PIP_ADDITIONAL_REQUIREMENTS` installation in `compose.yaml` with a dedicated `Containerfile` extending `apache/airflow:2.10.2-python3.12` and pre-installing pinned dependencies (`evidently==0.7.23`, `pandas==2.3.3`, `scikit-learn`, `scipy`) from `requirements.txt`. This eliminates container startup latency, avoids `pip` permission workarounds, and guarantees deterministic builds across nodes within air-gapped environments.


2. **Dynamic Dataset Ingestion & Parameterized DAG Runs:**
Refactor `load_demo_datasets()` and `run_drift_job()` so reference and current datasets are loaded dynamically from production storage (PostgreSQL tables, Parquet/S3 buckets, or feature-store snapshots) via Airflow `dag_run.conf`, `Variable`s, or environment variables rather than relying on the static California Housing split.


3. **Run-Scoped Report Versioning & Archival:**
Currently, every DAG execution overwrites a single `outputs/drift_report.md` file. Incorporating Airflow execution timestamps or `run_id` templates (e.g., `outputs/drift_report_{{ ds_nodash }}_{{ run_id }}.md` alongside a `latest` symlink or pointer) preserves historical audit trails of distributional drift over time.


4. **Deduplicating Preset vs. Custom Metrics in `drift_job.py`:**
Because `DataDriftPreset()` emits its own 8 default `Wasserstein distance (normed)` entries alongside the 32 explicit `ValueDrift` loop metrics, `drift_report.md` currently logs 40 rows. Separating dataset-level summary presets from explicit per-method `ValueDrift` checks will make the detail table non-redundant and prevent silent key collisions in the pivoted lookup dictionary.


5. **Automated Alerting & Conditional Downstream Actions:**
Extend `dags/drift_dag.py` with a `ShortCircuitOperator` or `BranchPythonOperator` downstream of `run_evidently_drift_report` that inspects the parsed `DriftedColumnsCount` share (or composite PSI/Wasserstein consensus) and dispatches Slack, email, or webhook alerts—or triggers an automated model retraining DAG—whenever drift breaches production SLAs.


6. **Support for Categorical Features, Target/Concept Drift & Data Quality Checks:**
Expand `DataDefinition` and `drift_job.py` beyond numerical features to monitor categorical columns (via Chi-Square, Total Variation Distance, or categorical PSI), missing-value/schema anomalies, and prediction or concept drift once ground-truth labels arrive.


7. **Secrets Management, Persistent Database Volumes & Repository Hygiene:**
For air-gapped environments, externalize database credentials and Airflow admin secrets into an environment/secret manager, attach a named persistent volume to the `postgres` metadata service, remove unnecessary host port exposure (`5432`), and commit `.airflowignore` files across both the repository root and `dags/` so Jupyter checkpoints never interfere with scheduler DAG discovery.

---

# VIII. References

1. Links:

I. **EvidentlyAI Documentation (v0.7.x):** Data Drift Presets, `ValueDrift`, and `DriftedColumnsCount` API specifications (`[https://docs.evidentlyai.com/](https://docs.evidentlyai.com/)`).
II. **Apache Airflow Documentation (v2.10.2):** `LocalExecutor`, `PythonOperator`, XComs, and `.airflowignore` DAG discovery rules (`[https://airflow.apache.org/docs/](https://airflow.apache.org/docs/)`).
III. **Pace, R. K., & Barry, R. (1997):** *Sparse Spatial Autoregressions*, Statistics & Probability Letters, 33(3), 291–297 (`sklearn.datasets.fetch_california_housing`).
IV. **Project Artifacts:** `EvidentlAI_Tests.ipynb`, `drift_job.py`, `dags/drift_dag.py`, and `podman/compose.yaml`.

2. [![Jupyter Notebook | English](https://img.shields.io/badge/Jupyter%20Notebook-English-yellowblue?logoColor=blue&labelColor=yellow)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/30195cf87e4cc457526ad9c402f6b2af2a37bd1e/SemanticQuantumDrift/AI_Agent_Orchestration_GUI.ipynb)

3. [![AI_Agent_Orchestration_GUI_v1_0_Report | English](https://img.shields.io/badge/AI_Agent_Orchestration_GUI_v1_0_%20Report-English-yellowblue?logoColor=blue&labelColor=red)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/b144564ef0e73649c014744dbf84804a7b12c19f/SemanticQuantumDrift/Project41_AI_Agent_Orchestration_GUI_Report.pdf)

---

