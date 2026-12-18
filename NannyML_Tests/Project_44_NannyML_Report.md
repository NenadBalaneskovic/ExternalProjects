# Project 44: Tests of NannyML's Drift Detection & Label-Free Performance Estimation

We intend to validate automated data drift monitoring and label-free model performance estimation using **NannyML** (`0.13.x`) orchestrated via **Apache Airflow** (`2.10.2`) inside a local **Podman** container stack on Windows 11 before deploying the pipeline to air-gapped target server environments. Rather than keeping drift and performance estimation computations locked inside ad-hoc Jupyter notebook cells, we decouple the statistical evaluation engine (`nannyml_job.py`) from both the interactive experimentation layer (`NannyML_Tests.ipynb`) and the scheduled orchestration layer (`dags/nannyml_dag.py`). The pipeline ingests a benchmark tabular dataset (`sklearn.datasets.fetch_california_housing`), augments it with a synthetic hourly timeline and a baseline regression model (`HistGradientBoostingRegressor`), partitions the stream into fixed-size chunks (`chunk_size = 1000`), and exports a standardized GitHub-Flavored Markdown report (`outputs/nannyml_report.md`).

This proof-of-concept (PoC) extends the architectural blueprint established in Project 43 to evaluate NannyML's distinct chunk-based capabilities: univariate distributional drift (`jensen_shannon`, `wasserstein`, `kolmogorov_smirnov`), multivariate covariate shift via PCA reconstruction error (`DataReconstructionDriftCalculator`), and label-free regression loss estimation via Direct Loss Estimation (`DLE`), while enforcing dependency compatibility (`pandas < 3` vs. `nannyml 0.13.x`), Windows/WSL2 Podman bind-mount resolution, and Airflow DAG discovery hygiene (`.airflowignore`). Below, we present the architectural rationale, mathematical formulations, containerized infrastructure setup, operational runbook, verified Airflow execution telemetry, and an honest engineering roadmap.

# 🏛️ I. Motivation: Why Chunk-Based Drift & Label-Free Performance Estimation Matter

In production machine learning systems, silent model degradation frequently occurs long before ground-truth labels (`MedHouseVal`) become available for standard accuracy or RMSE evaluation. While static reference-vs-current comparisons reveal aggregate shifts, NannyML models production streams across sequential temporal or index chunks and bridges covariate shift directly to expected model error:

* **Shared Statistical & Estimation Core (`nannyml_job.py`):** Centralizes dataset splitting, baseline regressor training, chunk-based NannyML calculators (`UnivariateDriftCalculator`, `DataReconstructionDriftCalculator`, `DLE`), and Markdown serialization in a single importable module. Both interactive notebook cells and headless Airflow workers invoke `run_nannyml_job`, eliminating code drift between exploration and production.
* **Interactive Sandbox (`NannyML_Tests.ipynb`):** Provides immediate inspection of chunk-level DataFrames (`filter(period="analysis").to_df()`), alert thresholds, and CLI/subprocess DAG verification without waiting for scheduler polling cycles.
* **Containerized Orchestration (`dags/nannyml_dag.py` + Podman):** Mirrors the target Linux server topology (used within air-gapped environments) on a Windows 11 host without polluting the local Conda environment (`py312`) with Linux-native Airflow daemons.

## 🧠 The Core Subsystem: Three-Pillar NannyML Pipeline & Container Stack

We enforce a three-pillar diagnostic and orchestration flow across our local PoC stack:

### A. Statistical & Performance Estimation Layer (NannyML v0.13.x)

* **Univariate Drift Detection (`UnivariateDriftCalculator`):** Tracks per-feature distributional changes across sequential chunks using **Jensen-Shannon Divergence**, **Wasserstein Distance**, and the **Kolmogorov-Smirnov (KS)** test against reference-calibrated thresholds.
* **Multivariate Drift Detection (`DataReconstructionDriftCalculator`):** Fits Principal Component Analysis (PCA) on the reference feature space and monitors chunk-wise reconstruction error to capture joint correlation breakdowns that univariate tests can miss.
* **Direct Loss Estimation (`DLE`):** Trains an internal meta-model on reference features, model predictions (`y_pred`), and reference residuals to estimate chunk-level **RMSE** and **MAE** in the analysis window without requiring ground-truth targets (`y_true`).

### B. Containerized Execution & Telemetry Flow

```text
[ California Housing + Timeline ] ──> [ nannyml_job.py (NannyML 0.13.x) ] ──> [ Univariate + PCA + DLE ]
                                                   ▲                                       │
                                                   │ (PythonOperator)                      ▼
[ Podman Compose Stack ] ───────────> [ Airflow Scheduler & Webserver ]      [ outputs/nannyml_report.md ]
  (Postgres 16 + Airflow 2.10.2)             (localhost:8080)                  (Host-Mounted Markdown)
```

```mermaid
flowchart LR
    A[Train / Reference / Analysis Splits<br/>California Housing + Hourly Timestamp] --> B[Baseline Regressor<br/>HistGradientBoostingRegressor]
    B --> C[nannyml_job.py<br/>NannyML 0.13.x]
    D[Jupyter Notebook<br/>NannyML_Tests.ipynb] -->|Direct Import| C
    E[Airflow DAG<br/>nannyml_drift_and_perf_poc] -->|PythonOperator| C
    C --> F1[UnivariateDriftCalculator<br/>JS / Wasserstein / KS]
    C --> F2[DataReconstructionDriftCalculator<br/>PCA Reconstruction Error]
    C --> F3[DLE Estimator<br/>Label-Free RMSE & MAE]
    F1 & F2 & F3 --> G[outputs/nannyml_report.md<br/>Bind-Mounted to Host]
    E <--> H[(PostgreSQL 16<br/>Metadata DB)]
```

---

# II. Project Structure & System Architecture

## 1. System Vision & Architectural Rationale

Our objective is to establish a reproducible, container-isolated MLOps monitoring pipeline on Windows 11 using **Podman** and `podman-compose`. By bind-mounting the host project folder (`D:\NannyML_Tests\nannyml-poc`) into `/opt/project` across both the Airflow scheduler and webserver containers, any Markdown report generated inside the Linux container is immediately persisted and readable on the Windows host filesystem.

```text
   [ Windows 11 Host: D:\NannyML_Tests\nannyml-poc ]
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
   |                     [ run_nannyml_drift_and_dle_report ]
   |                                      │            |
   |                                      ▼            |
   |                       [ /opt/project/outputs/     |
   |                         nannyml_report.md ]       |
   +---------------------------------------------------+
```

## 2. Production Directory Topology

To prevent Airflow's DAG bag scanner from executing Jupyter autosave checkpoints as duplicate DAGs, we enforce strict folder isolation and explicit `.airflowignore` regex rules from the outset:

```text
D:\NannyML_Tests\
├── NannyML_Tests.ipynb             # Interactive PoC notebook (Cell 1: NannyML, Cell 2: Airflow CLI)
└── nannyml-poc/                    # Container-mounted project root (/opt/project)
    ├── requirements.txt            # Pinned dependencies (nannyml>=0.13.0,<0.14.0; pandas<3)
    ├── nannyml_job.py              # Shared core logic: chunking, Univariate + PCA + DLE, MD writer
    ├── dags/
    │   ├── .airflowignore          # Excludes .ipynb_checkpoints & __pycache__ from DAG discovery
    │   └── nannyml_dag.py          # Airflow DAG definition (dag_id: nannyml_drift_and_perf_poc)
    ├── outputs/
    │   └── nannyml_report.md       # Generated chunk-based drift & DLE report (host & container synced)
    └── podman/
        └── compose.yaml            # Multi-service Podman stack (Postgres + Airflow 2.10.2)
```

---

## III. Mathematical Formulation of NannyML Drift & Performance Calculators

Unlike single-window snapshot tools that collapse an entire production batch into a single summary comparison, NannyML operates over an ordered sequence of data chunks. Let the calibrated reference partition $R$ ($n_{\text{ref}} = 6{,}000$ rows) be subdivided into $K_{\text{ref}} = 6$ baseline chunks of size $m = 1{,}000$, and let the unlabeled analysis stream ($n_{\text{ana}} = 8{,}640$ rows) be partitioned into $K_{\text{ana}} = 9$ sequential chunks $C_0, C_1, \dots, C_8$ (with $m = 1{,}000$ for $C_0$–$C_7$ and a trailing partial chunk $C_8$ of 640 rows).

Across each chunk $C_t$, `nannyml_job.py` evaluates three complementary mathematical layers: univariate marginal distances, multivariate subspace reconstruction error, and label-free conditional loss estimation.

### 1. Univariate Distributional Drift (`UnivariateDriftCalculator`)

For each continuous feature $X_k$ ($k \in \{1, \dots, 8\}$), let $P$ denote the empirical reference distribution across $R$, and let $Q_t$ denote the empirical distribution observed inside analysis chunk $C_t$. Rather than relying on a single notion of distance, NannyML computes three complementary divergence and distance metrics per feature and chunk:

#### A. Jensen-Shannon Divergence (JSD)

$$
\text{JSD}(P \parallel Q_t) = \frac{1}{2} D_{\text{KL}}(P \parallel M_t) + \frac{1}{2} D_{\text{KL}}(Q_t \parallel M_t), \qquad M_t = \frac{1}{2}(P + Q_t)
$$

where $D_{\text{KL}}(P \parallel M_t) = \sum_{b=1}^{B} p_b \ln\!\left(\frac{p_b}{m_{t,b}}\right)$ is the Kullback-Leibler divergence computed over discretized histogram bins $b \in \{1, \dots, B\}$.

- **Mathematical Meaning:** JSD measures the average information gain (in nats or bits) when distinguishing samples drawn from $P$ versus $Q_t$ relative to their equally weighted mixture $M_t$. Unlike raw KL divergence — which explodes to $+\infty$ whenever $Q_t$ assigns zero probability to a bin supported by $P$ — smoothing through $M_t$ guarantees symmetry ($\text{JSD}(P \parallel Q_t) = \text{JSD}(Q_t \parallel P)$) and strict boundedness:

$$
0 \le \text{JSD}(P \parallel Q_t) \le \ln 2 \approx 0.6931
$$

  In practice, NannyML reports the Jensen-Shannon *distance* $\sqrt{\text{JSD}(P \parallel Q_t)} \in [0, \sqrt{\ln 2}]$ (or normalized to $[0, 1]$ depending on base logarithm), which satisfies the triangle inequality and behaves as a true metric on probability distributions.

- **Statistical Implications in Project 44:** Because JSD operates on binned probability masses, it acts as a variance-stabilizing filter against isolated outliers. On unshifted features such as `AveBedrms` and `AveOccup`, bin occupancy fluctuations remain tightly bounded across Chunk 0–Chunk 8. Conversely, when synthetic drift shifts `MedInc` ($\times 1.35 + 1.2$), `Latitude` ($+1.5°$), and `HouseAge` ($+8.0$ years) from index 4320 onward, probability mass migrates across quantile bins, causing JSD to jump sharply in Chunk 4 and plateau at a high level across Chunk 5–Chunk 8.

#### B. Wasserstein-1 Distance (Earth Mover's Distance)

$$
W_1(P, Q_t) = \inf_{\gamma \in \Pi(P, Q_t)} \mathbb{E}_{(x,y)\sim \gamma}\big[|x-y|\big] = \int_{-\infty}^{+\infty} \left| F_P(x) - F_{Q_t}(x) \right| \, dx
$$

where $\Pi(P, Q_t)$ is the set of all joint couplings with marginals $P$ and $Q_t$, and $F_P, F_{Q_t}$ are their respective cumulative distribution functions (CDFs).

- **Mathematical Meaning:** Geometrically, $W_1(P, Q_t)$ equals the area between the two empirical CDF curves — equivalently, the minimum "work" (probability mass × transport distance) required to morph distribution $P$ into $Q_t$. Unlike bin-based metrics (JSD or PSI), $W_1$ respects the underlying metric geometry of the real line $\mathbb{R}$: shifting a distribution by $+10$ units produces ten times the Wasserstein distance of shifting it by $+1$ unit, even if both shifts move probability mass into completely disjoint support regions.

- **Statistical Implications in Project 44:** Notice that unnormalized $W_1(P, Q_t)$ carries the physical units of feature $X_k$ (e.g., tens of thousands of dollars for `MedInc`, degrees for `Latitude`, years for `HouseAge`, and headcount for `Population`). Because `Population` spans orders of magnitude ($10^2$ to $10^4$), its raw $W_1$ values are naturally orders of magnitude larger than those of `AveBedrms`. NannyML resolves this scale heterogeneity automatically by normalizing alerts against each feature's own reference-chunk mean and standard deviation rather than enforcing a single global numeric cutoff (as was required in Project 43).

#### C. Two-Sample Kolmogorov-Smirnov (KS) Statistic

$$
D_{n,m}^{(t)} = \sup_{x \in \mathbb{R}} \left| F_{P,n}(x) - F_{Q_t,m}(x) \right|
$$

where $F_{P,n}$ and $F_{Q_t,m}$ are the empirical CDFs of the reference sample ($n = 6{,}000$) and analysis chunk $C_t$ ($m = 1{,}000$).

- **Mathematical Meaning:** $D_{n,m}^{(t)} \in [0, 1]$ measures the single largest vertical gap between the two empirical CDFs across all threshold points $x$. It is purely non-parametric and rank-invariant (invariant under strictly monotone transformations of $X_k$), making it sensitive to localized median shifts, skewness changes, or sharp truncation boundaries.

- **Statistical Implications in Project 44 (Chunking vs. Full-Batch Power):** In Project 43, evaluating KS on a single massive batch ($N \approx 20{,}640$) produced $p < 0.0001$ on every feature — creating false-positive alert fatigue on stable columns. By partitioning the stream into $m = 1{,}000$ chunks and evaluating the statistic $D_{n,m}^{(t)}$ against reference-chunk variability instead of raw asymptotic $p$-values, NannyML prevents sample-size inflation from triggering spurious alarms during Chunk 0–Chunk 3 while retaining high power to detect the post-4320 shift in Chunk 4–Chunk 8.

#### D. Reference-Calibrated `StandardDeviationThreshold` Mechanics

Rather than relying on heuristic constants (such as 0.10), NannyML treats the $K_{\text{ref}} = 6$ reference chunks as realizations of natural, in-control operational variance. For any metric $M_t \in \{\text{JSD}, W_1, D_{n,m}^{(t)}\}$ evaluated across reference chunks $r \in \{1, \dots, K_{\text{ref}}\}$:

$$
\mu_{\text{ref}} = \frac{1}{K_{\text{ref}}} \sum_{r=1}^{K_{\text{ref}}} M_r, \qquad \sigma_{\text{ref}} = \sqrt{\frac{1}{K_{\text{ref}}-1} \sum_{r=1}^{K_{\text{ref}}} (M_r - \mu_{\text{ref}})^2}
$$

$$
\tau_{\text{lower}} = \max\!\left(b_{\min},\, \mu_{\text{ref}} - 3\sigma_{\text{ref}}\right), \qquad \tau_{\text{upper}} = \min\!\left(b_{\max},\, \mu_{\text{ref}} + 3\sigma_{\text{ref}}\right)
$$

where $[b_{\min}, b_{\max}]$ denotes the mathematical domain of the metric (e.g., $[0, 1]$ for KS, $[0, \infty)$ for Wasserstein). An alert fires in chunk $C_t$ whenever $M_t > \tau_{\text{upper}}$ (or $M_t < \tau_{\text{lower}}$ for two-sided metrics).

- **Implication for Transition Detection (Chunk 4):** In Chunk 4 (320 unshifted rows + 680 shifted rows), the empirical distribution is a mixture $Q_4 = 0.32 P + 0.68 P_{\text{shifted}}$. Even this partial contamination pushes $M_4$ well beyond $\mu_{\text{ref}} + 3\sigma_{\text{ref}}$, allowing NannyML to localize the onset of drift to the exact 1,000-row window in which the regime change occurs.

### 2. Multivariate PCA Reconstruction Error (`DataReconstructionDriftCalculator`)

Univariate tests examine each marginal distribution $P(X_k)$ in isolation and are therefore blind to covariance shift — scenarios in which individual features stay within historical ranges while their joint relationships break down (e.g., high `MedInc` suddenly pairing with rural `Latitude` or unusually low `AveRooms`).

To capture joint structural drift across all $d = 8$ numerical features simultaneously, NannyML fits a standardized Principal Component Analysis (PCA) model exclusively on the reference partition $R$:

1. **Standardization:** Each feature vector $\mathbf{x}_i \in \mathbb{R}^d$ is centered and scaled using reference means $\boldsymbol{\mu}_R$ and standard deviations $\boldsymbol{\sigma}_R$:

```math
\mathbf{z}_i = \mathrm{diag}(\sigma_R)^{-1}(\mathbf{x}_i - \mu_R)
```

2. **Subspace Projection & Reconstruction:** Let $`\mathbf{W}_r \in \mathbb{R}^{d \times r}`$ denote the orthonormal matrix of the top $`r \lt d`$ eigenvectors of the reference correlation matrix $`\Sigma_R = \frac{1}{n_{\mathrm{ref}}} \mathbf{Z}_R^\top \mathbf{Z}_R`$
 (selected to retain a target variance ratio, e.g., 65%–80%). Projecting $\tilde{\mathbf{x}}_i$ onto the principal subspace and mapping back to $\mathbb{R}^d$ yields the low-rank reconstruction:

```math
\hat{z}_i = \mathbf{z}_i \mathbf{W}_r \mathbf{W}_r^\top
```

3. **Chunk-Level Euclidean Reconstruction Error:** The residual vector $\mathbf{e}_i = \tilde{\mathbf{x}}_i - \hat{\mathbf{x}}_i = \tilde{\mathbf{x}}_i (\mathbf{I}_d - \mathbf{W}_r \mathbf{W}_r^\top)$ lies strictly in the orthogonal complement (minor-component subspace) of the reference data manifold. Averaging its Euclidean norm across chunk $C_t$ gives:

```math
E_{\mathrm{rec}}(C_t) = \frac{1}{\lvert C_t \rvert} \sum_{\mathbf{x}_i \in C_t} \left\lVert \mathbf{z}_i - \hat{z}_i \right\rVert_2
```

#### Statistical Implications in Project 44

- **Geometric Interpretation:** The top $r$ principal components span the low-dimensional hyperplane where reference California Housing observations naturally concentrate (capturing spatial-economic correlations such as coastal `Longitude`/`Latitude` co-varying with `MedInc` and `HouseAge`). Any observation conforming to the reference correlation structure has a small orthogonal residual $\lVert \mathbf{e}_i \rVert_2$.

---

# IV. Implementation

## 1. Environment & Dependency Specification (`requirements.txt`)

To guarantee compatibility between `nannyml` (`0.13.x`), `lightgbm`, `scikit-learn`, and `pandas` (preventing `pandas 3.x` breaking changes across MLOps libraries), dependencies are strictly pinned:

```text
nannyml>=0.13.0,<0.14.0
pandas>=2.0.0,<3.0.0
numpy>=1.24.0,<3.0.0
scipy>=1.10.0,<2.0.0
scikit-learn>=1.3.0,<2.0.0
lightgbm>=4.0.0
ipykernel>=6.25.0
```

## 2. Airflow DAG Discovery Hygiene (`dags/.airflowignore`)

Because Airflow 2.x evaluates `.airflowignore` using Python regular expressions by default, we explicitly exclude Jupyter checkpoint folders, Python bytecode caches, and temporary editor files before launching the container stack:

```text
# Jupyter Notebook Checkpoints
\.ipynb_checkpoints/
.*-checkpoint\.py$

# Python Cache & Compiled Artifacts
__pycache__/
.*\.py[cod]$

# Temporary Editor & OS Files
\.DS_Store
Thumbs\.db
.*\.swp$
.*\.bak$
```

## 3. Podman Compose Infrastructure (`podman/compose.yaml`)

We deploy a four-container stack (`postgres:16-alpine` plus `airflow-init`, `airflow-scheduler`, and `airflow-webserver` built on `apache/airflow:2.10.2-python3.12`) using `LocalExecutor` and explicit long-syntax Windows bind mounts (`type: bind`):

```yaml
services:
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: airflow
      POSTGRES_PASSWORD: airflow
      POSTGRES_DB: airflow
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
      _PIP_ADDITIONAL_REQUIREMENTS: "nannyml>=0.13.0,<0.14.0 pandas>=2.0.0,<3.0.0 scikit-learn scipy"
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
      _PIP_ADDITIONAL_REQUIREMENTS: "nannyml>=0.13.0,<0.14.0 pandas>=2.0.0,<3.0.0 scikit-learn scipy"
    volumes:
      - type: bind
        source: D:/NannyML_Tests/nannyml-poc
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
      _PIP_ADDITIONAL_REQUIREMENTS: "nannyml>=0.13.0,<0.14.0 pandas>=2.0.0,<3.0.0 scikit-learn scipy"
    volumes:
      - type: bind
        source: D:/NannyML_Tests/nannyml-poc
        target: /opt/project
    ports:
      - "8080:8080"
    command: webserver
```

### Architectural Highlights of the Compose Stack

```text
[ postgres:16-alpine ] ──(healthcheck: pg_isready)──▶ [ airflow-init ]
                                                            │
                                           (service_completed_successfully)
                                                            │
                     ┌──────────────────────────────────────┴──────────────────────────────────────┐
                     ▼                                                                             ▼
        [ airflow-scheduler ]                                                         [ airflow-webserver ]
  (LocalExecutor, /opt/project/dags)                                           (UI on localhost:8080, /opt/project)
  (Bind mount: D:/NannyML_Tests/nannyml-poc)                                   (Bind mount: D:/NannyML_Tests/nannyml-poc)
```

* **Pinned Runtime Dependencies:** Unlike Project 43's unpinned `_PIP_ADDITIONAL_REQUIREMENTS`, pinning `nannyml>=0.13.0,<0.14.0 pandas>=2.0.0,<3.0.0` prevents upstream `pandas 3.x` import breakages during container startup.
* **Reduced Host Port Exposure:** PostgreSQL (`postgres:16-alpine`) remains internal to the Podman Compose network without publishing port `5432` to the Windows host, while `airflow-webserver` exposes `8080:8080`.

## 4. Pythonic Implementation (`nannyml_job.py`)

```python
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nannyml as nml
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor

CHUNK_SIZE = 1000
UNIVARIATE_METHODS = ["jensen_shannon", "wasserstein", "kolmogorov_smirnov"]


def load_demo_datasets_with_predictions() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Loads California Housing, fits a baseline regressor, and creates Reference vs. Analysis slices."""
    housing = fetch_california_housing(as_frame=True)
    df: pd.DataFrame = housing.frame.copy()
    df["timestamp"] = pd.date_range(start="2026-01-01", periods=len(df), freq="1h")

    feature_cols = [c for c in housing.feature_names]
    target_col = "MedHouseVal"

    # 1. Train split (first 6,000 rows), Reference split (next 6,000 rows), Analysis split (remaining rows)
    train_df = df.iloc[:6000].copy()
    ref_df = df.iloc[6000:12000].reset_index(drop=True)
    ana_df = df.iloc[12000:].reset_index(drop=True)

    model = HistGradientBoostingRegressor(max_depth=5, random_state=42)
    model.fit(train_df[feature_cols], train_df[target_col])

    ref_df["y_pred"] = model.predict(ref_df[feature_cols])

    # 2. Inject covariate shift in the second half of the analysis window
    drift_start = len(ana_df) // 2
    ana_df.loc[drift_start:, "MedInc"] = ana_df.loc[drift_start:, "MedInc"] * 1.40 + 1.1
    ana_df.loc[drift_start:, "Latitude"] = ana_df.loc[drift_start:, "Latitude"] + 1.5
    ana_df.loc[drift_start:, "HouseAge"] = np.clip(ana_df.loc[drift_start:, "HouseAge"] * 1.25, 1, 52)

    ana_df["y_pred"] = model.predict(ana_df[feature_cols])
    # Simulate production setting where ground truth is unavailable in analysis window
    ana_df = ana_df.drop(columns=[target_col])

    return ref_df, ana_df, feature_cols


def _run_nannyml_calculators(
    ref_df: pd.DataFrame,
    ana_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Fits and runs UnivariateDriftCalculator, DataReconstructionDriftCalculator, and DLE."""
    udc = nml.UnivariateDriftCalculator(
        column_names=feature_cols,
        timestamp_column_name="timestamp",
        continuous_methods=UNIVARIATE_METHODS,
        chunk_size=CHUNK_SIZE,
    )
    udc.fit(ref_df)
    uni_res = udc.calculate(ana_df)

    pca_calc = nml.DataReconstructionDriftCalculator(
        column_names=feature_cols,
        timestamp_column_name="timestamp",
        chunk_size=CHUNK_SIZE,
    )
    pca_calc.fit(ref_df)
    pca_res = pca_calc.calculate(ana_df)

    dle = nml.DLE(
        feature_column_names=feature_cols,
        y_pred="y_pred",
        y_true="MedHouseVal",
        timestamp_column_name="timestamp",
        metrics=["rmse", "mae"],
        chunk_size=CHUNK_SIZE,
    )
    dle.fit(ref_df)
    dle_res = dle.calculate(ana_df)

    return {"univariate": uni_res, "pca": pca_res, "dle": dle_res}


def write_markdown_report(
    output_path: Path,
    ref_df: pd.DataFrame,
    ana_df: pd.DataFrame,
    feature_cols: list[str],
    results: dict[str, Any],
) -> Path:
    """Serializes NannyML chunk results (DLE, Multivariate PCA, Univariate Drift) into a Markdown report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    dle_df = results["dle"].filter(period="analysis").to_df()
    pca_df = results["pca"].filter(period="analysis").to_df()
    uni_df = results["univariate"].filter(period="analysis").to_df()

    lines: list[str] = [
        "# NannyML Drift & Performance Estimation Report (Project 44 PoC)",
        "",
        f"- **Created (UTC):** {now_utc}",
        f"- **NannyML Version:** `{nml.__version__}`",
        "- **Dataset:** `sklearn.datasets.fetch_california_housing` (chronologically chunked)",
        f"- **Reference Rows:** {len(ref_df)} | **Analysis Rows:** {len(ana_df)} | **Chunk Size:** {CHUNK_SIZE}",
        f"- **Analysis Chunks:** {len(dle_df)}",
        "",
        "## 1. Direct Loss Estimation (DLE) — Label-Free Performance Estimation",
        "",
        "| Chunk | Start | End | Est. RMSE | RMSE Alert | Est. MAE | MAE Alert |",
        "|---|---|---|---:|---|---:|---|",
    ]

    for _, row in dle_df.iterrows():
        c_key = row[("chunk", "key")]
        c_start = str(row[("chunk", "start_date")])[:16]
        c_end = str(row[("chunk", "end_date")])[:16]
        rmse_val = row[("rmse", "value")]
        rmse_alert = "Yes" if bool(row[("rmse", "alert")]) else "No"
        mae_val = row[("mae", "value")]
        mae_alert = "Yes" if bool(row[("mae", "alert")]) else "No"
        lines.append(
            f"| `{c_key}` | {c_start} | {c_end} | {rmse_val:.4f} | {rmse_alert} | {mae_val:.4f} | {mae_alert} |"
        )

    lines.extend([
        "",
        "## 2. Multivariate Drift (PCA Data Reconstruction Error)",
        "",
        "| Chunk | Reconstruction Error | Lower Threshold | Upper Threshold | Drift Alert |",
        "|---|---:|---:|---:|---|",
    ])

    for _, row in pca_df.iterrows():
        c_key = row[("chunk", "key")]
        rec_err = row[("reconstruction_error", "value")]
        low_th = row[("reconstruction_error", "lower_threshold")]
        up_th = row[("reconstruction_error", "upper_threshold")]
        alert = "Yes" if bool(row[("reconstruction_error", "alert")]) else "No"
        lines.append(f"| `{c_key}` | {rec_err:.4f} | {low_th:.4f} | {up_th:.4f} | {alert} |")

    lines.extend([
        "",
        "## 3. Univariate Drift Summary (Drifted Chunks per Feature & Method)",
        "",
        "| Feature | `jensen_shannon` (Alerts / Max) | `wasserstein` (Alerts / Max) | `kolmogorov_smirnov` (Alerts / Max) |",
        "|---|---:|---:|---:|",
    ])

    n_chunks = len(uni_df)
    for col in feature_cols:
        cells = []
        for method in UNIVARIATE_METHODS:
            alerts = int(uni_df[(col, method, "alert")].sum())
            max_val = float(uni_df[(col, method, "value")].max())
            cells.append(f"{alerts}/{n_chunks} (max: {max_val:.4f})")
        lines.append(f"| `{col}` | " + " | ".join(cells) + " |")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_nannyml_job(output_file: str | Path = "outputs/nannyml_report.md") -> Path:
    ref_df, ana_df, feature_cols = load_demo_datasets_with_predictions()
    results = _run_nannyml_calculators(ref_df, ana_df, feature_cols)
    return write_markdown_report(Path(output_file), ref_df, ana_df, feature_cols, results)


if __name__ == "__main__":
    out = run_nannyml_job()
    print(f"Report written to: {out.resolve()}")
```

### Technical Explanation & Interpretation of `nannyml_job.py` (Project 44)

This Python script (`nannyml_job.py`) serves as the **decoupled statistical monitoring and performance estimation core** for **Project 44**. Designed to be executed identically by both the interactive Jupyter notebook (`NannyML_Tests.ipynb`) and the containerized Apache Airflow DAG (`dags/nannyml_dag.py`), it simulates an end-to-end production ML lifecycle on the California Housing dataset—complete with chronological chunking, synthetic covariate shift injection, label-free error estimation, and Markdown report generation.

#### 1. Architectural Data Flow

The module is structured into four single-responsibility functions orchestrated by `run_nannyml_job()`:

```text
[ load_demo_datasets_with_predictions() ]
  ├── Fetch California Housing (20,640 rows) & assign hourly timestamps
  ├── 3-Way Chronological Split:
  │     ├── Train (rows 0..5,999)      -> Fit HistGradientBoostingRegressor
  │     ├── Reference (6,000..11,999)  -> Generate out-of-sample y_pred + retain y_true
  │     └── Analysis (12,000..20,639)  -> Inject drift at midpoint (row 4,320) & drop y_true
  ▼
[ _run_nannyml_calculators() ] (chunk_size = 1000)
  ├── UnivariateDriftCalculator         -> jensen_shannon, wasserstein, kolmogorov_smirnov
  ├── DataReconstructionDriftCalculator -> Multivariate PCA reconstruction error
  └── DLE (Direct Loss Estimation)      -> Label-free RMSE & MAE estimation
  ▼
[ write_markdown_report() ]
  └── Extract MultiIndex DataFrames (.filter(period="analysis").to_df())
      and serialize 3 diagnostic tables to outputs/nannyml_report.md
```

##### Mermaid Pipeline Diagram

```mermaid
flowchart LR
    A[California Housing Dataset<br/>20,640 Rows + Hourly Timestamps] --> B{3-Way Chronological Split}
    B -->|Rows 0..5,999| C[Train HistGradientBoostingRegressor<br/>max_depth=5]
    B -->|Rows 6,000..11,999| D[Reference Window<br/>Out-of-Sample y_pred + y_true]
    B -->|Rows 12,000..20,639| E[Analysis Stream<br/>Shift at Index 4,320 + Drop y_true]
    C --> D
    C --> E
    D -->|Fit & Calibrate| F[UnivariateDriftCalculator<br/>JSD / Wasserstein / KS]
    D -->|Fit & Calibrate| G[DataReconstructionDriftCalculator<br/>PCA Reconstruction Error]
    D -->|Fit & Calibrate| H[Direct Loss Estimation - DLE<br/>Label-Free RMSE & MAE]
    E -->|Calculate Chunk Size = 1000| F
    E -->|Calculate Chunk Size = 1000| G
    E -->|Calculate Chunk Size = 1000| H
    F --> I[write_markdown_report<br/>MultiIndex Extraction]
    G --> I
    H --> I
    I --> J[outputs/nannyml_report.md]
```

#### 2. Step-by-Step Code Breakdown

##### A. Dataset Partitioning & Anti-Leakage Design (`load_demo_datasets_with_predictions`)

A critical MLOps detail in this function is the **strict three-way split** of the 20,640 California Housing records:

1. **Synthetic Timeline (`timestamp`):** Because `fetch_california_housing` lacks native timestamps, the script attaches an hourly `pd.date_range` starting at `2026-01-01`. This enables NannyML's time-aware chunking and start/end date reporting.
2. **Model Training (`train_df`, rows `0`–`5,999`):** Fits a `HistGradientBoostingRegressor(max_depth=5, random_state=42)` exclusively on the first 6,000 rows.
3. **Calibrated Reference Window (`ref_df`, rows `6,000`–`11,999`):** Kept strictly separate from `train_df` so that `ref_df["y_pred"]` reflects realistic **out-of-sample validation errors** rather than artificially low in-sample training residuals. Both `y_pred` and `MedHouseVal` (`y_true`) are retained here to calibrate NannyML's drift thresholds and `DLE` error meta-learner.
4. **Simulated Production Stream (`ana_df`, rows `12,000`–`20,639`, 8,640 rows):**
   * **Pre-Shift Baseline (`0`–`4,319`):** Unmodified data representing normal production operation across `Chunk 0`–`Chunk 3` and the first 320 rows of `Chunk 4`.
   * **Synthetic Covariate Shift (`4,320`–`8,639`):** Injects simultaneous shifts across three features:
     * `MedInc`: Affine scaling (`* 1.40 + 1.1`) simulating strong income inflation.
     * `Latitude`: Spatial translation (`+ 1.5°`) shifting observations northward.
     * `HouseAge`: Multiplicative aging (`* 1.25`) bounded via `np.clip(..., 1, 52)` to respect the dataset's physical census cap of 52 years.
   * **Ground-Truth Removal (`drop(columns=[target_col])`):** Explicitly drops `MedHouseVal` from `ana_df` to enforce a true **label-free production simulation**—proving that all downstream calculators operate without access to `y_true`.

```text
|<--- 6,000 rows --->|<--- 6,000 rows --->|<------------ 8,640 rows (9 Chunks @ 1,000) ------------>|
[     train_df      ][      ref_df       ][  ana_df (Pre-Shift: 0..4319)  ][  ana_df (Shifted: 4320..8639)  ]
  Fit Regressor        Calibrate NannyML    Chunks 0..3 + 320 of Chunk 4     680 of Chunk 4 + Chunks 5..8
  (y_true used)        (y_true + y_pred)    (y_true dropped)                 (y_true dropped, drift injected)
```

##### B. Multi-Layer NannyML Evaluation (`_run_nannyml_calculators`)

All three calculators share `chunk_size=1000` and `timestamp_column_name="timestamp"`, partitioning the 8,640 analysis rows into **9 sequential chunks** (8 full chunks of 1,000 rows plus 1 trailing chunk of 640 rows) and following NannyML's `.fit(ref_df)` $\rightarrow$ `.calculate(ana_df)` lifecycle:

* **`UnivariateDriftCalculator`:** Evaluates each of the 8 numerical features independently across three complementary statistical distances (`jensen_shannon`, `wasserstein`, and `kolmogorov_smirnov`), automatically calibrating alert thresholds ($\mu_{\text{ref}} \pm 3\sigma_{\text{ref}}$) from the 6 reference chunks.
* **`DataReconstructionDriftCalculator`:** Fits PCA on the standardized reference features and measures chunk-level Euclidean reconstruction error on `ana_df`, capturing joint correlation shifts across features in a single multivariate signal.
* **`DLE` (Direct Loss Estimator):** Trains an internal gradient-boosted loss estimator on `(feature_cols, y_pred)` $\mapsto$ `(y_true - y_pred)^2` and `|y_true - y_pred|` using `ref_df`, then estimates chunk-level `rmse` and `mae` on the unlabeled `ana_df`.

##### C. MultiIndex Result Parsing & Markdown Serialization (`write_markdown_report`)

NannyML's `.to_df()` returns DataFrames with **hierarchical tuple column headers** (`MultiIndex`), which `write_markdown_report()` unpacks cleanly after filtering out reference chunks via `.filter(period="analysis")`:

* **DLE Table:** Indexes tuples such as `("chunk", "key")`, `("rmse", "value")`, and `("rmse", "alert")` to tabulate estimated RMSE/MAE and alert flags per time window.
* **PCA Table:** Extracts `("reconstruction_error", "value")`, `("reconstruction_error", "lower_threshold")`, `("reconstruction_error", "upper_threshold")`, and `("reconstruction_error", "alert")` to expose the exact reference-calibrated control limits alongside each chunk's error.
* **Univariate Summary Matrix:** Iterates over `feature_cols` and `UNIVARIATE_METHODS`, indexing 3-level tuples `(col, method, "alert")` and `(col, method, "value")` to summarize how many chunks triggered alerts (`alerts/n_chunks`) and the peak divergence (`max_val`) per feature.

#### 3. Summary Matrix of Functions & Responsibilities

| Function | Inputs | Outputs | Core MLOps Role |
|---|---|---|---|
| `load_demo_datasets_with_predictions()` | None (fetches `fetch_california_housing`) | `ref_df`, `ana_df`, `feature_cols` | Enforces leakage-free 3-way split, trains baseline regressor, injects post-midpoint drift, and drops `y_true` in production slice. |
| `_run_nannyml_calculators()` | `ref_df`, `ana_df`, `feature_cols` | `dict` (`univariate`, `pca`, `dle`) | Fits NannyML estimators on reference data and evaluates chunked drift & label-free loss on analysis stream. |
| `write_markdown_report()` | `output_path`, DataFrames, `results` | `Path` (`outputs/nannyml_report.md`) | Unpacks MultiIndex DataFrames into three human-readable Markdown diagnostic tables. |
| `run_nannyml_job()` | `output_file` (default: `outputs/nannyml_report.md`) | `Path` to written report | Orchestrates end-to-end execution for both Jupyter notebook cells and Airflow `PythonOperator`. |

#### 4. Key Engineering Strengths & Subtle Caveats

* **Leakage-Free Calibration:** Separating `train_df` (`0:6000`) from `ref_df` (`6000:12000`) prevents `DLE` from underestimating baseline production RMSE—a common pitfall when reference sets overlap with model training data.
* **Physical Domain Preservation (`np.clip`):** Clipping `HouseAge` to `[1, 52]` prevents synthetic shift from generating impossible feature values while still distorting the upper tail of the age distribution.
* **Trailing Partial Chunk Behavior (`Chunk 8`):** Because 8,640 rows is not an exact multiple of `CHUNK_SIZE = 1000`, the final chunk (`Chunk 8`) contains 640 rows. Smaller chunk sample sizes exhibit slightly higher sampling variance on empirical CDF and reconstruction metrics, which is worth noting when interpreting boundary values in `Chunk 8`.
* **Static Demo Coupling:** For production air-gapped deployment, `load_demo_datasets_with_predictions()` should be parameterized to ingest external reference/analysis Parquet or database tables rather than generating synthetic shifts in-memory.


## 5. Airflow DAG Implementation (`dags/nannyml_dag.py`)

```python
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# Add nannyml-poc project root to sys.path so nannyml_job is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _execute_nannyml_job() -> str:
    from nannyml_job import run_nannyml_job

    output_file = PROJECT_ROOT / "outputs" / "nannyml_report.md"
    written_path = run_nannyml_job(output_file=output_file)
    return str(written_path.resolve())


with DAG(
    dag_id="nannyml_drift_and_perf_poc",
    description="Executes the NannyML chunk-based drift & DLE performance estimation job and writes the Markdown report.",
    start_date=datetime(2026, 12, 14, tzinfo=timezone.utc),
    schedule=None,  # Triggered manually via Airflow UI, CLI, or notebook
    catchup=False,
    tags=["nannyml", "drift", "dle", "poc", "metric_report"],
) as dag:
    run_nannyml_task = PythonOperator(
        task_id="run_nannyml_drift_and_dle_report",
        python_callable=_execute_nannyml_job,
    )
```

### Technical Explanation & Interpretation of `dags/nannyml_dag.py` (Project 44)

This DAG definition file (`dags/nannyml_dag.py`) serves as the **lightweight orchestration wrapper** connecting **Apache Airflow (`2.10.2`)** to the standalone statistical monitoring engine (`nannyml_job.py`). Designed for clean separation between workflow scheduling and data-science execution, it defines a single-task pipeline (`nannyml_drift_and_perf_poc`) that delegates drift detection and label-free performance estimation to `run_nannyml_job()` via a `PythonOperator` and persists the resulting Markdown report to `outputs/nannyml_report.md`.

#### 1. Two-Phase Execution Architecture (Parse Time vs. Run Time)

A core Airflow engineering best practice implemented in `nannyml_dag.py` is the strict separation between **lightweight DAG parsing** (executed repeatedly by the scheduler and webserver every few seconds) and **heavy statistical computation** (executed strictly when a DAG run is triggered):

```text
[ Phase 1: DAG Bag Parsing (Scheduler & Webserver Polling) ]
  ├── Top-level imports: sys, datetime, timezone, Path, DAG, PythonOperator
  ├── Resolve PROJECT_ROOT = Path(__file__).resolve().parent.parent (/opt/project)
  ├── Prepend PROJECT_ROOT to sys.path (idempotently)
  └── Register DAG("nannyml_drift_and_perf_poc") + PythonOperator metadata
          │
          ▼  (Triggered manually via UI, CLI, or Notebook)
[ Phase 2: Worker Task Execution (_execute_nannyml_job) ]
  ├── Lazy import: from nannyml_job import run_nannyml_job
  ├── Target path: output_file = PROJECT_ROOT / "outputs" / "nannyml_report.md"
  ├── Execute run_nannyml_job(output_file=output_file) (~7.2s runtime)
  └── Return str(written_path.resolve()) -> Pushed to Airflow XCom ("return_value")
```

##### Mermaid Orchestration Diagram

```mermaid
flowchart LR
    A[Airflow Scheduler / Webserver<br/>Scans /opt/project/dags] -->|Ignores .ipynb_checkpoints<br/>via .airflowignore| B[Parses nannyml_dag.py<br/>Lightweight Metadata Only]
    B --> C{Manual Trigger<br/>UI / CLI / Notebook}
    C --> D[LocalExecutor Worker<br/>run_nannyml_drift_and_dle_report]
    D -->|Lazy Import| E[nannyml_job.py<br/>run_nannyml_job]
    E --> F[Writes Report<br/>/opt/project/outputs/nannyml_report.md]
    F -->|Bind-Mounted Volume| G[Windows 11 Host<br/>D:\NannyML_Tests\nannyml-poc\outputs\nannyml_report.md]
    D -->|Return Path String| H[(Airflow Metadata DB<br/>XCom return_value)]
```

#### 2. Line-by-Line & Component Breakdown

##### A. Dynamic Project Root Resolution & `sys.path` Injection
```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
```
* **Relative Path Anchor:** Because `nannyml_dag.py` resides at `<project_root>/dags/nannyml_dag.py`, `.resolve().parent` points to `<project_root>/dags` and `.parent.parent` resolves to `<project_root>`.
* **Cross-Environment Portability:** Inside the Podman container, `D:/NannyML_Tests/nannyml-poc` is bind-mounted to `/opt/project`, so `PROJECT_ROOT` resolves cleanly to `/opt/project` without hardcoding OS-specific drive letters.
* **Idempotent Path Guard:** Checking `if str(PROJECT_ROOT) not in sys.path:` prevents duplicate entries from accumulating across repeated scheduler parse cycles in long-lived worker processes.
* **Why `.airflowignore` Matters:** As uncovered in Project 43, if Jupyter saves a checkpoint at `dags/.ipynb_checkpoints/nannyml_dag-checkpoint.py`, `.parent.parent` resolves to `dags/` instead of `/opt/project`, breaking `import nannyml_job`. Excluding `.ipynb_checkpoints` via `dags/.airflowignore` guarantees `PROJECT_ROOT` always anchors at `/opt/project`.

##### B. Lazy Task Callable & XCom Artifact Reporting (`_execute_nannyml_job`)
```python
def _execute_nannyml_job() -> str:
    from nannyml_job import run_nannyml_job

    output_file = PROJECT_ROOT / "outputs" / "nannyml_report.md"
    written_path = run_nannyml_job(output_file=output_file)
    return str(written_path.resolve())
```
* **Lazy Import Optimization:** Importing `nannyml_job` (which loads `nannyml`, `pandas`, `numpy`, and `scikit-learn`) *inside* `_execute_nannyml_job()` keeps DAG parsing sub-second and isolates the Airflow scheduler from heavy ML library memory overhead.
* **Host-Synced Output Artifact:** Writing to `PROJECT_ROOT / "outputs" / "nannyml_report.md"` (`/opt/project/outputs/nannyml_report.md`) automatically persists the report onto the Windows 11 host filesystem through the Podman bind mount.
* **XCom Auditability:** Returning `str(written_path.resolve())` instructs Airflow's `PythonOperator` to push `"/opt/project/outputs/nannyml_report.md"` into XCom under `return_value`, providing verifiable lineage in the Airflow UI **XCom** tab.

##### C. DAG Configuration & Scheduling Semantics
```python
with DAG(
    dag_id="nannyml_drift_and_perf_poc",
    description="Executes the NannyML chunk-based drift & DLE performance estimation job and writes the Markdown report.",
    start_date=datetime(2026, 12, 14, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    tags=["nannyml", "drift", "dle", "poc", "metric_report"],
) as dag:
```
* **Timezone-Aware `start_date`:** Explicitly specifying `tzinfo=timezone.utc` eliminates naive-datetime ambiguity across scheduler nodes and aligns timestamps with UTC logs and report headers—an upgrade over Project 43's naive `datetime`.
* **On-Demand Execution (`schedule=None`, `catchup=False`):** Disables cron scheduling and historical backfills so the PoC runs deterministically when triggered via the Airflow UI, `airflow dags trigger`, or Jupyter notebook subprocess calls.
* **UI Filtering (`tags`):** Categorizes the workflow under `nannyml`, `drift`, `dle`, `poc`, and `metric_report` for rapid discovery in multi-DAG Airflow deployments.

#### 3. Summary Matrix of DAG Properties

| Attribute / Component | Configured Value | Operational Purpose |
|---|---|---|
| `dag_id` | `"nannyml_drift_and_perf_poc"` | Unique Airflow identifier used across UI, CLI triggers, and log directories. |
| `task_id` | `"run_nannyml_drift_and_dle_report"` | Single `PythonOperator` task executing `_execute_nannyml_job` (~7.2s duration). |
| `start_date` | `2026-12-14T00:00:00+00:00` | Explicit UTC-aware anchor date preventing timezone drift. |
| `schedule` / `catchup` | `None` / `False` | Manual/API-driven execution without unintended historical backfill runs. |
| `PROJECT_ROOT` | `Path(__file__).resolve().parent.parent` | Resolves `/opt/project` inside Podman regardless of working directory. |
| XCom `return_value` | `"/opt/project/outputs/nannyml_report.md"` | Confirms exact output artifact path in Airflow metadata database after task completion. |

#### 4. Production Hardening Recommendations for Air-Gapped Environments

1. **Run-Scoped Report Versioning:** Currently, repeated triggers overwrite `outputs/nannyml_report.md`. Passing Airflow template context (e.g., `output_file = PROJECT_ROOT / "outputs" / f"nannyml_report_{context['ds_nodash']}.md"`) preserves historical audit snapshots alongside a `latest` report.
2. **Failure Retries & Alerting:** Adding `default_args={"retries": 1, "retry_delay": timedelta(minutes=2)}` and an `on_failure_callback` improves resilience against transient I/O or database hiccups in production.
3. **Downstream Drift Alert Branching:** Extending the DAG with a `BranchPythonOperator` or `ShortCircuitOperator` that inspects `nannyml_report.md` (or an XCom alert summary) enables automated email/webhook notifications or model retraining triggers whenever `DLE` RMSE or multivariate PCA alerts fire.

---

# V. Running Instructions, UI Walkthrough & Verified Execution Telemetry

## 1. Step-by-Step Operational Runbook

1. **Create `.airflowignore` & Start Podman Compose Stack:**
   ```powershell
   $lines = @(
       "# Jupyter Notebook Checkpoints",
       "\.ipynb_checkpoints/",
       ".*-checkpoint\.py$",
       "",
       "# Python Cache",
       "__pycache__/",
       ".*\.py[cod]$"
   )
   [System.IO.File]::WriteAllLines("D:\NannyML_Tests\nannyml-poc\dags\.airflowignore", $lines)

   podman machine start
   cd D:\NannyML_Tests\nannyml-poc
   podman-compose -f .\podman\compose.yaml config
   podman-compose -f .\podman\compose.yaml up -d
   ```

2. **Verify Container Health & Initialization:**
   ```powershell
   podman ps -a
   podman logs -f podman_airflow-init_1
   ```
   The container initialization audit log confirms clean database migration (`cli_migratedb` at `22:21:23` / `22:21:34 UTC`), idempotent admin user creation (`cli_users_create` for `admin` / `Local Admin`), database health checks (`cli_check`), and clean startup of `airflow-scheduler` (`22:24:08 UTC`, host `f279e0eeadce`) and `airflow-webserver` (`22:24:20 UTC`, host `63d5906a1a67`).

3. **Authenticate in the Airflow Localhost UI (`http://127.0.0.1:8080`):**
   Navigate to `http://127.0.0.1:8080/login/` and sign in with `admin` / `admin`.

   ![fig1](Figures/fig1.png)

4. **Enable & Trigger `nannyml_drift_and_perf_poc`:**
   On the **DAGs** dashboard, `nannyml_drift_and_perf_poc` (`owner: airflow`, tags: `dle`, `drift`, `metric_report`, `nannyml`, `poc`, `Schedule: None`) appears initially in `Paused` state (`21:13 UTC`). Unpausing the DAG (`22:24:54 UTC`) and clicking **Trigger DAG** launches run `manual__2026-12-14T22:25:03.321546+00:00`.

   ![fig2](Figures/fig2.png)

   ![fig3](Figures/fig3.png)

5. **Inspect DAG Details, Graph & Task Instance Execution Duration:**
   * **DAG Summary & File Location (`Details` Tab):** Verifies `Fileloc: /opt/project/dags/nannyml_dag.py`, `Has import errors: false`, `Is active: true`, `Catchup: false`, `Timezone: UTC`, and `Total Runs Displayed: 1` (`Total success: 1`, `Max/Mean/Min Run Duration: 00:00:08`).

   ![fig4](Figures/fig4_1.png)

   ![fig5](Figures/fig4_2.png)

   * **Graph & Task Instance Duration (`Graph` & `Task Duration` Views):** Confirms single-node `PythonOperator` execution (`run_nannyml_drift_and_dle_report`) with `Trigger Rule: all_success`, a median queued duration of **`0.22s`**, and a median total execution duration of **`7.18s`** (`22:25:04` to `22:25:11 UTC`).

   ![fig6](Figures/fig5.png)

   ![fig6](Figures/fig7.png)

6. **Verify Job List, Cluster Activity & Audit Event Logs:**
   * **List Job & Cluster Activity (`Browse -> Jobs` & `Cluster Activity`):** Confirms `SchedulerJob` (`Id 1`, `running`, `Executor Class` / `Hostname: f279e0eeadce`, `Unixname: airflow`) and `LocalTaskJob` (`Id 2`, `nannyml_drift_and_perf_poc`, `success`, `22:25:04` $
ightarrow$ `22:25:11 UTC`), with `MetaDatabase: HEALTHY`, `Scheduler: HEALTHY`, `1` unpaused DAG, and `100%` green donut rings across DAG Run States (`success`), DAG Run Types (`manual`), and Task Instance States (`success`).

   ![fig7](Figures/fig9.png)

   ![fig8](Figures/fig10.png)

   * **Event Log Audit Trail (`Browse -> Logs` & Task `Event Log`):** Traces every lifecycle event chronologically (`paused: false` $
ightarrow$ `trigger` $
ightarrow$ `cli_task_run` $
ightarrow$ `running` $
ightarrow$ `success` at `2026-12-14, 22:25:11 UTC`), while `outputs/nannyml_report.md` is persisted cleanly on the Windows host.

   ![fig9](Figures/fig8.png)

   ![fig10](Figures/fig11.png)

7. **Clean Shutdown:**
   ```powershell
   podman-compose -f .\podman\compose.yaml down
   podman machine stop
   ```

## 2. Analytical Expectations, Execution Dynamics & Benchmark Comparison (NannyML vs. EvidentlyAI)

### A. Multi-Regime Temporal Mechanics Across the California Housing Stream

Partitioning the `fetch_california_housing` dataset ($20,640$ total rows) into a $6,000$-row model training split (`rows 0–5999`), a $6,000$-row calibrated reference window (`rows 6000–11999`), and an $8,640$-row production analysis stream (`rows 12000–20639`) divided into **$9$ sequential chunks** (`chunk_size = 1000`, with synthetic covariate shift injected starting at relative index `4320` inside `Chunk 4` across `MedInc`, `Latitude`, and `HouseAge`) reveals how NannyML decomposes distributional and predictive behavior over time:

| Analysis Window | Chunks | Expected Univariate Behavior (`JS` / `Wasserstein` / `KS`) | Expected Multivariate PCA Behavior (`DataReconstructionDriftCalculator`) | Expected `DLE` Behavior (Label-Free `RMSE` & `MAE`) |
| --- | --- | --- | --- | --- |
| **Pre-Shift Baseline** | `Chunk 0` – `Chunk 3` (`4,000` rows) | Marginal distances (`jensen_shannon`, `wasserstein`) fluctuate within reference-calibrated $\mu_{\text{ref}} \pm 3\sigma_{\text{ref}}$ bounds; localized natural geographic variation may trigger isolated KS p-value sensitivity without sustained multi-method consensus (`Alert = No` on primary divergence metrics). | Standardized feature vectors project cleanly onto the top reference principal components; chunk reconstruction error $E_{\text{rec}}(C_t)$ remains bounded between lower and upper reference thresholds (`Alert = No`). | Auxiliary meta-learner predicts `RMSE` and `MAE` closely aligned with reference baseline residuals (`RMSE Alert = No`, `MAE Alert = No`), confirming model stability prior to covariate shift. |
| **Transition Boundary** | `Chunk 4` ($320$ unshifted + $680$ shifted rows) | Sharp inflection point: `MedInc` ($\times 1.40 + 1.1$), `Latitude` ($+1.5$), and `HouseAge` ($\times 1.25$) breach upper statistical thresholds simultaneously across Jensen-Shannon, Wasserstein, and KS (`Alert = Yes`). | Joint covariance structure between income, coastal latitude, and housing age breaks down, driving $E_{\text{rec}}(C_4)$ abruptly above the upper control limit (`Alert = Yes`). | Estimated `RMSE` and `MAE` exhibit a step-change increase as observations move into extrapolated feature regions where the `HistGradientBoostingRegressor` incurs higher expected error. |
| **Post-Shift Regime** | `Chunk 5` – `Chunk 8` (`4,640` rows) | Persistent multi-metric drift alerts (`Alert = Yes`) on `MedInc`, `Latitude`, and `HouseAge` across every remaining chunk, whereas unshifted structural ratios (`AveBedrms`, `AveOccup`) remain anchored within baseline tolerances (`Alert = No`). | Sustained multivariate drift alert (`Alert = Yes`) across all post-shift chunks, demonstrating that the joint feature manifold remains outside the reference distribution. | `DLE` continuously flags degraded model accuracy (`RMSE Alert = Yes`, `MAE Alert = Yes`) across `Chunk 5`–`Chunk 8` without requiring a single ground-truth `MedHouseVal` label. |

### B. Why Three-Pillar Triangulation Outperforms Single-Metric Monitoring

1. **Isolating True Structural Shift from Large-Sample Hypothesis Sensitivity:**
   As observed in Project 43, two-sample Kolmogorov-Smirnov (`KS`) tests possess extreme statistical power when sample sizes reach $10^3$–$10^4$ rows per window, frequently yielding $p < 0.05$ on minor empirical fluctuations. By pairing `kolmogorov_smirnov` with bounded **Jensen-Shannon Divergence** and geometric **Wasserstein-1 Distance**—each calibrated against reference chunk variance ($\mu_{\text{ref}} \pm 3\sigma_{\text{ref}}$)—NannyML filters out benign sampling noise while pinpointing exact drift onset (`Chunk 4`).
2. **Capturing Covariance Breakdowns via PCA Reconstruction Error:**
   Univariate calculators evaluate each column $X_k$ independently and cannot detect shifts in joint feature relationships (for example, when `MedInc` and `Latitude` shift together in ways that violate historical regional housing correlations). `DataReconstructionDriftCalculator` compresses the standardized feature space onto reference eigenvectors and surfaces cross-feature anomalies through a single scalar $E_{\text{rec}}(C_t)$.
3. **Translating Covariate Shift into Business-Relevant Error (`DLE`):**
   Not every statistically significant input shift degrades downstream model predictions—if a feature drifts in a region where the model's decision surface is flat or well-regularized, predictive accuracy remains intact. Conversely, `DLE` directly estimates whether covariate shift increases expected `RMSE` and `MAE`, giving MLOps teams an actionable retraining trigger before delayed ground-truth labels arrive.

### C. Operational Runtime & Orchestration Telemetry Comparison

Comparing the live Podman + Apache Airflow (`2.10.2`) execution metrics between **Project 43** (`EvidentlyAI 0.7.23`) and **Project 44** (`NannyML 0.13.x`) demonstrates near-identical operational footprints despite NannyML training both a baseline regressor and internal `DLE` meta-models on the fly:

* **End-to-End Task Latency:** In Project 43, `run_evidently_drift_report` completed in **`7.82s`** total (`0.19s` queued). In Project 44, `run_nannyml_drift_and_dle_report` completed in **`7.18s`** median total duration (`0.22s` median queued duration, `22:25:04` $
ightarrow$ `22:25:11 UTC`), proving that chunked univariate, PCA, and `DLE` calculations run comfortably within sub-10-second `LocalExecutor` SLA windows.
* **First-Run Cleanliness via Preventative Hygiene:** Whereas Project 43 required post-startup `python -m pip` downgrades (`pandas < 3`) and `.airflowignore` remediation after `.ipynb_checkpoints` triggered `No module named 'drift_job'`, Project 44 achieved **zero import errors** (`Has import errors: false`) and **100% first-attempt run success** (`manual__2026-12-14T22:25:03.321546+00:00`) by embedding regex `.airflowignore` rules and `pandas<3` version pins before starting the Podman stack.

---

# VI. Architectural Comparison: Project 43 (EvidentlyAI) vs. Project 44 (NannyML)

| Architectural & Analytical Dimension | Project 43 (`EvidentlyAI 0.7.23`) | Project 44 (`NannyML 0.13.x`) | MLOps Engineering Takeaway |
| --- | --- | --- | --- |
| **Temporal Granularity & Windowing** | Static two-window snapshot comparison (`Reference` vs. `Current` batch) | Sequential chunk-based time-series monitoring (`chunk_size = 1000` with `timestamp` index) | NannyML pinpoints *when* drift begins (`Chunk 4` transition boundary) and tracks recovery/persistence over time, whereas snapshot comparison averages pre- and post-shift regimes together. |
| **Multivariate Drift Detection** | Aggregates column-level `ValueDrift` tests via `DriftedColumnsCount(drift_share=0.5)` | `DataReconstructionDriftCalculator` using reference-fitted PCA reconstruction error $E_{\text{rec}}(C_t)$ | PCA reconstruction error detects subtle changes in cross-feature correlation geometry even when individual marginal distributions stay within univariate limits. |
| **Label-Free Performance Estimation** | Evaluates covariate, prediction, and target drift (requires `y_true` for realized regression metrics) | `DLE` (regression `RMSE`/`MAE`) and `CBPE` (classification `ROC AUC`/`F1`) estimate model loss without `y_true` | Essential for air-gapped or delayed-feedback pipelines where ground-truth labels arrive weeks or months after batch inference. |
| **Threshold Calibration Philosophy** | User-configured static thresholds (`0.10` normed Wasserstein/PSI, `0.05` KS p-value) | Reference-chunk statistical control limits ($\mu_{\text{ref}} \pm 3\sigma_{\text{ref}}$ via `StandardDeviationThreshold`) | Data-driven control limits adapt automatically to each feature's natural variance across reference chunks, reducing manual threshold tuning across heterogeneous scales. |
| **Model & Meta-Model Coupling** | Model-agnostic (operates directly on feature/prediction DataFrames without fitting estimators) | Requires a dedicated training split to fit `DLE`/`CBPE` error estimators alongside `y_pred` | NannyML trades slightly higher conceptual setup (splitting `Train` vs. `Reference` so `DLE` fits on out-of-sample reference residuals) for direct predictive error visibility. |
| **Container Runtime & Airflow Latency** | Podman Compose (`Postgres 16` + `Airflow 2.10.2`), `LocalExecutor`, **`7.82s`** task duration | Podman Compose (`Postgres 16` + `Airflow 2.10.2`), `LocalExecutor`, **`7.18s`** task duration | Both libraries integrate seamlessly into containerized Airflow `PythonOperator` workflows with sub-8-second execution overhead and instant host bind-mount Markdown reporting. |

### When to Choose EvidentlyAI vs. NannyML in Production

* **Choose EvidentlyAI (`Project 43`)** when you need rapid, model-agnostic batch data-quality and distributional audits (`DataSummaryPreset` + `DataDriftPreset`), rich multi-metric side-by-side tables (`Wasserstein` vs. `PSI` vs. `JSD` vs. `KS`), or lightweight validation gates before model inference without maintaining auxiliary error-estimation meta-models.
* **Choose NannyML (`Project 44`)** when monitoring continuous production inference streams over time, when ground-truth labels are delayed or unavailable (`DLE` / `CBPE`), or when detecting subtle multi-feature correlation drift (`DataReconstructionDriftCalculator`) that precedes silent model degradation.

---

# VII. Troubleshooting  

## Troubleshooting Guide (Podman & Apache Airflow on Windows)

Running Apache Airflow with `podman-compose` on Windows/WSL2 introduces specific startup behaviors, dependency resolution nuances, and networking quirks. Use this guide to diagnose and resolve the most common issues encountered during setup and execution.

### 1. Container Lifecycle & Startup Delays

#### Symptom: `podman-compose ... up -d` finishes, but the Airflow UI (`http://localhost:8080`) does not load immediately

* **Root Cause:** `podman-compose up -d` returns as soon as the containers are created and started—not when the application inside them is ready to serve traffic. Specifically:
1. `airflow-init` must finish database migrations (`airflow db migrate`) and create the initial admin user before dependent services start.
2. Each container configured with `_PIP_ADDITIONAL_REQUIREMENTS` installs Python packages (such as `nannyml`, `scikit-learn`, `scipy`, `statsmodels`, and large transitive dependencies like `xgboost` and `nvidia_nccl_cu12`) at container startup before launching `gunicorn` or the scheduler. During this phase, `Invoke-WebRequest` typically fails with *"The underlying connection was closed: An unexpected error occurred on a receive"* until Gunicorn binds to port `8080`.


* **Verification:**
```powershell
# 1. Verify container states (postgres: healthy, airflow-init: Exited (0), scheduler & webserver: Up)
podman-compose -f .\podman\compose.yaml ps

# 2. Check whether pip installation is still running or Gunicorn has started
podman-compose -f .\podman\compose.yaml logs --tail=60 airflow-webserver
podman-compose -f .\podman\compose.yaml logs --tail=40 airflow-init

```


* **Resolution:** Wait until `airflow-webserver` logs show `Starting gunicorn` and RBAC permission syncing has completed, then verify the health endpoint directly from PowerShell:
```powershell
Invoke-WebRequest -Uri "http://localhost:8080/health" -UseBasicParsing

```


A `200 OK` response with `"metadatabase": {"status": "healthy"}` and `"scheduler": {"status": "healthy"}` confirms the stack is ready.

### 2. Browser Connection, Port Mapping & Windows/WSL2 Networking

#### Symptom: Containers are `Up` and `0.0.0.0:8080->8080/tcp` is bound, but the browser cannot reach the UI

* **Root Causes:**
1. **Omitted Port in URL:** Navigating to `http://localhost` defaults to port `80` (or `443`), whereas Airflow listens on port `8080`.
2. **IPv6 vs. IPv4 Resolution on Windows:** Windows occasionally resolves `localhost` to IPv6 (`::1`) while Podman's port forwarder only listens on IPv4 (`127.0.0.1`).
3. **Stale WSL2 Port Forwarding:** After Windows sleep/hibernation or extended uptime, the `podman-machine-default` WSL2 network bridge can drop forwarded ports.


* **Verification:**
```powershell
# Confirm host port mapping for container port 8080
podman-compose -f .\podman\compose.yaml port airflow-webserver 8080

# Verify the Podman VM status
podman machine list

```


* **Resolution:**
1. Explicitly open **`http://localhost:8080`** or **`[http://127.0.0.1:8080](http://127.0.0.1:8080)`** in the browser (use `http://`, not `https://`).
2. If port forwarding from the WSL2 VM is unresponsive, recycle the stack and restart the Podman machine:
```powershell
podman-compose -f .\podman\compose.yaml down
podman machine stop
podman machine start
podman-compose -f .\podman\compose.yaml up -d
```

### 3. Restarting `airflow-webserver` Fails with `container state improper`

#### Symptom: Running `podman-compose ... restart airflow-webserver` fails due to `airflow-init`

* **Root Cause:** Because `airflow-webserver` declares `depends_on: airflow-init: condition: service_completed_successfully`, `podman-compose restart` may reject restarting the webserver alone when the one-shot `airflow-init` container is in an `Exited (0)` state:
```text
Error: some dependencies of container ... are not started: ...: container state improper

```


* **Resolution:** Restart the container directly via `podman restart` or recreate the stack via `podman-compose`:
```powershell
# Option A: Restart only the webserver container directly
podman restart podman_airflow-webserver_1

# Option B: Re-apply the compose stack cleanly
podman-compose -f .\podman\compose.yaml up -d
```

### 4. DAG Task Fails Immediately (`< 5 seconds`) After Triggering

#### Symptom: `run_nannyml_drift_and_dle_report` transitions from `running` to `failed` within ~3 seconds

* **Root Cause:** Fast task failures immediately after unpausing/triggering a DAG indicate an import error, missing dependency inside the container environment, invalid mount path, or file permission issue rather than a runtime data error. Note that the Airflow scheduler audit log only records state transitions (`queued` $\rightarrow$ `running` $\rightarrow$ `failed`), not the underlying Python traceback.
* **Verification:** Inspect the Airflow task execution logs directly inside the `airflow-scheduler` container (or via the **Log** button in the Airflow UI):
```powershell
# Check recent scheduler output
podman-compose -f .\podman\compose.yaml logs --tail=80 airflow-scheduler

# Read the exact task instance traceback for a specific run_id
podman-compose -f .\podman\compose.yaml exec airflow-scheduler bash -c "find /opt/airflow/logs/dag_id=nannyml_drift_and_perf_poc -type f -exec tail -n 80 {} +"

```


* **Common Culprits & Fixes:**
* **Transitive Dependency Missing in Container (`ModuleNotFoundError: No module named 'statsmodels'`):** Even when `nannyml` is installed, optional/plotting modules (such as `nannyml.plots.components.joy_plot`) import `statsmodels`, which may not be pulled automatically across all dependency configurations. Add `statsmodels` explicitly to `_PIP_ADDITIONAL_REQUIREMENTS` in `.\podman\compose.yaml` (and `requirements.txt`), then redeploy with `podman-compose -f .\podman\compose.yaml up -d`.
* **Host vs. Container Environment Mismatch:** Installing packages into a local Conda environment (`(py312)`) does **not** install them into the Airflow containers. Always verify packages inside the container Python runtime (`/home/airflow/.local/bin/python`):
```powershell
podman-compose -f .\podman\compose.yaml exec airflow-scheduler python -c "import nannyml, statsmodels; print('OK')"

```

* **Stale Code or Mount Issues:** Ensure the host project directory (`D:/NannyML_Tests/nannyml-poc`) is properly bind-mounted to `/opt/project` in both `airflow-scheduler` and `airflow-webserver`, and verify that `/opt/project/outputs` is writable by the container user (`airflow`).

---

# VIII. Final Verdict and Future Improvements

## 1. Final Verdict

Project 44 ("Tests of NannyML's Drift Detection & Label-Free Performance Estimation") validates a **chunk-based, label-free MLOps monitoring architecture** built on the exact containerized Podman + Apache Airflow (`2.10.2`) foundation proven in Project 43. By decoupling `nannyml_job.py` from both `NannyML_Tests.ipynb` and `dags/nannyml_dag.py`, the pipeline executes univariate drift detection, PCA reconstruction error monitoring, and Direct Loss Estimation (`DLE`) within **`7.18s`** inside a local Podman Compose stack and syncs `outputs/nannyml_report.md` directly to the Windows host filesystem.

Verified against live Airflow UI telemetry (`SchedulerJob`, `LocalTaskJob`, `Event Log`, and `Cluster Activity`), Project 44 confirms three critical capabilities for air-gapped enterprise deployments:

* **Label-Free Degradation Visibility:** `DLE` translates covariate shift on `MedInc`, `Latitude`, and `HouseAge` into actionable estimated `RMSE` and `MAE` alerts before ground-truth targets exist.
* **Zero-Friction Container & DAG Hygiene:** Applying Project 43's engineering lessons—long-syntax Podman bind mounts (`type: bind`), pinned `pandas < 3` dependencies, internal-only Postgres networking, and regex-formatted `.airflowignore` rules—eliminated container mount parsing errors, ABI conflicts, and `.ipynb_checkpoints` DAG scanner failures on the very first run (`Has import errors: false`, `100%` task success).
* **Complementary Diagnostic Coverage:** Combining Project 43 (static multi-metric batch audits) with Project 44 (chunked temporal drift + label-free performance estimation) provides a complete MLOps monitoring toolkit ready for air-gapped server deployment.

## 2. Future Improvements & Production Roadmap (Air-Gapped Environments)

1. **Immutable Custom Container Image (`Containerfile` / `Dockerfile`):**
   Pre-bake `nannyml>=0.13.0,<0.14.0`, `pandas>=2.0.0,<3.0.0`, `lightgbm`, `scikit-learn`, and `scipy` into a custom image extending `apache/airflow:2.10.2-python3.12` to eliminate runtime `pip` installation and support offline air-gapped registries.
2. **Realized Performance Backfill (`PerformanceCalculator`):**
   Add a secondary scheduled task using `nml.PerformanceCalculator` that computes realized `RMSE`/`MAE` once delayed ground-truth labels arrive, enabling continuous calibration checks against `DLE` estimates.
3. **Classification Support via `CBPE` & Categorical Drift:**
   Extend `nannyml_job.py` with `nml.CBPE` (*Confidence-Based Performance Estimation*) and categorical univariate methods (`chi2`, `l_infinity`) for classification pipelines.
4. **Run-Scoped Report Versioning & Automated Alerting:**
   Archive timestamped reports (`outputs/nannyml_report_{{ ds_nodash }}.md`) alongside `latest`, and add a downstream `BranchPythonOperator` / `ShortCircuitOperator` to dispatch webhook or email alerts whenever `DLE` or PCA reconstruction alerts fire.

---

# IX. References

1. **Links:**  

   I. **NannyML Documentation (v0.13.x):** `UnivariateDriftCalculator`, `DataReconstructionDriftCalculator`, and `DLE` API specifications (`https://nannyml.readthedocs.io/`).  

   II. **Apache Airflow Documentation (v2.10.2):** `LocalExecutor`, `PythonOperator`, XComs, and `.airflowignore` regex discovery rules (`https://airflow.apache.org/docs/`).  

   III. **Pace, R. K., & Barry, R. (1997):** *Sparse Spatial Autoregressions*, Statistics & Probability Letters, 33(3), 291–297 (`sklearn.datasets.fetch_california_housing`).

2. 
   * [![Jupyter Notebook | English](https://img.shields.io/badge/Jupyter%20Notebook-English-yellowblue?logoColor=blue&labelColor=yellow)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/17f8267563f660d7e02b062b5717742027579b11/NannyML_Tests/NannyML_Tests.ipynb)
   * [![NannyML_Tests_Report | English](https://img.shields.io/badge/NannyML_Drift_and_DLE_Report-English-yellowblue?logoColor=blue&labelColor=red)](https://github.com/NenadBalaneskovic/ExternalProjects/blob/3c608f608054ae86e781951d123926fdfda4a3f6/NannyML_Tests/Project_44_NannyML_Report.pdf)
