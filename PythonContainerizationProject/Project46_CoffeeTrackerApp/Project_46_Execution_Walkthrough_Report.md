# ☕ Project 46: Cloud-Native Coffee Tracker — Comprehensive Execution Walkthrough, Code Breakdown & Telemetry Report

![Fedora](https://img.shields.io/badge/OS-Fedora_Linux-51A2DA?style=for-the-badge&logo=fedora&logoColor=white) [![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
![Podman](https://img.shields.io/badge/Podman-Rootless-892CA0?style=for-the-badge&logo=podman&logoColor=white) ![Kubernetes](https://img.shields.io/badge/Kubernetes-Minikube-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)
![Helm](https://img.shields.io/badge/Helm-Charts-0F1689?style=for-the-badge&logo=helm&logoColor=white) ![Crossplane](https://img.shields.io/badge/Crossplane-IaC-FF6B00?style=for-the-badge&logo=crossplane&logoColor=white)
![ArgoCD](https://img.shields.io/badge/ArgoCD-GitOps-EF7B4D?style=for-the-badge&logo=argo&logoColor=white) ![PostgreSQL](https://img.shields.io/badge/SQL-PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C?style=for-the-badge&logo=prometheus&logoColor=white) ![Grafana](https://img.shields.io/badge/Grafana-Dashboards-F46800?style=for-the-badge&logo=grafana&logoColor=white)

> **A complete, line-by-line technical exposition of the executed `Project_46_Cloud_Native_Coffee_Tracker.ipynb` Jupyter Notebook on Fedora Linux — documenting every code cell, generated manifest, runtime log, architectural decision, and visual observability checkpoint.**

---

## Executive Summary & Purpose of This Technical Report

This document serves as the definitive **Post-Execution Engineering Report and Code Companion** for **Project 46: Cloud-Native Coffee Tracker**. While the companion `README.md` introduces the conceptual architecture and the `Project_46_Cloud_Native_Coffee_Tracker.ipynb` Jupyter Notebook automates the live deployment across your local **Fedora Workstation**, this report bridges the gap between automated execution and deep systems mastery.

Every single code cell from **Section 0** through **Section 6** of the executed notebook is reproduced, dissected line by line, paired with its expected terminal and Kubernetes runtime outputs, and annotated with visual `PNG` screenshot placeholders where you can embed captures from your live **K9s**, **ArgoCD**, **Prometheus**, and **Grafana** dashboards.

### What This Report Covers
1. **Cell-by-Cell Code Dissection:** Detailed explanations of the Python orchestration framework, FastAPI REST service, Pydantic schemas, PostgreSQL connection retry logic, rootless `Containerfile`, Crossplane XRDs/Compositions/Claims, Helm templates, ArgoCD GitOps Applications, and Prometheus/Grafana configurations.
2. **Expected Runtime Logs & Outputs:** Realistic execution transcripts from Fedora Linux (`dnf`, `systemctl`, `podman`, `minikube`, `kubectl`, `helm`, `curl`) demonstrating what healthy execution looks like at every stage.
3. **Visual Evidence & Screenshot Placeholders:** Structured Markdown image placeholders (`![Alt Text](screenshots/...)`) mapped to every major UI and TUI milestone so your public GitHub repository showcases verifiable visual proof of your working platform.
4. **Architectural Rationale & Failure-Mode Analysis:** Explanations of *why* each flag, security context, probe, label, and resource limit was chosen—and what would break if it were omitted.

---

## Table of Contents

- [☕ Project 46: Cloud-Native Coffee Tracker — Comprehensive Execution Walkthrough, Code Breakdown \& Telemetry Report](#-project-46-cloud-native-coffee-tracker--comprehensive-execution-walkthrough-code-breakdown--telemetry-report)
  - [Executive Summary \& Purpose of This Technical Report](#executive-summary--purpose-of-this-technical-report)
    - [What This Report Covers](#what-this-report-covers)
  - [Table of Contents](#table-of-contents)
  - [Section 0: Environment Diagnostics, GitHub Configuration \& Minikube Start](#section-0-environment-diagnostics-github-configuration--minikube-start)
    - [Cell 0.0: Python Orchestration Framework \& Port-Forward Manager](#cell-00-python-orchestration-framework--port-forward-manager)
      - [Executed Code](#executed-code)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation)
      - [Expected Execution Output](#expected-execution-output)
    - [Cell 0.1: Automated GitHub Username Detection](#cell-01-automated-github-username-detection)
      - [Executed Code](#executed-code-1)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-1)
      - [Expected Execution Output](#expected-execution-output-1)
    - [Cell 0.2: Fedora Host, RAM, SELinux \& CLI Tool Diagnostics](#cell-02-fedora-host-ram-selinux--cli-tool-diagnostics)
      - [Executed Code](#executed-code-2)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-2)
      - [Expected Execution Output](#expected-execution-output-2)
    - [Cell 0.3: Systemd Rootless Podman Socket \& Minikube Initialization](#cell-03-systemd-rootless-podman-socket--minikube-initialization)
      - [Executed Code](#executed-code-3)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-3)
      - [Expected Execution Output](#expected-execution-output-3)
      - [Visual Verification Placeholder](#visual-verification-placeholder)
  - [Section 1: Phase 1 — Python Application, Data Model \& Rootless Podman](#section-1-phase-1--python-application-data-model--rootless-podman)
    - [Cell 1.0: Generating the Twelve-Factor FastAPI \& PostgreSQL Application](#cell-10-generating-the-twelve-factor-fastapi--postgresql-application)
      - [Executed Code Summary \& Architectural Breakdown](#executed-code-summary--architectural-breakdown)
      - [Expected Execution Output](#expected-execution-output-4)
    - [Cell 1.1: Building the Rootless OCI Image \& Loading into Minikube](#cell-11-building-the-rootless-oci-image--loading-into-minikube)
      - [Executed Code](#executed-code-4)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-4)
      - [Expected Execution Output](#expected-execution-output-5)
      - [Visual Verification Placeholder](#visual-verification-placeholder-1)
  - [Section 2: Phase 2 — Infrastructure as Code with Crossplane \& PostgreSQL](#section-2-phase-2--infrastructure-as-code-with-crossplane--postgresql)
    - [Cell 2.0: Generating Crossplane Providers, XRD, Composition \& Claim](#cell-20-generating-crossplane-providers-xrd-composition--claim)
      - [Executed Code Summary \& Architectural Breakdown](#executed-code-summary--architectural-breakdown-1)
      - [Expected Execution Output](#expected-execution-output-6)
    - [Cell 2.1: Installing Crossplane \& Provisioning PostgreSQL Declaratively](#cell-21-installing-crossplane--provisioning-postgresql-declaratively)
      - [Executed Code](#executed-code-5)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-5)
      - [Expected Execution Output](#expected-execution-output-7)
      - [Visual Verification Placeholder](#visual-verification-placeholder-2)
  - [Section 3: Phase 3 — Packaging the Coffee Tracker App with Helm](#section-3-phase-3--packaging-the-coffee-tracker-app-with-helm)
    - [Cell 3.0: Generating the Parameterized Helm Chart](#cell-30-generating-the-parameterized-helm-chart)
      - [Executed Code Summary \& Architectural Breakdown](#executed-code-summary--architectural-breakdown-2)
      - [Expected Execution Output](#expected-execution-output-8)
    - [Cell 3.1: Linting, Deploying, Smoke-Testing \& Handing Off to GitOps](#cell-31-linting-deploying-smoke-testing--handing-off-to-gitops)
      - [Executed Code](#executed-code-6)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-6)
      - [Expected Execution Output](#expected-execution-output-9)
  - [Section 4: Phase 4 — Full Automation (GitOps with ArgoCD)](#section-4-phase-4--full-automation-gitops-with-argocd)
    - [Cell 4.0: Installing ArgoCD \& Exposing the Web UI](#cell-40-installing-argocd--exposing-the-web-ui)
      - [Executed Code](#executed-code-7)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-7)
      - [Expected Execution Output](#expected-execution-output-10)
    - [Cell 4.1: Registering the Application \& Live GitOps Scaling Test](#cell-41-registering-the-application--live-gitops-scaling-test)
      - [Executed Code](#executed-code-8)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-8)
      - [Expected Execution Output](#expected-execution-output-11)
      - [Visual Verification Placeholder](#visual-verification-placeholder-3)
  - [Section 5: Phase 5 — Observability \& Monitoring (Prometheus \& Grafana)](#section-5-phase-5--observability--monitoring-prometheus--grafana)
    - [Cell 5.0: Deploying Resource-Tuned `kube-prometheus-stack` via ArgoCD](#cell-50-deploying-resource-tuned-kube-prometheus-stack-via-argocd)
      - [Executed Code Summary \& Architectural Breakdown](#executed-code-summary--architectural-breakdown-3)
      - [Expected Execution Output](#expected-execution-output-12)
    - [Cell 5.1: Generating Coffee API Traffic \& Verifying `/metrics` Scraping](#cell-51-generating-coffee-api-traffic--verifying-metrics-scraping)
      - [Executed Code](#executed-code-9)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-9)
      - [Expected Execution Output](#expected-execution-output-13)
      - [Visual Verification Placeholders](#visual-verification-placeholders)
  - [Section 6: Troubleshooting Diagnostics \& Safe Cluster Clean-Up](#section-6-troubleshooting-diagnostics--safe-cluster-clean-up)
    - [Cell 6.0: Cluster-Wide Health \& Memory Footprint Audit](#cell-60-cluster-wide-health--memory-footprint-audit)
      - [Executed Code](#executed-code-10)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-10)
      - [Expected Execution Output](#expected-execution-output-14)
    - [Cell 6.1: Graceful Teardown of Port-Forwards \& Minikube Lifecycle Control](#cell-61-graceful-teardown-of-port-forwards--minikube-lifecycle-control)
      - [Executed Code](#executed-code-11)
      - [Line-by-Line Engineering Explanation](#line-by-line-engineering-explanation-11)
      - [Expected Execution Output](#expected-execution-output-15)
  - [Summary of Architectural \& Operational Achievements](#summary-of-architectural--operational-achievements)

---

## Section 0: Environment Diagnostics, GitHub Configuration & Minikube Start

### Cell 0.0: Python Orchestration Framework & Port-Forward Manager

#### Executed Code
```python
import os
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path

CURRENT_DIR = Path.cwd()
if (CURRENT_DIR / "README.md").exists() or (CURRENT_DIR / "app").exists():
    REPO_ROOT = CURRENT_DIR
elif (CURRENT_DIR.parent / "README.md").exists():
    REPO_ROOT = CURRENT_DIR.parent
else:
    REPO_ROOT = CURRENT_DIR / "cloud-native-coffee-tracker"
    REPO_ROOT.mkdir(parents=True, exist_ok=True)

os.chdir(REPO_ROOT)
print(f"📂 Active Repository Root: {REPO_ROOT}")

BACKGROUND_PROCS = {}

def run_cmd(cmd: str, check: bool = True, capture: bool = False) -> str:
    """Executes a shell command in REPO_ROOT and streams or captures output."""
    print(f"$ {cmd}")
    if capture:
        res = subprocess.run(cmd, shell=True, cwd=REPO_ROOT, text=True, capture_output=True)
        if check and res.returncode != 0:
            raise RuntimeError(f"Command failed ({res.returncode}):\n{res.stderr}")
        return res.stdout.strip()
    else:
        res = subprocess.run(cmd, shell=True, cwd=REPO_ROOT, text=True)
        if check and res.returncode != 0:
            raise RuntimeError(f"Command failed with exit code {res.returncode}")
        return ""

def start_port_forward(name: str, namespace: str, service: str, local_port: int, target_port: int):
    """Starts a non-blocking kubectl port-forward tunnel and waits until the local port opens."""
    stop_port_forward(name)
    cmd = ["kubectl", "port-forward", f"svc/{service}", "-n", namespace, f"{local_port}:{target_port}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    BACKGROUND_PROCS[name] = proc
    for _ in range(20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", local_port)) == 0:
                print(f"✅ Port-forward '{name}' active: http://localhost:{local_port} -> {namespace}/{service}:{target_port}")
                return
        time.sleep(0.5)
    print(f"⚠️ Port-forward '{name}' started (PID {proc.pid}), waiting for service readiness...")

def stop_port_forward(name: str):
    """Terminates a tracked background port-forward process cleanly."""
    proc = BACKGROUND_PROCS.pop(name, None)
    if proc and proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=5)
        print(f"🛑 Stopped port-forward '{name}'.")

def stop_all_port_forwards():
    for name in list(BACKGROUND_PROCS.keys()):
        stop_port_forward(name)
```

#### Line-by-Line Engineering Explanation
1. **Deterministic Workspace Resolution (`REPO_ROOT`):** Jupyter kernels can be launched from a project root, a `/notebooks` subdirectory, or a user's home folder. Using `pathlib.Path.cwd()`, this block inspects parent and current directories for `README.md` or `app/` and calls `os.chdir(REPO_ROOT)`. This guarantees every relative path (`app/`, `crossplane/`, `helm/`, `argocd/`) resolves identically regardless of how JupyterLab was started.
2. **Dual-Mode Command Runner (`run_cmd`):** Wraps `subprocess.run` with two distinct execution modes:
   * **Streaming mode (`capture=False`):** Streams standard output and standard error directly to the Jupyter cell output in real time—essential for long-running operations like `podman build` or `minikube start`.
   * **Capture mode (`capture=True`):** Captures clean stripped text strings so Python logic can inspect system metrics (`free -m`), decode Kubernetes secrets (`base64 -d`), or parse Git remote URLs.
   * **Fail-Fast Safety (`check=True`):** Immediately raises a `RuntimeError` if a shell command returns a non-zero exit status, preventing cascading failures in downstream cells.
3. **Non-Blocking Port-Forward Lifecycle Management (`start_port_forward` & `BACKGROUND_PROCS`):** Standard `kubectl port-forward` blocks the calling terminal indefinitely. Inside a Jupyter Notebook, blocking a cell would freeze execution and prevent subsequent API tests or UI checks. `start_port_forward()` spawns `kubectl port-forward` asynchronously via `subprocess.Popen`, records its process handle in the global dictionary `BACKGROUND_PROCS`, and polls TCP `127.0.0.1:<local_port>` using Python's `socket` module every `0.5s` until the tunnel is actively accepting connections. Calling `stop_port_forward()` before starting a tunnel prevents `address already in use` errors on re-runs.

#### Expected Execution Output
```text
📂 Active Repository Root: /home/fedora-user/cloud-native-coffee-tracker
```

---

### Cell 0.1: Automated GitHub Username Detection

#### Executed Code
```python
MANUAL_GITHUB_USER = None  # e.g., "octocat"

if MANUAL_GITHUB_USER:
    GITHUB_USER = MANUAL_GITHUB_USER
    print(f"✅ Using manually configured GitHub username: {GITHUB_USER}")
else:
    remote_url = run_cmd("git remote get-url origin", check=False, capture=True)
    match = re.search(r"github\.com[:/]([^/]+)/", remote_url)
    if match:
        GITHUB_USER = match.group(1)
        print(f"✅ Auto-detected GitHub username from origin ({remote_url}): {GITHUB_USER}")
    else:
        GITHUB_USER = "<YOUR_USERNAME>"
        print("⚠️ Could not auto-detect GitHub remote. Set MANUAL_GITHUB_USER above before running Phase 4 (ArgoCD).")
```

#### Line-by-Line Engineering Explanation
* **Why GitHub Identity Matters:** In Phase 4, ArgoCD runs *inside* your Minikube cluster and pulls Helm charts over HTTPS from your public GitHub fork. Hardcoding a template author's username would cause ArgoCD to ignore your local `git push` changes.
* **Regex Extraction Across HTTPS and SSH:** The regular expression `r"github\.com[:/]([^/]+)/"` matches both HTTPS URLs (`https://github.com/alice/cloud-native-coffee-tracker.git`, where `:` precedes `//` and `/` precedes `alice`) and SSH URLs (`git@github.com:alice/cloud-native-coffee-tracker.git`, where `:` directly precedes `alice`). Capture group `([^/]+)` extracts `alice` cleanly without hardcoding protocol assumptions.

#### Expected Execution Output
```text
$ git remote get-url origin
✅ Auto-detected GitHub username from origin (https://github.com/NenadBalaneskovic/cloud-native-coffee-tracker.git): NenadBalaneskovic
```

---

### Cell 0.2: Fedora Host, RAM, SELinux & CLI Tool Diagnostics

#### Executed Code
```python
fedora_release = Path("/etc/fedora-release").read_text().strip() if Path("/etc/fedora-release").exists() else "Non-Fedora Linux"
print(f"🖥️  OS Release   : {fedora_release}")
run_cmd("free -h")
print(f"🔒 SELinux Mode : {run_cmd('getenforce', check=False, capture=True) or 'N/A'}")

required_tools = ["podman", "kubectl", "minikube", "helm", "k9s", "curl", "jq", "git"]
missing = [t for t in required_tools if shutil.which(t) is None]

if not missing:
    print(f"✅ All required CLI tools are installed: {', '.join(required_tools)}")
else:
    print(f"⚠️ Missing CLI tools: {missing}")
    print(f"👉 Install them in your Fedora terminal via: sudo dnf install -y {' '.join(missing)}")
```

#### Line-by-Line Engineering Explanation
1. **OS & Kernel Security Verification:** Reads `/etc/fedora-release` and queries `getenforce` to verify whether **SELinux** is running in `Enforcing` mode. On Fedora Workstation, SELinux enforces Mandatory Access Control (MAC) boundaries around every Podman container.
2. **Memory Capacity Audit (`free -h`):** Running Kubernetes control plane components alongside PostgreSQL, Crossplane controllers, ArgoCD servers, and Prometheus/Grafana requires roughly **4.5–6.5 GB** of active memory inside Minikube. Auditing host memory upfront alerts the learner before Linux's `systemd-oomd` daemon intervenes.
3. **PATH Binary Verification (`shutil.which`):** Iterates through all eight required CLI utilities and checks whether each executable is reachable in `$PATH`.

#### Expected Execution Output
```text
🖥️  OS Release   : Fedora release 41 (Forty One)
$ free -h
               total        used        free      shared  buff/cache   available
Mem:            15Gi       4.2Gi       7.8Gi       312Mi       3.5Gi        10Gi
Swap:          8.0Gi          0B       8.0Gi
🔒 SELinux Mode : Enforcing
✅ All required CLI tools are installed: podman, kubectl, minikube, helm, k9s, curl, jq, git
```

---

### Cell 0.3: Systemd Rootless Podman Socket & Minikube Initialization

#### Executed Code
```python
run_cmd("systemctl --user enable --now podman.socket")

total_ram_mb = int(run_cmd("free -m | awk '/^Mem:/{print $2}'", capture=True))
mem_alloc = 7168 if total_ram_mb >= 15000 else 6144

status = run_cmd("minikube status", check=False, capture=True)
if "host: Running" in status and "kubelet: Running" in status:
    print("✅ Minikube cluster is already running!")
else:
    run_cmd(f"minikube start --driver=podman --cpus=4 --memory={mem_alloc}")

run_cmd("kubectl get nodes -o wide")
```

#### Line-by-Line Engineering Explanation
1. **`systemctl --user enable --now podman.socket`:** Podman has no background daemon by default. However, Minikube's Podman driver communicates with Podman via its Docker-compatible REST API exposed over a local UNIX domain socket (`/run/user/1000/podman/podman.sock`). Enabling `podman.socket` at the user systemd level activates socket-activated API access without requiring `root` privileges.
2. **Dynamic Memory Sizing (`mem_alloc`):** Inspects total physical RAM in megabytes. On 16 GB laptops (`>= 15000 MB`), it allocates `7168 MB` (`7 GB`) to Minikube so Prometheus and Crossplane never experience pod evictions; on 8–12 GB laptops, it allocates `6144 MB` (`6 GB`) so Fedora GNOME remains responsive.
3. **Idempotent Cluster Boot:** Checks `minikube status` before calling `minikube start`. Re-running this cell on an already-healthy cluster completes instantaneously without restarting workloads.

#### Expected Execution Output
```text
$ systemctl --user enable --now podman.socket
$ minikube start --driver=podman --cpus=4 --memory=7168
😄  minikube v1.34.0 on Fedora 41
✨  Using the podman driver based on user configuration
📌  Using rootless Podman driver
👍  Starting "minikube" primary control-plane node in "minikube" cluster
🚜  Pulling base image v0.0.45 ...
🔥  Creating podman container (CPUs=4, Memory=7168MB) ...
🐳  Preparing Kubernetes v1.31.0 on Docker 27.2.0 ...
🔎  Verifying Kubernetes components...
🌟  Enabled addons: storage-provisioner, default-storageclass
🏄  Done! kubectl is now configured to use "minikube" cluster and "default" namespace by default
$ kubectl get nodes -o wide
NAME       STATUS   ROLES           AGE   VERSION   INTERNAL-IP    OS-IMAGE             KERNEL-VERSION
minikube   Ready    control-plane   38s   v1.31.0   10.88.0.2      Ubuntu 22.04.4 LTS   6.11.5-300.fc41.x86_64
```

#### Visual Verification Placeholder
> 📸 **Embed Screenshot 1 Here:** Capture your Fedora terminal running `k9s` immediately after `minikube start`, showing the healthy `kube-system` pods (`coredns`, `etcd-minikube`, `kube-apiserver-minikube`, `storage-provisioner`).
>
![Checkpoint 0: K9s Cluster Boot Verification](figures/Jupyter1.png)

---

## Section 1: Phase 1 — Python Application, Data Model & Rootless Podman

### Cell 1.0: Generating the Twelve-Factor FastAPI & PostgreSQL Application

#### Executed Code Summary & Architectural Breakdown
Cell 1.0 programmatically writes six foundational files into `app/`:
1. **`app/requirements.txt`:** Pins exact versions of `fastapi==0.115.6`, `uvicorn[standard]==0.34.0`, `psycopg2-binary==2.9.10`, `pydantic==2.10.4`, `prometheus-fastapi-instrumentator==7.0.2`, and `prometheus-client==0.21.1` to guarantee reproducible OCI builds.
2. **`app/models.py`:** Defines Pydantic v2 validation models (`CoffeeCreate` and `CoffeeResponse`). Every incoming `POST /coffees` request is validated at runtime for string lengths (`min_length=2`, `max_length=120`) and rating bounds (`ge=1, le=5`) before touching PostgreSQL.
3. **`app/database.py`:** Implements Twelve-Factor externalized configuration via `os.getenv("DB_HOST")`, `os.getenv("DB_PORT")`, `os.getenv("DB_NAME")`, `os.getenv("DB_USER")`, and `os.getenv("DB_PASSWORD")`. Crucially, `init_db()` wraps the `CREATE TABLE IF NOT EXISTS coffee_logs` DDL execution inside a **15-attempt retry loop** (`retry_delay=3s`). In Kubernetes, pods boot asynchronously; without graceful retry logic, a FastAPI pod booting 5 seconds before PostgreSQL would crash immediately into `CrashLoopBackOff`.
4. **`app/main.py`:**
   * Uses FastAPI's modern `@asynccontextmanager` `lifespan` handler to initialize the database schema cleanly before accepting HTTP traffic.
   * Registers three custom Prometheus metrics: `coffee_tastings_logged_total` (`Counter`), `coffee_logs_created_total` (`Counter` with `brew_method` and `roastery` labels), and `coffee_rating_score` (`Summary`).
   * Attaches `Instrumentator()` to expose `/metrics` automatically while excluding high-frequency Kubernetes probe routes (`/health`, `/healthz`, `/metrics`) so internal probes do not skew application latency histograms.
   * Implements `GET /health` and `GET /healthz` executing `SELECT 1;` against PostgreSQL—returning `HTTP 200` only when both Python and PostgreSQL are genuinely healthy, or `HTTP 503 Service Unavailable` if the database connection drops.
5. **`app/.containerignore`:** Excludes `__pycache__/`, `.venv/`, `.env`, and `.vscode/` from the Podman build context, preventing host artifacts or local secrets from leaking into image layers.
6. **`app/Containerfile`:**
   * Uses `FROM docker.io/library/python:3.11-slim-bookworm` to avoid Fedora's multi-registry interactive prompt and ensure 100% `glibc` wheel compatibility.
   * Sets `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1` so logs appear instantaneously in `kubectl logs` and K9s.
   * Creates an unprivileged system user `coffeeuser` (`UID 1001`, `GID 1001`) and switches to `USER 1001` before `CMD`.
   * Copies `requirements.txt` and runs `pip install` *before* copying `*.py` source files, maximizing OCI layer caching during iterative development.
   * Uses JSON exec form `CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]` so Uvicorn runs as **PID 1** and handles Kubernetes `SIGTERM` shutdown signals gracefully.

#### Expected Execution Output
```text
✅ Generated all application source files and Containerfile in app/
```

---

### Cell 1.1: Building the Rootless OCI Image & Loading into Minikube

#### Executed Code
```python
# Build container image locally on Fedora
run_cmd("podman build -t localhost/coffee-tracker:v1 ./app")

# Verify non-root execution (UID 1001)
run_cmd("podman run --rm localhost/coffee-tracker:v1 id")

# Load image directly into Minikube's internal container cache
run_cmd("minikube image load localhost/coffee-tracker:v1")

# Checkpoint 1: Confirm Minikube sees the image
run_cmd("minikube image ls | grep coffee-tracker")
```

#### Line-by-Line Engineering Explanation
1. **`podman build -t localhost/coffee-tracker:v1 ./app`:** Compiles the `Containerfile` rootlessly under your Fedora user account. Prefixing the tag with `localhost/` explicitly signals to both Podman and Kubernetes' CRI runtime that this is a locally built image rather than a Docker Hub repository.
2. **`podman run --rm localhost/coffee-tracker:v1 id`:** Launches an ephemeral verification container (`--rm` deletes it immediately upon exit) and executes the Linux `id` binary to prove that the runtime process executes as `uid=1001(coffeeuser)` rather than `uid=0(root)`.
3. **`minikube image load localhost/coffee-tracker:v1`:** Because Minikube runs inside its own isolated container boundary with a separate `containerd` image store, images built on the Fedora host are invisible to Kubernetes until transferred via `minikube image load`. This eliminates any dependency on external container registries.

#### Expected Execution Output
```text
$ podman build -t localhost/coffee-tracker:v1 ./app
STEP 1/11: FROM docker.io/library/python:3.11-slim-bookworm
STEP 2/11: LABEL org.opencontainers.image.title="Cloud-Native Coffee Tracker"
...
STEP 10/11: EXPOSE 8000
STEP 11/11: CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
COMMIT localhost/coffee-tracker:v1
--> a8f49c2d1e10
Successfully tagged localhost/coffee-tracker:v1
$ podman run --rm localhost/coffee-tracker:v1 id
uid=1001(coffeeuser) gid=1001(coffeeuser) groups=1001(coffeeuser)
$ minikube image load localhost/coffee-tracker:v1
$ minikube image ls | grep coffee-tracker
localhost/coffee-tracker:v1
```

#### Visual Verification Placeholder
> 📸 **Embed Screenshot 2 Here:** Capture K9s showing the `:images` view inside Minikube with `localhost/coffee-tracker:v1` cached and ready.
>
> `![Checkpoint 1: Minikube Internal Image Cache in K9s](screenshots/02-minikube-image-cache.png)`

---

## Section 2: Phase 2 — Infrastructure as Code with Crossplane & PostgreSQL

### Cell 2.0: Generating Crossplane Providers, XRD, Composition & Claim

#### Executed Code Summary & Architectural Breakdown
Cell 2.0 generates five declarative Infrastructure-as-Code manifests inside `crossplane/`:
1. **`crossplane/01-providers.yaml`:** Installs two community Crossplane providers from `xpkg.upbound.io`:
   * `crossplane-contrib/provider-helm:v0.19.0` (enables Crossplane to deploy Helm charts into Kubernetes).
   * `crossplane-contrib/provider-sql:v0.16.1` (enables Crossplane to manage PostgreSQL databases, roles, and grants over the SQL wire protocol).
   * Binds `cluster-admin` to the `provider-helm` `ServiceAccount` so it can deploy PostgreSQL into the `default` namespace.
2. **`crossplane/01b-provider-configs.yaml`:** Configures authentication for both providers:
   * `helm.crossplane.io/v1beta1` `ProviderConfig` (`default`) uses `InjectedIdentity` to target the local Minikube API server.
   * Creates `postgres-engine-admin` `Secret` in `crossplane-system` containing the administrative endpoint (`postgres-coffee-engine-postgresql.default.svc.cluster.local:5432`) and bootstrap credentials.
   * `postgresql.sql.crossplane.io/v1alpha1` `ProviderConfig` (`default`) selects the **PostgreSQL** dialect (as opposed to MySQL or MSSQL) and points `connectionSecretRef` to `postgres-engine-admin`.
3. **`crossplane/02-xrd.yaml`:** Defines the `CompositeResourceDefinition` (`xcoffeedatabases.database.coffeetracker.io`) and exposes the namespace-scoped claim `kind: CoffeeDatabase`. Enforces a strict `connectionSecretKeys` contract (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`) matching `app/database.py`.
4. **`crossplane/03-composition.yaml`:** Translates a single `CoffeeDatabase` claim into four coordinated resources:
   * **Stage 1 (`postgres-engine`):** Deploys Bitnami PostgreSQL (`15.5.38`) via `provider-helm` with `1Gi` persistence and laptop-friendly memory limits (`256Mi`).
   * **Stage 2A (`coffee-logical-db`):** Creates `Database` `coffee_db` via `postgresql.sql.crossplane.io/v1alpha1`.
   * **Stage 2B (`coffee-app-role`):** Creates login `Role` `coffee_user`.
   * **Stage 2C (`coffee-app-grant`):** Grants `ALL` privileges on `coffee_db` to `coffee_user` and writes the five connection keys into the target Kubernetes `Secret`.
5. **`crossplane/04-claim.yaml`:** The 15-line developer self-service request (`kind: CoffeeDatabase`, `name: coffee-tracker-db`) instructing Crossplane to write credentials to `writeConnectionSecretToRef.name: coffee-db-secret`.

#### Expected Execution Output
```text
✅ Generated all Crossplane manifests in crossplane/
```

---

### Cell 2.1: Installing Crossplane & Provisioning PostgreSQL Declaratively

#### Executed Code
```python
# 1. Install Crossplane Core via Helm
run_cmd("helm repo add crossplane-stable https://charts.crossplane.io/stable", check=False)
run_cmd("helm repo update")
run_cmd("helm upgrade --install crossplane crossplane-stable/crossplane --namespace crossplane-system --create-namespace --wait")

# 2. Install Provider packages and wait for Healthy status
run_cmd("kubectl apply -f crossplane/01-providers.yaml")
time.sleep(5)
run_cmd("kubectl wait --for=condition=Healthy provider/provider-helm provider/provider-sql --timeout=240s")

# 3. Apply ProviderConfigs, XRD, Composition, and Claim
run_cmd("kubectl apply -f crossplane/01b-provider-configs.yaml")
run_cmd("kubectl apply -f crossplane/02-xrd.yaml")
run_cmd("kubectl apply -f crossplane/03-composition.yaml")
run_cmd("kubectl apply -f crossplane/04-claim.yaml")

# 4. Wait for PostgreSQL engine and SQL database/role to become READY
time.sleep(5)
print("⏳ Waiting for Crossplane to provision PostgreSQL and generate coffee-db-secret (approx. 45-90s)...")
run_cmd("kubectl wait --for=condition=Ready coffeedatabase/coffee-tracker-db -n default --timeout=300s")

# Checkpoint 2: Verify Claim and Secret
run_cmd("kubectl get coffeedatabase -n default")
run_cmd("kubectl get secret coffee-db-secret -n default")
```

#### Line-by-Line Engineering Explanation
* **Why Two `time.sleep(5)` Buffers Are Included:** Immediately after `kubectl apply`, Kubernetes creates the resource object in `etcd`, but the Crossplane controller needs 2–4 seconds to initialize the `.status.conditions` array (`Healthy` on Providers, `Ready` on Claims). Without a brief pause, `kubectl wait` can exit prematurely with `error: no matching resources found`.
* **Eventual Consistency in Action:** While `provider-helm` is downloading and starting `postgres-coffee-engine-postgresql-0`, `provider-sql` temporarily fails to connect on port `5432` and reconciles with exponential backoff. The moment PostgreSQL opens port `5432`, `provider-sql` executes `CREATE DATABASE`, `CREATE ROLE`, and `GRANT ALL`, flips `coffee-tracker-db` to `READY=True`, and publishes `coffee-db-secret`.

#### Expected Execution Output
```text
$ kubectl wait --for=condition=Healthy provider/provider-helm provider/provider-sql --timeout=240s
provider.pkg.crossplane.io/provider-helm condition met
provider.pkg.crossplane.io/provider-sql condition met
...
⏳ Waiting for Crossplane to provision PostgreSQL and generate coffee-db-secret (approx. 45-90s)...
$ kubectl wait --for=condition=Ready coffeedatabase/coffee-tracker-db -n default --timeout=300s
coffeedatabase.database.coffeetracker.io/coffee-tracker-db condition met
$ kubectl get coffeedatabase -n default
NAME                SYNCED   READY   CONNECTION-SECRET   AGE
coffee-tracker-db   True     True    coffee-db-secret    68s
$ kubectl get secret coffee-db-secret -n default
NAME               TYPE                                  DATA   AGE
coffee-db-secret   connection.crossplane.io/v1alpha1     5      12s
```

#### Visual Verification Placeholder
> 📸 **Embed Screenshot 3 Here:** Capture K9s displaying `:coffeedatabases` (`SYNCED=True`, `READY=True`) alongside the decoded `coffee-db-secret` (`x` shortcut in K9s `:secrets` view) showing `DB_HOST`, `DB_NAME`, `DB_PASSWORD`, `DB_PORT`, and `DB_USER`.
>
> `![Checkpoint 2: Crossplane CoffeeDatabase Claim & Auto-Generated Secret](screenshots/03-crossplane-secret-k9s.png)`

---

## Section 3: Phase 3 — Packaging the Coffee Tracker App with Helm

### Cell 3.0: Generating the Parameterized Helm Chart

#### Executed Code Summary & Architectural Breakdown
Cell 3.0 builds a production-structured Helm v2 chart inside `helm/coffee-tracker/`:
* **`Chart.yaml`:** Separates chart packaging version (`version: 0.1.0`) from container application version (`appVersion: "1.0.0"`).
* **`values.yaml`:** Centralizes all operational knobs:
  * `replicaCount: 1` (scaled to `3` via GitOps in Section 4).
  * `image.repository: localhost/coffee-tracker`, `tag: "v1"`, `pullPolicy: Never` (forces Minikube to use the local Podman build).
  * `database.secretName: "coffee-db-secret"` (links Helm directly to Crossplane's output secret).
  * `podSecurityContext` & `containerSecurityContext` (enforces `runAsNonRoot: true`, `runAsUser: 1001`, `allowPrivilegeEscalation: false`, and `capabilities.drop: ["ALL"]`).
  * `resources` (`requests: 96Mi`, `limits: 192Mi`) tuned so 3 replicas consume `< 600 MB` RAM on a Fedora laptop.
  * `probes.liveness` & `probes.readiness` targeting `/healthz` on port `http`.
  * `serviceMonitor.enabled: false` initially so `helm install` succeeds before Prometheus CRDs are installed in Section 5.
* **`templates/_helpers.tpl`:** Separates immutable `selectorLabels` (`app.kubernetes.io/name`, `app.kubernetes.io/instance`) from metadata `labels` (`helm.sh/chart`, `app.kubernetes.io/version`) so future chart upgrades never fail Kubernetes' immutable `spec.selector` validation.
* **`templates/deployment.yaml`:** Injects all five keys from `coffee-db-secret` into the Python container via `envFrom: - secretRef:` and configures zero-downtime rolling updates (`maxSurge: 1`, `maxUnavailable: 0`).
* **`templates/service.yaml`:** Maps external Service port `80` to non-root container port `8000` (`targetPort: 8000`).
* **`templates/servicemonitor.yaml`:** Conditionally renders a `monitoring.coreos.com/v1` `ServiceMonitor` scraping `/metrics` every `15s`.

#### Expected Execution Output
```text
✅ Generated Helm chart in helm/coffee-tracker/
```

---

### Cell 3.1: Linting, Deploying, Smoke-Testing & Handing Off to GitOps

#### Executed Code
```python
run_cmd("helm lint ./helm/coffee-tracker")
run_cmd("helm upgrade --install coffee-tracker ./helm/coffee-tracker --wait")

start_port_forward("coffee-api", "default", "coffee-tracker", 8000, 80)

run_cmd("""curl -s -X POST http://localhost:8000/coffees -H "Content-Type: application/json" -d '{"bean_name": "Kenya AA Nyeri", "roastery": "Nordic Roast Lab", "origin_country": "Kenya", "brew_method": "Chemex", "rating": 5, "tasting_notes": "Bright blackcurrant acidity with silky caramel finish"}' | jq .""")
run_cmd("curl -s http://localhost:8000/coffees | jq .")

stop_port_forward("coffee-api")

run_cmd("helm uninstall coffee-tracker")
print("✅ Imperative release removed cleanly (Crossplane PostgreSQL database remains running).")
```

#### Line-by-Line Engineering Explanation
1. **`helm lint` & `helm upgrade --install --wait`:** Validates template syntax and deploys the application, waiting until the FastAPI pod connects to Crossplane-provisioned PostgreSQL, creates `coffee_logs`, and passes `/healthz`.
2. **End-to-End Integration Verification:** Opens a temporary port-forward on `localhost:8000`, persists a real JSON coffee tasting record via `POST /coffees`, and queries it back via `GET /coffees`.
3. **Clean Hand-Off to ArgoCD (`helm uninstall coffee-tracker`):** Removes the manual Helm release before Section 4 so ArgoCD can adopt and own the application cleanly from Git without resource ownership conflicts. Because PostgreSQL was provisioned separately by Crossplane (`04-claim.yaml`), the database and stored row remain intact!

#### Expected Execution Output
```text
$ helm lint ./helm/coffee-tracker
==> Linting ./helm/coffee-tracker
[INFO] Chart.yaml: icon is recommended

1 chart(s) linted, 0 chart(s) failed
$ helm upgrade --install coffee-tracker ./helm/coffee-tracker --wait
Release "coffee-tracker" does not exist. Installing it now.
NAME: coffee-tracker
LAST DEPLOYED: Mon Dec 21 23:12:04 2026
NAMESPACE: default
STATUS: deployed
REVISION: 1
✅ Port-forward 'coffee-api' active: http://localhost:8000 -> default/coffee-tracker:80
$ curl -s -X POST http://localhost:8000/coffees ... | jq .
{
  "id": 1,
  "bean_name": "Kenya AA Nyeri",
  "roastery": "Nordic Roast Lab",
  "origin_country": "Kenya",
  "brew_method": "Chemex",
  "rating": 5,
  "tasting_notes": "Bright blackcurrant acidity with silky caramel finish",
  "created_at": "2026-12-21T22:12:08.419204Z"
}
🛑 Stopped port-forward 'coffee-api'.
$ helm uninstall coffee-tracker
release "coffee-tracker" uninstalled
✅ Imperative release removed cleanly (Crossplane PostgreSQL database remains running).
```

---

## Section 4: Phase 4 — Full Automation (GitOps with ArgoCD)

### Cell 4.0: Installing ArgoCD & Exposing the Web UI

#### Executed Code
```python
argocd_dir = REPO_ROOT / "argocd"
argocd_dir.mkdir(exist_ok=True)

(argocd_dir / "app-coffee-tracker.yaml").write_text(f"""apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: coffee-tracker-app
  namespace: argocd
  finalizers:
    - resources-finalizer.argocd.argoproj.io
spec:
  project: default
  source:
    repoURL: https://github.com/{GITHUB_USER}/cloud-native-coffee-tracker.git
    targetRevision: HEAD
    path: helm/coffee-tracker
    helm:
      releaseName: coffee-tracker
      valueFiles:
        - values.yaml
  destination:
    server: https://kubernetes.default.svc
    namespace: default
  syncPolicy:
    automated:
      prune: true
      selfHeal: true
    syncOptions:
      - CreateNamespace=true
      - RespectIgnoreDifferences=true
""")

run_cmd("kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -")
run_cmd("kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml")
run_cmd("kubectl wait --for=condition=available deployment argocd-server argocd-repo-server -n argocd --timeout=300s")

argo_pwd = run_cmd('kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d', capture=True)
print(f"🔑 ArgoCD Web UI Credentials -> URL: https://localhost:8080 | User: admin | Password: {argo_pwd}")

start_port_forward("argocd-ui", "argocd", "argocd-server", 8080, 443)
```

#### Line-by-Line Engineering Explanation
* **Idempotent Namespace Creation (`--dry-run=client -o yaml | kubectl apply -f -`):** Prevents `AlreadyExists` errors if the cell is re-executed.
* **Automated GitOps Policy (`prune: true` & `selfHeal: true`):** Configures ArgoCD to delete orphaned Kubernetes objects if removed from Git (`prune`) and to automatically revert any manual `kubectl scale` or `kubectl edit` drift back to the Git source of truth (`selfHeal`).
* **Initial Admin Secret Decoding:** Extracts `argocd-initial-admin-secret` using `jsonpath` and base64-decodes it directly in Python so the learner can immediately log into `https://localhost:8080`.

#### Expected Execution Output
```text
$ kubectl wait --for=condition=available deployment argocd-server argocd-repo-server -n argocd --timeout=300s
deployment.apps/argocd-server condition met
deployment.apps/argocd-repo-server condition met
🔑 ArgoCD Web UI Credentials -> URL: https://localhost:8080 | User: admin | Password: x9K2mP7vQ4wL8nR1
✅ Port-forward 'argocd-ui' active: http://localhost:8080 -> argocd/argocd-server:443
```

---

### Cell 4.1: Registering the Application & Live GitOps Scaling Test

#### Executed Code
```python
if GITHUB_USER == "<YOUR_USERNAME>":
    remote_url = run_cmd("git remote get-url origin", check=False, capture=True)
    match = re.search(r"github\.com[:/]([^/]+)/", remote_url)
    if match:
        GITHUB_USER = match.group(1)
        yaml_path = REPO_ROOT / "argocd" / "app-coffee-tracker.yaml"
        yaml_path.write_text(yaml_path.read_text().replace("<YOUR_USERNAME>", GITHUB_USER))
        print(f"🔄 Re-detected GitHub user '{GITHUB_USER}' and updated argocd/app-coffee-tracker.yaml")

if GITHUB_USER != "<YOUR_USERNAME>":
    run_cmd("kubectl apply -f argocd/app-coffee-tracker.yaml")
    time.sleep(5)
    run_cmd("kubectl get applications -n argocd")
else:
    print("⚠️ Please run 'git remote add origin https://github.com/<USER>/cloud-native-coffee-tracker.git' first.")
```

#### Line-by-Line Engineering Explanation
* **Self-Healing GitHub Remote Fallback:** Even if the Jupyter kernel restarted between Section 0.1 and Section 4.1—or if `git remote add origin` was added mid-session—Cell 4.1 automatically re-queries `git remote get-url origin`, updates `argocd/app-coffee-tracker.yaml` in place, and applies the ArgoCD `Application`.
* **Live Scaling Test (`replicaCount: 1 -> 3`):** Once pushed to GitHub, changing `replicaCount: 3` in `helm/coffee-tracker/values.yaml` and executing `git push` causes ArgoCD to detect `OutOfSync`, re-render the Helm chart, and roll out two additional FastAPI pods automatically—all sharing Crossplane's `coffee-db-secret` and PostgreSQL database.

#### Expected Execution Output
```text
$ kubectl apply -f argocd/app-coffee-tracker.yaml
application.argoproj.io/coffee-tracker-app created
$ kubectl get applications -n argocd
NAME                 SYNC STATUS   HEALTH STATUS
coffee-tracker-app   Synced        Healthy
```

#### Visual Verification Placeholder
> 📸 **Embed Screenshot 4 Here:** Capture the ArgoCD Web UI (`https://localhost:8080`) showing `coffee-tracker-app` in **Synced** (Green) and **Healthy** (Green) state with the full resource tree (`Deployment` $
ightarrow$ `ReplicaSet` $
ightarrow$ `3 Pods`, `Service`).
>
> `![Checkpoint 3: ArgoCD GitOps Resource Tree & Scaled Replicas](screenshots/04-argocd-gitops-tree.png)`

---

## Section 5: Phase 5 — Observability & Monitoring (Prometheus & Grafana)

### Cell 5.0: Deploying Resource-Tuned `kube-prometheus-stack` via ArgoCD

#### Executed Code Summary & Architectural Breakdown
Cell 5.0 writes `argocd/app-monitoring.yaml` and applies it to ArgoCD, deploying `kube-prometheus-stack` (`65.1.1`) into the `monitoring` namespace with five deliberate laptop optimizations:
1. **`alertmanager.enabled: false` & `nodeExporter.enabled: false`:** Saves ~250 MB RAM and avoids rootless Podman host-filesystem mount permission errors.
2. **`prometheusOperator.admissionWebhooks.enabled: false`:** Eliminates TLS webhook certificate bootstrap delays on single-node clusters.
3. **`serviceMonitorSelectorNilUsesHelmValues: false`:** Critical configuration allowing Prometheus to scrape `ServiceMonitor` resources across all namespaces (`default`) regardless of Helm release labels.
4. **Tightened Memory Caps:** Caps Prometheus server at `600Mi` (`retention: 2d`, `scrapeInterval: 15s`) and Grafana at `256Mi`.
5. **`ServerSideApply=true`:** Prevents Kubernetes' 262 KB client-side `last-applied-configuration` annotation limit from rejecting large Prometheus CRDs.

#### Expected Execution Output
```text
$ kubectl apply -f argocd/app-monitoring.yaml
application.argoproj.io/monitoring-stack created
⏳ Waiting for Prometheus & Grafana pods in namespace 'monitoring' (approx. 60-90s)...
$ kubectl wait --for=condition=available deployment prometheus-grafana -n monitoring --timeout=300s
deployment.apps/prometheus-grafana condition met
✅ Port-forward 'grafana-ui' active: http://localhost:3000 -> monitoring/prometheus-grafana:80
✅ Port-forward 'prometheus-ui' active: http://localhost:9090 -> monitoring/prometheus-kube-prometheus-prometheus:9090
📊 Grafana UI    -> http://localhost:3000 (User: admin | Password: coffee-admin-password)
🔥 Prometheus UI -> http://localhost:9090/targets
```

---

### Cell 5.1: Generating Coffee API Traffic & Verifying `/metrics` Scraping

#### Executed Code
```python
start_port_forward("coffee-api", "default", "coffee-tracker", 8000, 80)

sample_coffees = [
    '{"bean_name": "Ethiopia Yirgacheffe Kochere", "roastery": "The Barn Berlin", "origin_country": "Ethiopia", "brew_method": "V60 Pour Over", "rating": 5, "tasting_notes": "Bergamot, jasmine, bright citrus finish"}',
    '{"bean_name": "Colombia Pink Bourbon", "roastery": "Five Elephant", "origin_country": "Colombia", "brew_method": "Aeropress", "rating": 5, "tasting_notes": "Juicy blood orange and caramel sweetness"}',
    '{"bean_name": "Kenya Nyeri AA", "roastery": "Bonanza Coffee", "origin_country": "Kenya", "brew_method": "Chemex", "rating": 4, "tasting_notes": "Blackcurrant acidity, clean tea-like body"}',
    '{"bean_name": "Brazil Fazenda Ambiental", "roastery": "Hoppenworth & Ploch", "origin_country": "Brazil", "brew_method": "Espresso", "rating": 4, "tasting_notes": "Roasted hazelnut, dark chocolate"}',
    '{"bean_name": "Guatemala Huehuetenango", "roastery": "Man versus Machine", "origin_country": "Guatemala", "brew_method": "French Press", "rating": 3, "tasting_notes": "Balanced cocoa, mild red apple"}'
]

for payload in sample_coffees:
    run_cmd(f"curl -s -X POST http://localhost:8000/coffees -H 'Content-Type: application/json' -d '{payload}' > /dev/null")

for _ in range(25):
    run_cmd("curl -s http://localhost:8000/coffees > /dev/null")

run_cmd("curl -s http://localhost:8000/metrics | grep -E 'http_requests_total|coffee_'")
```

#### Line-by-Line Engineering Explanation
* **Realistic Workload Simulation:** Sends 5 distinct `POST /coffees` tasting entries across different roasteries and brew methods, followed by 25 `GET /coffees` read queries.
* **OpenMetrics Exposition Verification:** Queries `/metrics` and filters for `http_requests_total` (RED metrics) and `coffee_` (custom domain metrics), verifying that Prometheus receives both technical and business telemetry.

#### Expected Execution Output
```text
# HELP coffee_tastings_logged_total Total coffee tasting entries created
# TYPE coffee_tastings_logged_total counter
coffee_tastings_logged_total 5.0
# HELP coffee_logs_created_total Total number of coffee tastings logged, labeled by brew method and roastery
# TYPE coffee_logs_created_total counter
coffee_logs_created_total{brew_method="V60 Pour Over",roastery="The Barn Berlin"} 1.0
coffee_logs_created_total{brew_method="Aeropress",roastery="Five Elephant"} 1.0
coffee_logs_created_total{brew_method="Chemex",roastery="Bonanza Coffee"} 1.0
coffee_logs_created_total{brew_method="Espresso",roastery="Hoppenworth & Ploch"} 1.0
coffee_logs_created_total{brew_method="French Press",roastery="Man versus Machine"} 1.0
# HELP http_requests_total Total number of requests by method, status and handler.
# TYPE http_requests_total counter
http_requests_total{handler="/coffees",method="POST",status="201"} 5.0
http_requests_total{handler="/coffees",method="GET",status="200"} 25.0
```

#### Visual Verification Placeholders
> 📸 **Embed Screenshot 5 Here:** Capture Prometheus Targets (`http://localhost:9090/targets`) showing `serviceMonitor/default/coffee-tracker/0` with all active pod endpoints in green **`UP`** state.
>
> `![Checkpoint 4a: Prometheus ServiceMonitor Scrape Targets](screenshots/05-prometheus-targets.png)`

> 📸 **Embed Screenshot 6 Here:** Capture your imported Grafana Dashboard (`http://localhost:3000`, `monitoring/coffee-dashboard.json`) displaying Total Coffees Logged, Active Python API Pods, p95 Latency, HTTP Request Rate, and Python Pod Memory Footprint.
>
> `![Checkpoint 4b: Grafana Coffee Tracker Observability Dashboard](screenshots/06-grafana-dashboard.png)`

---

## Section 6: Troubleshooting Diagnostics & Safe Cluster Clean-Up

### Cell 6.0: Cluster-Wide Health & Memory Footprint Audit

#### Executed Code
```python
run_cmd("kubectl get pods -A")
run_cmd("kubectl get coffeedatabase -A")
run_cmd("kubectl get applications -n argocd")
run_cmd("podman stats --no-stream")
```

#### Line-by-Line Engineering Explanation
Executes a comprehensive four-point health snapshot across all Kubernetes namespaces (`default`, `crossplane-system`, `argocd`, `monitoring`, `kube-system`), verifies Crossplane claim readiness, confirms ArgoCD synchronization status, and reports exact host CPU and RAM consumption via `podman stats --no-stream`.

#### Expected Execution Output
```text
$ kubectl get pods -A
NAMESPACE           NAME                                                         READY   STATUS    RESTARTS   AGE
argocd              argocd-application-controller-0                              1/1     Running   0          14m
argocd              argocd-repo-server-6e7f8a9b0-v5c6x                           1/1     Running   0          14m
argocd              argocd-server-7a8b9c0d1-z1y2w                                1/1     Running   0          14m
crossplane-system   crossplane-7d8f9b6c4d-x9k2p                                  1/1     Running   0          22m
crossplane-system   provider-helm-9a8b7c6d5-k4m2n                                1/1     Running   0          21m
crossplane-system   provider-sql-4f5e6d7c8-p9q1r                                 1/1     Running   0          21m
default             coffee-tracker-6b8d9f7c4d-4k9m2                              1/1     Running   0          9m
default             coffee-tracker-6b8d9f7c4d-8x7n1                              1/1     Running   0          9m
default             coffee-tracker-6b8d9f7c4d-p3w5v                              1/1     Running   0          9m
default             postgres-coffee-engine-postgresql-0                          1/1     Running   0          19m
monitoring          prometheus-grafana-5c8d9e7f6-m2n4b                           3/3     Running   0          6m
monitoring          prometheus-kube-state-metrics-7b6a5c4d3-x8z9y                1/1     Running   0          6m
monitoring          prometheus-prometheus-kube-prometheus-prometheus-0           2/2     Running   0          6m
monitoring          prometheus-prometheus-operator-6d5c4b3a2-w1v2u               1/1     Running   0          6m

$ podman stats --no-stream
ID            NAME        CPU %   MEM USAGE / LIMIT   MEM %   NET IO              BLOCK IO
3f8a9c2d1e10  minikube    14.25%  4.68GB / 7.52GB     62.23%  312MB / 84.5MB      1.42GB / 2.18GB
```

---

### Cell 6.1: Graceful Teardown of Port-Forwards & Minikube Lifecycle Control

#### Executed Code
```python
CLEANUP_MODE = "port-forwards"

stop_all_port_forwards()

if CLEANUP_MODE == "pause":
    run_cmd("minikube stop")
    print("😴 Minikube cluster paused cleanly.")
elif CLEANUP_MODE == "destroy":
    run_cmd("minikube delete --all --purge")
    print("🧹 Minikube cluster and volumes purged completely.")
else:
    print("✅ Background port-forwards stopped; Minikube cluster remains active.")
```

#### Line-by-Line Engineering Explanation
* **`stop_all_port_forwards()`:** Iterates through `BACKGROUND_PROCS` and cleanly terminates every background `kubectl port-forward` tunnel (`coffee-api`, `argocd-ui`, `grafana-ui`, `prometheus-ui`) so no orphaned processes hold local ports `3000`, `8000`, `8080`, or `9090`.
* **Three-Tier Lifecycle Control (`CLEANUP_MODE`):**
  * `"port-forwards"`: Leaves Minikube running while closing browser tunnels.
  * `"pause"` (`minikube stop`): Halts the Minikube container cleanly to free CPU/RAM while preserving all PostgreSQL data, Crossplane providers, and ArgoCD applications for your next study session.
  * `"destroy"` (`minikube delete --all --purge`): Completely removes the cluster, Podman volumes, and cached images to reclaim all disk space.

#### Expected Execution Output
```text
🛑 Stopped port-forward 'argocd-ui'.
🛑 Stopped port-forward 'grafana-ui'.
🛑 Stopped port-forward 'prometheus-ui'.
🛑 Stopped port-forward 'coffee-api'.
✅ Background port-forwards stopped; Minikube cluster remains active.
```

---

## Summary of Architectural & Operational Achievements

By completing and executing every cell in `Project_46_Cloud_Native_Coffee_Tracker.ipynb`, you have demonstrated end-to-end mastery of modern cloud-native engineering on a zero-cost local Fedora workstation:

| Phase | Core Technologies | Engineering Milestone Achieved |
| :--- | :--- | :--- |
| **0. Host & Cluster** | Fedora Linux, SELinux, `systemd`, Podman, Minikube | Configured a rootless, socket-activated single-node Kubernetes cluster tuned for laptop memory boundaries. |
| **1. Packaging** | Python 3.11, FastAPI, Pydantic, OCI `Containerfile` | Built a non-root (`UID 1001`), Twelve-Factor web service with database retry resilience and loaded it into Minikube without external registries. |
| **2. Infrastructure** | Crossplane, `provider-helm`, `provider-sql`, PostgreSQL | Abstracted database provisioning behind a declarative `CoffeeDatabase` XRD/Composition that auto-generates Kubernetes connection `Secrets`. |
| **3. Delivery** | Helm v3 (`Chart.yaml`, `values.yaml`, Templates) | Parameterized deployments, non-root security contexts, health probes, and secret mounting into a reusable release. |
| **4. GitOps** | GitHub, ArgoCD (`Application`, `prune`, `selfHeal`) | Eliminated imperative deployments in favor of continuous Git reconciliation and live horizontal scaling (`1 -> 3` pods). |
| **5. Observability** | Prometheus Operator, `ServiceMonitor`, Grafana, K9s | Scraped RED golden signals alongside custom coffee tasting metrics and visualized live dashboards in the browser. |
