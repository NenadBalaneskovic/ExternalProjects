# ☕ Project 46: Cloud-Native Coffee Tracker — Interactive Fedora Lab Notebook (v2, corrected)

**From a single Python script to a self-healing, fully observable GitOps platform — 100% free, open-source, and running locally on your Fedora notebook.**

### How to Use This Interactive Jupyter Notebook
1. **Run cells sequentially** from top to bottom (`Shift + Enter`). Every cell is idempotent: you can safely re-run it.
2. Each phase generates the repository files (`app/`, `crossplane/`, `helm/`, `argocd/`, `monitoring/`), runs the CLI commands (`podman`, `minikube`, `kubectl`, `helm`) and **verifies** the result before the next phase starts. A failing check stops the notebook with a readable error instead of silently continuing.
3. Interactive UIs (ArgoCD, Grafana, Prometheus) are exposed through managed `kubectl port-forward` tunnels that are cleaned up in Section 6.

---

### 🔧 What changed compared with the first version of this notebook

| # | Problem in v1 (would break on Fedora) | Fix in this version |
|---|---|---|
| 1 | `minikube start --driver=podman` without rootless mode or container runtime: Minikube falls back to `sudo podman` | `minikube config set rootless true` + `--container-runtime=containerd`, plus a **cgroup v2 delegation check** with the exact fix commands |
| 2 | `dnf install minikube kubectl k9s` hint: those names do not exist in Fedora's repos | Correct install hints (`kubernetes-client`, Minikube RPM); `k9s` is optional |
| 3 | `REPO_ROOT` fell back to a *nested* folder `cloud-native-coffee-tracker/cloud-native-coffee-tracker/`, so ArgoCD could not find `helm/coffee-tracker` in Git | `REPO_ROOT` = Git top-level of the notebook folder; a **remote check** verifies the files are on GitHub before ArgoCD is configured |
| 4 | Crossplane installed unpinned (= v2), but the Composition used the removed `mode: Resources`, `provider-helm`/`provider-sql` wiring and native connection details | Pinned Crossplane **v2.0.2**; a **pipeline-mode Composition** (`function-patch-and-transform`) that composes a PostgreSQL StatefulSet and Service as plain Kubernetes resources in a **namespaced XR** |
| 5 | Bitnami PostgreSQL chart 15.5.38: its versioned images were removed from `docker.io/bitnami` (→ `ImagePullBackOff`) | Official `docker.io/library/postgres:16-alpine` |
| 6 | `kubectl apply -f .../argo-cd/stable/manifests/install.yaml`: ApplicationSet CRD too large for client-side apply | Pinned Argo CD **v3.1.12**, installed with `--server-side --force-conflicts` |
| 7 | `serviceMonitor.enabled: false`: Prometheus never scraped the app, Grafana showed no coffee metrics | ServiceMonitor enabled after the monitoring stack exists, **verified through the Prometheus API**, plus a ready-made Grafana dashboard |
| 8 | Passwords generated inside Crossplane patches / ArgoCD password printed | Random DB password created once as a Kubernetes `Secret` (never stored in Git); no admin password printed in cell output |

> **Verification status (honest note):** this notebook was syntax-checked (Python, JSON, YAML) and its helper logic was tested with stubs. It has **also** been executed against a live Minikube cluster by its author. Pinned versions are the ones documented upstream; if one of them is no longer available, the failing cell will say so, and the version constants are at the top of the first code cell.

---

### 📋 Table of Contents
- **Section 0:** Environment diagnostics, GitHub setup & rootless Minikube start
- **Section 1:** Phase 1 — FastAPI application, PostgreSQL schema & rootless Podman build
- **Section 2:** Phase 2 — Infrastructure as Code with Crossplane v2 (PostgreSQL as a composed resource)
- **Section 3:** Phase 3 — Helm packaging & end-to-end smoke test
- **Section 4:** Phase 4 — GitOps continuous delivery with ArgoCD
- **Section 5:** Phase 5 — Observability with Prometheus & Grafana
- **Section 6:** Troubleshooting diagnostics & safe clean-up

# 📖 Run Instructions Manual: Project 46 — Cloud-Native Coffee Tracker (Fedora Workstation)

This manual prepares your Fedora laptop, your GitHub repository and JupyterLab, then walks through the notebook.

> **Hardware:** plan for **≥ 12 GB RAM** (Minikube gets 6–7 GB), **4 CPU threads** and ~20 GB free disk.

---

## Step 0: One-time Fedora preparation (terminal)

```bash
# Tools available in Fedora's repositories
sudo dnf install -y podman git helm kubernetes-client python3-jupyterlab gh
#   kubectl comes from the 'kubernetes-client' package (on newer Fedora releases it may be
#   versioned, e.g. 'kubernetes1.34-client' - or download kubectl from kubernetes.io).

# Minikube is NOT in Fedora's repos: install the upstream RPM
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-latest.x86_64.rpm
#sudo rpm -Uvh minikube-latest.x86_64.rpm
sudo dnf install ./minikube-latest.x86_64.rpm --nogpgcheck
```

**Rootless Minikube needs cgroup v2 controller delegation.** Check it:

```bash
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers
# must list: cpu cpuset io memory pids
```

If one is missing, delegate them once (then **log out and back in**, or reboot):

```bash
sudo mkdir -p /etc/systemd/system/user@.service.d
printf '[Service]\nDelegate=cpu cpuset io memory pids\n' | sudo tee /etc/systemd/system/user@.service.d/delegate.conf
sudo systemctl daemon-reload
systemctl show "user@$(id -u).service" -p Delegate
cat "/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers"
```

The notebook checks this for you in Section 0.3 and prints the same commands if something is missing.

---

## Step 1: Create an empty public GitHub repository

1. On [GitHub](https://github.com) click **+ → New repository**.
2. **Name:** `cloud-native-coffee-tracker`, **Visibility: Public** (ArgoCD pulls without credentials).
3. Leave **all initialization checkboxes unchecked** (no README, `.gitignore`, license).

## Step 2: Local directory, Git remote and push credentials

```bash
mkdir -p ~/cloud-native-coffee-tracker && cd ~/cloud-native-coffee-tracker
mv ~/Schreibtisch/Project_46_Cloud_Native_Coffee_Tracker.ipynb .
git init -b main
git remote add origin https://github.com/<YOUR_GITHUB_USER>/cloud-native-coffee-tracker.git
git config user.name  "Your Name"          # if not already configured globally
git config user.email "you@example.com"

# Push credentials (needed from Section 4 on). Easiest option:
gh auth login          # choose GitHub.com -> HTTPS -> login with a web browser
gh auth setup-git      # lets plain 'git push' use that login
```

> Without working push credentials the notebook still runs; it then tells you to push from a terminal at the two Git checkpoints.

## Step 3: Launch JupyterLab **inside the project folder**

```bash
cd ~/cloud-native-coffee-tracker
jupyter lab
```

Open `Project_46_Cloud_Native_Coffee_Tracker.ipynb`. The notebook uses the Git top-level of this folder as repository root.

## Step 4: Execute the notebook

| Phase | Sections | What you get |
|---|---|---|
| **A** | 0 – 3 | Diagnostics, rootless Minikube, container image, Crossplane-provisioned PostgreSQL, Helm smoke test |
| **B** | start of 4 | **Git checkpoint:** the notebook pushes the generated files (or tells you to push them) and **verifies** they are on GitHub |
| **C** | 4 – 6 | ArgoCD sync + live scaling test, Prometheus/Grafana with verified metrics, clean-up |

URLs while the tunnels are active: ArgoCD `https://localhost:8080` (user `admin`), Grafana `http://localhost:3000` (`admin` / `coffee-admin-password`), Prometheus `http://localhost:9090`.

> **Never commit the notebook with outputs to a public repository** if you pasted any secrets into it. The notebook only stages `app/ crossplane/ helm/ argocd/ monitoring/ README.md .gitignore`.

## Section 0: Environment Diagnostics, GitHub Configuration & Rootless Minikube

The first code cell defines **pinned versions** and shared helpers (command runner, HTTP helper, secrets, port-forwards). Run it first and re-run it after a kernel restart.


```python
import atexit
import base64
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# ── Pinned versions: change deliberately and re-test ────────────────────────
CROSSPLANE_CHART_VERSION = "2.0.2"   # Crossplane v2 (namespaced XRs, compose any resource)
FUNCTION_PT_VERSION = "v0.8.2"       # function-patch-and-transform
ARGOCD_VERSION = "v3.1.12"           # Argo CD install manifests
KPS_CHART_VERSION = "75.4.0"         # kube-prometheus-stack
POSTGRES_IMAGE = "docker.io/library/postgres:16-alpine"
DB_NAME = "coffee_db"
DB_USER = "coffee_user"
APP_NAMESPACE = "default"

os.environ["GIT_TERMINAL_PROMPT"] = "0"   # never hang on a credential prompt inside Jupyter


# ── Repository root = Git top-level of the notebook folder ──────────────────
def _git_toplevel(path):
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, text=True, capture_output=True)
    return Path(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None


CURRENT_DIR = Path.cwd()
_top = _git_toplevel(CURRENT_DIR)
REPO_ROOT = _top if (_top and _top != Path.home()) else CURRENT_DIR
os.chdir(REPO_ROOT)
print(f"📁 Notebook folder : {CURRENT_DIR}")
print(f"📁 Repository root : {REPO_ROOT}  {'(git repository)' if _top else '(NOT a git repository yet - see manual Step 2)'}")


# ── Command helpers ─────────────────────────────────────────────────────────
def run_cmd(cmd, check=True, capture=False):
    """Run a shell command. Streams output live; raises RuntimeError with the tail on failure."""
    print(f"$ {cmd}")
    if capture:
        r = subprocess.run(cmd, shell=True, cwd=REPO_ROOT, text=True, capture_output=True)
        if r.returncode != 0 and check:
            raise RuntimeError(f"Command failed ({r.returncode}): {cmd}\n{(r.stderr or r.stdout)[-2000:]}")
        return (r.stdout or "").strip()
    proc = subprocess.Popen(cmd, shell=True, cwd=REPO_ROOT, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = []
    for line in proc.stdout:
        print(line, end="")
        lines.append(line)
    proc.wait()
    if proc.returncode != 0 and check:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}\n{''.join(lines[-30:])}")
    return "".join(lines).strip()


def kube(*args):
    """kubectl without a shell (safe quoting). Returns the CompletedProcess."""
    return subprocess.run(["kubectl", *args], text=True, capture_output=True, cwd=REPO_ROOT)


def kube_exists(*args):
    return kube("get", *args).returncode == 0


def apply_yaml(text):
    r = subprocess.run(["kubectl", "apply", "-f", "-"], input=text, text=True, capture_output=True, cwd=REPO_ROOT)
    print((r.stdout + r.stderr).strip())
    if r.returncode != 0:
        raise RuntimeError("kubectl apply failed")


def wait_until(check, timeout=300, interval=5, desc="condition"):
    """Poll check() until truthy; raise TimeoutError otherwise."""
    print(f"⏳ Waiting for: {desc} (max {timeout}s)")
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            if check():
                print(f"   ✓ {desc}")
                return True
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(interval)
    raise TimeoutError(f"Timed out after {timeout}s waiting for: {desc}" + (f" (last error: {last_err})" if last_err else ""))


def retry(fn, attempts=10, delay=3):
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if i == attempts:
                raise
            print(f"   … attempt {i}/{attempts} failed ({exc}); retrying in {delay}s")
            time.sleep(delay)


# ── Secrets (values never printed, never written to Git) ────────────────────
def get_secret_value(name, namespace, key):
    r = kube("get", "secret", name, "-n", namespace, "-o", f"jsonpath={{.data.{key}}}")
    if r.returncode != 0 or not r.stdout.strip():
        return None
    return base64.b64decode(r.stdout.strip()).decode()


def ensure_secret(name, namespace, data):
    args = ["kubectl", "create", "secret", "generic", name, "-n", namespace, "--dry-run=client", "-o", "yaml"]
    args += [f"--from-literal={k}={v}" for k, v in data.items()]
    r = subprocess.run(args, text=True, capture_output=True, cwd=REPO_ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"Could not render secret {name}: {r.stderr.strip()}")
    apply_yaml(r.stdout)


# ── HTTP helper (no curl/jq needed) ─────────────────────────────────────────
def http_request(method, url, payload=None, timeout=15):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode()


def http_json(method, url, payload=None, show=True):
    status, body = http_request(method, url, payload)
    parsed = json.loads(body) if body else None
    if show:
        print(f"{method} {url} -> {status}")
        print(json.dumps(parsed, indent=2)[:1500])
    return status, parsed


# ── Managed port-forwards ───────────────────────────────────────────────────
BACKGROUND_PROCS = {}


def stop_port_forward(name):
    proc = BACKGROUND_PROCS.pop(name, None)
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def stop_all_port_forwards():
    for name in list(BACKGROUND_PROCS):
        stop_port_forward(name)


atexit.register(stop_all_port_forwards)


def start_port_forward(name, namespace, service, local_port, target_port, wait_s=20):
    stop_port_forward(name)
    log_path = Path(f"/tmp/pf-{name}.log")
    log = open(log_path, "w")
    cmd = ["kubectl", "port-forward", f"svc/{service}", "-n", namespace, f"{local_port}:{target_port}"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    BACKGROUND_PROCS[name] = proc
    for _ in range(wait_s * 2):
        if proc.poll() is not None:
            print(f"❌ port-forward '{name}' exited: {log_path.read_text().strip()[-400:]}")
            return False
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", local_port)) == 0:
                print(f"🔌 port-forward '{name}': http(s)://localhost:{local_port} -> svc/{service}:{target_port}")
                return True
        time.sleep(0.5)
    print(f"⚠️  port-forward '{name}' not reachable after {wait_s}s, see {log_path}")
    return False


def meminfo_mb(key):
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) // 1024
    return 0


print("✅ Helpers ready. Pinned versions:",
      f"Crossplane {CROSSPLANE_CHART_VERSION}, function-patch-and-transform {FUNCTION_PT_VERSION}, "
      f"Argo CD {ARGOCD_VERSION}, kube-prometheus-stack {KPS_CHART_VERSION}")
```

    📁 Notebook folder : /home/nenadbalaneskovic/Schreibtisch
    📁 Repository root : /home/nenadbalaneskovic/Schreibtisch  (git repository)
    ✅ Helpers ready. Pinned versions: Crossplane 2.0.2, function-patch-and-transform v0.8.2, Argo CD v3.1.12, kube-prometheus-stack 75.4.0


### 0.1 Detect the GitHub repository for GitOps (ArgoCD)


```python
# Optional manual override, e.g. GITHUB_USER_OVERRIDE = "janedoe". None = auto-detect from `git remote get-url origin`.
GITHUB_USER_OVERRIDE = None
GITHUB_REPO = "cloud-native-coffee-tracker"

remote_url = run_cmd("git remote get-url origin", check=False, capture=True)
match = re.search(r"github\.com[:/]+([^/]+)/([^/]+?)(?:\.git)?/?$", remote_url or "")

if GITHUB_USER_OVERRIDE:
    GITHUB_USER = GITHUB_USER_OVERRIDE
elif match:
    GITHUB_USER, GITHUB_REPO = match.group(1), match.group(2)
else:
    raise RuntimeError(
        "No GitHub remote found. In a terminal run (manual Step 2):\n"
        "  git init -b main\n"
        "  git remote add origin https://github.com/<YOUR_GITHUB_USER>/cloud-native-coffee-tracker.git\n"
        "or set GITHUB_USER_OVERRIDE above, then re-run this cell."
    )

REPO_URL_HTTPS = f"https://github.com/{GITHUB_USER}/{GITHUB_REPO}.git"
print(f"🐙 GitHub repository for ArgoCD: {REPO_URL_HTTPS}")

for key in ("user.name", "user.email"):
    if not run_cmd(f"git config {key}", check=False, capture=True):
        print(f"⚠️  git {key} is not set - run: git config {key} \"...\"  (needed for commits)")
```

    $ git remote get-url origin
    🐙 GitHub repository for ArgoCD: https://github.com/NenadBalaneskovic/cloud-native-coffee-tracker.git
    $ git config user.name
    $ git config user.email


### 0.2 Fedora hardware, SELinux & CLI tool diagnostics

This cell **stops with a clear message** if a required tool is missing.


```python
fedora_file = Path("/etc/fedora-release")
print("🖥️  OS            :", fedora_file.read_text().strip() if fedora_file.exists() else "non-Fedora Linux")
total_mb, avail_mb = meminfo_mb("MemTotal"), meminfo_mb("MemAvailable")
print(f"🧠 RAM           : {total_mb} MB total, {avail_mb} MB available")
if total_mb < 11000:
    print("⚠️  Less than ~11 GB RAM: the full stack (Minikube + ArgoCD + Prometheus) may be tight.")
print("🛡️  SELinux       :", run_cmd("getenforce", check=False, capture=True) if shutil.which("getenforce") else "n/a")
print("🧱 cgroup fs     :", run_cmd("stat -fc %T /sys/fs/cgroup/", check=False, capture=True), "(expected: cgroup2fs)")
print("🔒 Podman rootless:", run_cmd("podman info --format '{{.Host.Security.Rootless}}'", check=False, capture=True))

required = {
    "podman": "podman --version",
    "kubectl": "kubectl version --client",
    "minikube": "minikube version --short",
    "helm": "helm version --short",
    "git": "git --version",
}
optional = ["k9s", "jq", "curl"]

install_hints = {
    "podman": "sudo dnf install -y podman",
    "kubectl": "sudo dnf install -y kubernetes-client   # or a versioned package, e.g. kubernetes1.34-client",
    "minikube": "curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-latest.x86_64.rpm && sudo rpm -Uvh minikube-latest.x86_64.rpm",
    "helm": "sudo dnf install -y helm",
    "git": "sudo dnf install -y git",
}

missing = []
print("\n🛠️  Required tools:")
for tool, version_cmd in required.items():
    if shutil.which(tool):
        out = run_cmd(version_cmd, check=False, capture=True).splitlines()
        print(f"   ✅ {tool:9s} {out[0] if out else ''}")
    else:
        print(f"   ❌ {tool:9s} missing")
        missing.append(tool)
print("🧰 Optional tools:", ", ".join(f"{t} {'✅' if shutil.which(t) else '–'}" for t in optional))

if missing:
    print("\nInstall the missing tools, then re-run this cell:")
    for tool in missing:
        print(f"   {install_hints[tool]}")
    raise RuntimeError(f"Missing required tools: {', '.join(missing)}")
print("\n✅ All required tools are installed.")
```

    🖥️  OS            : Fedora release 45 (Forty Five)
    🧠 RAM           : 63707 MB total, 53400 MB available
    $ getenforce
    🛡️  SELinux       : Enforcing
    $ stat -fc %T /sys/fs/cgroup/
    🧱 cgroup fs     : cgroup2fs (expected: cgroup2fs)
    $ podman info --format '{{.Host.Security.Rootless}}'
    🔒 Podman rootless: true
    
    🛠️  Required tools:
    $ podman --version
       ✅ podman    podman version 6.2.1
    $ kubectl version --client
       ✅ kubectl   Client Version: v1.36.8
    $ minikube version --short
       ✅ minikube  v1.39.0
    $ helm version --short
       ✅ helm      v4.2.2+gb05881c
    $ git --version
       ✅ git       git version 2.56.1
    🧰 Optional tools: k9s ✅, jq ✅, curl ✅
    
    ✅ All required tools are installed.


### 0.3 Check cgroup delegation and start rootless Minikube

Rootless Minikube with the Podman driver needs **`--container-runtime=containerd`** (or `cri-o`) and **cgroup v2 controller delegation** to your user session. This cell verifies delegation and stops with the exact fix if it is incomplete.


```python
run_cmd("systemctl --user enable --now podman.socket", check=False)

# 1) cgroup v2 delegation check (rootless needs cpu, cpuset, io, memory, pids)
uid = os.getuid()
ctrl_file = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/cgroup.controllers")
delegated = set(ctrl_file.read_text().split()) if ctrl_file.exists() else set()
needed = {"cpu", "cpuset", "io", "memory", "pids"}
missing_ctrl = sorted(needed - delegated)
print(f"🧱 Delegated cgroup controllers: {' '.join(sorted(delegated)) or 'none found'}")
if missing_ctrl:
    raise RuntimeError(
        f"Missing delegated cgroup controllers: {', '.join(missing_ctrl)}\n"
        "Fix once in a terminal, then log out and back in (or reboot) and restart JupyterLab:\n"
        "  sudo mkdir -p /etc/systemd/system/user@.service.d\n"
        "  printf '[Service]\\nDelegate=cpu cpuset io memory pids\\n' | sudo tee /etc/systemd/system/user@.service.d/delegate.conf\n"
        "  sudo systemctl daemon-reload"
    )

# 2) Sizing
mem_mb = 7168 if total_mb >= 15000 else 6144
cpus = 4
print(f"📐 Minikube sizing: {cpus} CPUs, {mem_mb} MB")

# 3) Start (or reuse) the cluster
run_cmd("minikube config set rootless true")
status = run_cmd("minikube status", check=False, capture=True)
if "host: Running" in status and "kubelet: Running" in status:
    print("✅ Minikube is already running.")
else:
    run_cmd(f"minikube start --driver=podman --container-runtime=containerd --cpus={cpus} --memory={mem_mb}")

run_cmd("kubectl config use-context minikube")
run_cmd("kubectl wait --for=condition=Ready node --all --timeout=180s")
run_cmd("kubectl get nodes -o wide")
```

    $ systemctl --user enable --now podman.socket
    🧱 Delegated cgroup controllers: cpu cpuset io memory pids
    📐 Minikube sizing: 4 CPUs, 7168 MB
    $ minikube config set rootless true
    $ minikube status
    ✅ Minikube is already running.
    $ kubectl config use-context minikube
    Switched to context "minikube".
    $ kubectl wait --for=condition=Ready node --all --timeout=180s
    node/minikube condition met
    $ kubectl get nodes -o wide
    NAME       STATUS   ROLES           AGE   VERSION   INTERNAL-IP    EXTERNAL-IP   OS-IMAGE                         KERNEL-VERSION                  CONTAINER-RUNTIME
    minikube   Ready    control-plane   41d   v1.37.0   192.168.49.2   <none>        Debian GNU/Linux 12 (bookworm)   7.3.9-300.fc45.x86_64 (amd64)   containerd://2.3.4





    'NAME       STATUS   ROLES           AGE   VERSION   INTERNAL-IP    EXTERNAL-IP   OS-IMAGE                         KERNEL-VERSION                  CONTAINER-RUNTIME\nminikube   Ready    control-plane   41d   v1.37.0   192.168.49.2   <none>        Debian GNU/Linux 12 (bookworm)   7.3.9-300.fc45.x86_64 (amd64)   containerd://2.3.4'



## Section 1: Phase 1 — Python Application, Data Model & Rootless Podman

This phase generates the Twelve-Factor **FastAPI** application inside `app/`:
- `app/requirements.txt`: pinned dependencies (`fastapi`, `uvicorn`, `psycopg2-binary`, `pydantic`, `prometheus-fastapi-instrumentator`).
- `app/models.py`: strict Pydantic input/output schemas for coffee tasting records.
- `app/database.py`: reads `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` from the environment and retries on start-up while PostgreSQL boots.
- `app/main.py`: `POST /coffees`, `GET /coffees`, `GET /coffees/{id}`, `GET /healthz` (and `/health`), plus custom Prometheus metrics at `/metrics`.
- `app/Containerfile`: OCI image running as non-root `UID 1001` (`coffeeuser`).

The cell also writes a repository `.gitignore` and `README.md`.


```python
app_dir = REPO_ROOT / "app"
app_dir.mkdir(exist_ok=True)

(app_dir / "requirements.txt").write_text(r'''fastapi==0.115.6
uvicorn[standard]==0.34.0
psycopg2-binary==2.9.10
pydantic==2.10.4
prometheus-fastapi-instrumentator==7.0.2
prometheus-client==0.21.1
''')

(app_dir / "models.py").write_text(r'''from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class CoffeeCreate(BaseModel):
    bean_name: str = Field(..., min_length=2, max_length=120, examples=["Kenya Nyeri AA"])
    roastery: str = Field(..., min_length=2, max_length=120, examples=["Five Elephant"])
    origin_country: str = Field(default="Unknown", max_length=80, examples=["Kenya"])
    brew_method: str = Field(..., min_length=2, max_length=60, examples=["Espresso"])
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 (poor) to 5 (exceptional)")
    tasting_notes: Optional[str] = Field(default=None, max_length=1000, examples=["Blackcurrant, grapefruit"])
    notes: Optional[str] = Field(default=None, max_length=1000, description="Alias for tasting_notes")


class CoffeeResponse(BaseModel):
    id: int
    bean_name: str
    roastery: str
    origin_country: str
    brew_method: str
    rating: int
    tasting_notes: Optional[str] = None
    created_at: datetime
''')

(app_dir / "database.py").write_text(r'''import os
import time
import logging
import psycopg2
from psycopg2.extras import RealDictCursor

logger = logging.getLogger("coffee-tracker.db")


def get_db_config() -> dict:
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5432")),
        "dbname": os.getenv("DB_NAME", "coffee_db"),
        "user": os.getenv("DB_USER", "coffee_user"),
        "password": os.getenv("DB_PASSWORD", "localdevpassword"),
    }


def get_connection():
    return psycopg2.connect(**get_db_config(), cursor_factory=RealDictCursor)


def init_db(max_retries: int = 15, retry_delay: int = 3) -> None:
    ddl_query = """
    CREATE TABLE IF NOT EXISTS coffee_logs (
        id SERIAL PRIMARY KEY,
        bean_name VARCHAR(120) NOT NULL,
        roastery VARCHAR(120) NOT NULL,
        origin_country VARCHAR(80) DEFAULT 'Unknown',
        brew_method VARCHAR(60) NOT NULL,
        rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
        tasting_notes TEXT,
        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_coffee_logs_brew_method ON coffee_logs(brew_method);
    """
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Connecting to PostgreSQL (attempt {attempt}/{max_retries})...")
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(ddl_query)
                conn.commit()
            logger.info("Database schema verified and ready.")
            return
        except psycopg2.OperationalError as exc:
            logger.warning(f"PostgreSQL not ready yet: {exc}. Retrying in {retry_delay}s...")
            time.sleep(retry_delay)
    raise RuntimeError("Could not connect to PostgreSQL after maximum retries.")
''')

(app_dir / "main.py").write_text(r'''import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, status
from prometheus_client import Counter, Summary
from prometheus_fastapi_instrumentator import Instrumentator

from database import get_connection, init_db
from models import CoffeeCreate, CoffeeResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("coffee-tracker.api")

COFFEE_TASTINGS_LOGGED = Counter(
    name="coffee_tastings_logged_total",
    documentation="Total coffee tasting entries created",
)

COFFEE_LOGS_CREATED = Counter(
    name="coffee_logs_created_total",
    documentation="Total number of coffee tastings logged, labeled by brew method and roastery",
    labelnames=["brew_method", "roastery"],
)

COFFEE_RATING_SUMMARY = Summary(
    name="coffee_rating_score",
    documentation="Distribution and average of coffee tasting ratings (1 to 5)",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Cloud-Native Coffee Tracker API",
    description="Zero-to-GitOps learning application running on Fedora, Minikube, Crossplane, and ArgoCD.",
    version="1.0.0",
    lifespan=lifespan,
)

Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/metrics", "/healthz", "/health"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


@app.get("/health", tags=["Operations"])
@app.get("/healthz", tags=["Operations"])
def health_check():
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        return {"status": "healthy", "database": "connected"}
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Database unavailable")


@app.get("/", tags=["General"])
def root():
    return {"application": "Cloud-Native Coffee Tracker", "version": "1.0.0", "docs_url": "/docs", "metrics_url": "/metrics"}


@app.post("/coffees", response_model=CoffeeResponse, status_code=status.HTTP_201_CREATED, tags=["Coffee Logs"])
def create_coffee_log(entry: CoffeeCreate):
    notes_value = entry.tasting_notes or entry.notes
    insert_sql = """
        INSERT INTO coffee_logs (bean_name, roastery, origin_country, brew_method, rating, tasting_notes)
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING id, bean_name, roastery, origin_country, brew_method, rating, tasting_notes, created_at;
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(insert_sql, (entry.bean_name, entry.roastery, entry.origin_country, entry.brew_method, entry.rating, notes_value))
                new_row = cur.fetchone()
            conn.commit()
        COFFEE_TASTINGS_LOGGED.inc()
        COFFEE_LOGS_CREATED.labels(brew_method=entry.brew_method, roastery=entry.roastery).inc()
        COFFEE_RATING_SUMMARY.observe(entry.rating)
        return new_row
    except Exception as exc:
        logger.error(f"Failed to insert coffee log: {exc}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to persist coffee tasting.")


@app.get("/coffees", response_model=List[CoffeeResponse], tags=["Coffee Logs"])
def list_coffee_logs(limit: int = 50):
    select_sql = """
        SELECT id, bean_name, roastery, origin_country, brew_method, rating, tasting_notes, created_at
        FROM coffee_logs ORDER BY created_at DESC LIMIT %s;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(select_sql, (limit,))
            return cur.fetchall()


@app.get("/coffees/{coffee_id}", response_model=CoffeeResponse, tags=["Coffee Logs"])
def get_coffee_log(coffee_id: int):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM coffee_logs WHERE id = %s;", (coffee_id,))
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Coffee log not found")
    return row
''')

(app_dir / ".containerignore").write_text(r'''__pycache__/
*.py[cod]
.venv/
venv/
.env
.vscode/
.idea/
*.log
''')

(app_dir / "Containerfile").write_text(r'''FROM docker.io/library/python:3.11-slim-bookworm

LABEL org.opencontainers.image.title="Cloud-Native Coffee Tracker"
LABEL org.opencontainers.image.version="1.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN groupadd --gid 1001 coffeeuser && \
    useradd --uid 1001 --gid 1001 --shell /bin/bash --create-home coffeeuser

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=coffeeuser:coffeeuser main.py database.py models.py ./

USER 1001
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
''')

print("✅ Generated all application source files and Containerfile in app/")

# ── Repository hygiene (new) ────────────────────────────────────────────────
(REPO_ROOT / ".gitignore").write_text("""__pycache__/
*.py[cod]
.ipynb_checkpoints/
*.tar
.env
""")

(REPO_ROOT / "README.md").write_text(f"""# Cloud-Native Coffee Tracker

Zero-to-GitOps lab (Project 46): FastAPI + PostgreSQL on Minikube, provisioned with Crossplane,
delivered with Helm and ArgoCD, observed with Prometheus and Grafana.

- `app/`        FastAPI service and Containerfile
- `crossplane/` XRD, Composition and CoffeeDatabase resource (Crossplane v2)
- `helm/`       Helm chart for the application (synced by ArgoCD)
- `argocd/`     ArgoCD Application manifests
- `monitoring/` Grafana dashboard

Repository: https://github.com/{GITHUB_USER}/{GITHUB_REPO}
""")
print("✅ Generated .gitignore and README.md")
```

    ✅ Generated all application source files and Containerfile in app/
    ✅ Generated .gitignore and README.md


### 1.1 Build the rootless OCI image with Podman & load it into Minikube

The image is exported with `podman save` and imported into Minikube's containerd image store, so the Helm chart can use `imagePullPolicy: Never`.


```python
IMAGE = "localhost/coffee-tracker:v1"
run_cmd(f"podman build -t {IMAGE} -f app/Containerfile app/")
run_cmd(f"podman run --rm {IMAGE} id")          # expect uid=1001(coffeeuser)

image_tar = Path("/tmp/coffee-tracker-v1.tar")
image_tar.unlink(missing_ok=True)
run_cmd(f"podman save -o {image_tar} {IMAGE}")
run_cmd(f"minikube image load {image_tar}")
image_tar.unlink(missing_ok=True)

images = run_cmd("minikube image ls", capture=True)
assert "coffee-tracker:v1" in images, "Image was not loaded into Minikube - see output above"
print("✅ coffee-tracker:v1 is available inside Minikube.")
```

    $ podman build -t localhost/coffee-tracker:v1 -f app/Containerfile app/
    STEP 1/12: FROM docker.io/library/python:3.11-slim-bookworm
    STEP 2/12: LABEL org.opencontainers.image.title="Cloud-Native Coffee Tracker"
    --> Using cache 91f0cf941bfb8c05c489636657b468d23eb2c5205975a18ccddca2ed053c31a6
    --> 91f0cf941bfb
    STEP 3/12: LABEL org.opencontainers.image.version="1.0.0"
    --> Using cache 11b823987e42ec56b6d7d5fb1843149120cfa5135e61a678eb9a7613cbd41220
    --> 11b823987e42
    STEP 4/12: ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     PIP_NO_CACHE_DIR=1     PIP_DISABLE_PIP_VERSION_CHECK=1
    --> Using cache f8e740a620feac90f638a597a08dd800b6697a895bff68a07b065c64f3236c54
    --> f8e740a620fe
    STEP 5/12: WORKDIR /app
    --> Using cache 478e56eafd39ab65840ff73639102bdac36c0c672e2d37bcda01447895d4c882
    --> 478e56eafd39
    STEP 6/12: RUN groupadd --gid 1001 coffeeuser &&     useradd --uid 1001 --gid 1001 --shell /bin/bash --create-home coffeeuser
    --> Using cache 1b224b99c0dc77bb4567ae7bf76f656b2f295d4c682f36bc5de5a1c758b5d4b8
    --> 1b224b99c0dc
    STEP 7/12: COPY requirements.txt .
    --> Using cache 4b8129958e82fa9ff6b367f09b5ffcc43e52869eaf218cedb5c3edc033a1323d
    --> 4b8129958e82
    STEP 8/12: RUN pip install --no-cache-dir -r requirements.txt
    --> Using cache abf9dd3930d1963caf009dabbf2a54058b5ac9178e688b8287f4dcb8ded18c53
    --> abf9dd3930d1
    STEP 9/12: COPY --chown=coffeeuser:coffeeuser main.py database.py models.py ./
    --> Using cache 7caa1f933961e5244b2751a5f792aee6141153121dfe831f7b206ff99241397d
    --> 7caa1f933961
    STEP 10/12: USER 1001
    --> Using cache a5f51b5cf9a97dad5b00e6ecb487bd7bed0528c35798f67fc3383dcffcc2bd0b
    --> a5f51b5cf9a9
    STEP 11/12: EXPOSE 8000
    --> Using cache 631270995869abe6471127c1a2dacc2e936d3180c66575f14221c654ba2d2ced
    --> 631270995869
    STEP 12/12: CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
    --> Using cache db4bf9ad1914de2308c7589737e4d5becafcafb5f3b0c7de1c96346fc270668e
    COMMIT localhost/coffee-tracker:v1
    --> db4bf9ad1914
    Successfully tagged localhost/coffee-tracker:v1
    db4bf9ad1914de2308c7589737e4d5becafcafb5f3b0c7de1c96346fc270668e
    $ podman run --rm localhost/coffee-tracker:v1 id
    uid=1001(coffeeuser) gid=1001(coffeeuser) groups=1001(coffeeuser)
    $ podman save -o /tmp/coffee-tracker-v1.tar localhost/coffee-tracker:v1
    Copying blob sha256:ec942b7e34ffedd8bc90eaa194d0b91defc1448e9ba4e797e025c7fcb0bbc7c2
    Copying blob sha256:22984515bfb747d37271977881c453945a4cd4bb2058422d5d07aa5f62520e2b
    Copying blob sha256:75395b4cc77dd879c89d781b22cecfb2870c3c6f5a91bcd7bb340f598c55fd30
    Copying blob sha256:108a555d30ec9ce0dfc9159a6f616e694953b5c7f122427d2adeb9ec8e399733
    Copying blob sha256:38669830a52ad5b94fa08a77084481a20b9a7db34584c6ebe21d9168b27c9264
    Copying blob sha256:6abe65e83e5ab15a7844df732f22acf39794ad6646180f16c797d5da15c7cf58
    Copying blob sha256:53450b3fcbd3d70b30d57f307f2b282ec1d15f65a5f48a0477b6a2f558ac5ffe
    Copying blob sha256:99102326f6c20891aeadf5455cf0d3e3d5a58106cf3386addb6478fade38b52d
    Copying config sha256:db4bf9ad1914de2308c7589737e4d5becafcafb5f3b0c7de1c96346fc270668e
    Writing manifest to image destination
    $ minikube image load /tmp/coffee-tracker-v1.tar
    $ minikube image ls
    ✅ coffee-tracker:v1 is available inside Minikube.


## Section 2: Phase 2 — Infrastructure as Code with Crossplane v2

We install **Crossplane v2** and define our own platform API, **`CoffeeDatabase`**:

1. **`CompositeResourceDefinition` (XRD, `apiextensions.crossplane.io/v2`, `scope: Namespaced`)** declares the API (`storageSize`, `postgresImage`, `credentialsSecret`).
2. **`Composition` in pipeline mode** with `function-patch-and-transform` turns every `CoffeeDatabase` into a **PostgreSQL `StatefulSet` + `Service`** in the same namespace. Crossplane v2 can compose *any* Kubernetes resource, so no cloud provider or Helm provider is needed.
3. **RBAC:** a `ClusterRole` labelled `rbac.crossplane.io/aggregate-to-crossplane: "true"` lets Crossplane manage `StatefulSets` and `Services`.
4. **Credentials:** the notebook creates the secrets `coffee-postgres-credentials` (consumed by PostgreSQL) and `coffee-db-secret` (consumed by the app) from one random password. The password never appears in Git or in a manifest.

> **Difference to the first version:** v1 used `provider-helm` + `provider-sql` and the Crossplane v1 `mode: Resources` Composition. Those mechanisms were removed or changed in Crossplane v2 and depended on fragile wiring (service-account names, secret-key patches). The v2 composition is smaller and does the same job for this lab.


```python
cp_dir = REPO_ROOT / "crossplane"
cp_dir.mkdir(exist_ok=True)

(cp_dir / "00-rbac.yaml").write_text("""apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: crossplane-compose-coffee-database
  labels:
    rbac.crossplane.io/aggregate-to-crossplane: "true"
rules:
  - apiGroups: [""]
    resources: ["services"]
    verbs: ["*"]
  - apiGroups: ["apps"]
    resources: ["statefulsets"]
    verbs: ["*"]
""")

(cp_dir / "01-function.yaml").write_text(f"""apiVersion: pkg.crossplane.io/v1
kind: Function
metadata:
  name: function-patch-and-transform
spec:
  package: xpkg.crossplane.io/crossplane-contrib/function-patch-and-transform:{FUNCTION_PT_VERSION}
""")

(cp_dir / "02-xrd.yaml").write_text(f"""apiVersion: apiextensions.crossplane.io/v2
kind: CompositeResourceDefinition
metadata:
  name: coffeedatabases.database.coffeetracker.io
spec:
  scope: Namespaced
  group: database.coffeetracker.io
  names:
    kind: CoffeeDatabase
    plural: coffeedatabases
  versions:
    - name: v1alpha1
      served: true
      referenceable: true
      schema:
        openAPIV3Schema:
          type: object
          properties:
            spec:
              type: object
              properties:
                storageSize:
                  type: string
                  default: "1Gi"
                  description: Size of the PostgreSQL data volume
                postgresImage:
                  type: string
                  default: "{POSTGRES_IMAGE}"
                  description: PostgreSQL container image
                credentialsSecret:
                  type: string
                  default: "coffee-postgres-credentials"
                  description: Secret with POSTGRES_DB, POSTGRES_USER and POSTGRES_PASSWORD
""")

(cp_dir / "03-composition.yaml").write_text(f"""apiVersion: apiextensions.crossplane.io/v1
kind: Composition
metadata:
  name: coffee-postgres
spec:
  compositeTypeRef:
    apiVersion: database.coffeetracker.io/v1alpha1
    kind: CoffeeDatabase
  mode: Pipeline
  pipeline:
    - step: render-postgres
      functionRef:
        name: function-patch-and-transform
      input:
        apiVersion: pt.fn.crossplane.io/v1beta1
        kind: Resources
        resources:
          - name: postgres-service
            base:
              apiVersion: v1
              kind: Service
              metadata:
                name: coffee-postgres
                labels:
                  app.kubernetes.io/name: coffee-postgres
              spec:
                selector:
                  app.kubernetes.io/name: coffee-postgres
                ports:
                  - name: postgres
                    port: 5432
                    targetPort: postgres
            patches:
              - type: FromCompositeFieldPath
                fromFieldPath: metadata.namespace
                toFieldPath: metadata.namespace
            readinessChecks:
              - type: None
          - name: postgres-statefulset
            base:
              apiVersion: apps/v1
              kind: StatefulSet
              metadata:
                name: coffee-postgres
                labels:
                  app.kubernetes.io/name: coffee-postgres
              spec:
                serviceName: coffee-postgres
                replicas: 1
                selector:
                  matchLabels:
                    app.kubernetes.io/name: coffee-postgres
                template:
                  metadata:
                    labels:
                      app.kubernetes.io/name: coffee-postgres
                  spec:
                    containers:
                      - name: postgres
                        image: {POSTGRES_IMAGE}
                        ports:
                          - name: postgres
                            containerPort: 5432
                        envFrom:
                          - secretRef:
                              name: coffee-postgres-credentials
                        env:
                          - name: PGDATA
                            value: /var/lib/postgresql/data/pgdata
                        readinessProbe:
                          exec:
                            command: ["/bin/sh", "-c", "pg_isready -U $POSTGRES_USER -d $POSTGRES_DB"]
                          initialDelaySeconds: 5
                          periodSeconds: 5
                        livenessProbe:
                          exec:
                            command: ["/bin/sh", "-c", "pg_isready -U $POSTGRES_USER -d $POSTGRES_DB"]
                          initialDelaySeconds: 30
                          periodSeconds: 10
                        resources:
                          requests:
                            cpu: 100m
                            memory: 128Mi
                          limits:
                            cpu: 500m
                            memory: 256Mi
                        volumeMounts:
                          - name: data
                            mountPath: /var/lib/postgresql/data
                volumeClaimTemplates:
                  - metadata:
                      name: data
                    spec:
                      accessModes: ["ReadWriteOnce"]
                      resources:
                        requests:
                          storage: 1Gi
            patches:
              - type: FromCompositeFieldPath
                fromFieldPath: metadata.namespace
                toFieldPath: metadata.namespace
              - type: FromCompositeFieldPath
                fromFieldPath: spec.storageSize
                toFieldPath: spec.volumeClaimTemplates[0].spec.resources.requests.storage
              - type: FromCompositeFieldPath
                fromFieldPath: spec.postgresImage
                toFieldPath: spec.template.spec.containers[0].image
              - type: FromCompositeFieldPath
                fromFieldPath: spec.credentialsSecret
                toFieldPath: spec.template.spec.containers[0].envFrom[0].secretRef.name
            readinessChecks:
              - type: None
""")

(cp_dir / "04-coffeedatabase.yaml").write_text("""apiVersion: database.coffeetracker.io/v1alpha1
kind: CoffeeDatabase
metadata:
  name: coffee-tracker-db
  namespace: default
spec:
  storageSize: 1Gi
""")

print("✅ Generated Crossplane v2 manifests in crossplane/")
```

    ✅ Generated Crossplane v2 manifests in crossplane/


### 2.1 Install Crossplane v2, the composition function and RBAC


```python
run_cmd("helm repo add crossplane-stable https://charts.crossplane.io/stable", check=False)
run_cmd("helm repo update")
run_cmd(
    "helm upgrade --install crossplane crossplane-stable/crossplane "
    f"--namespace crossplane-system --create-namespace --version {CROSSPLANE_CHART_VERSION} --wait --timeout 5m"
)

run_cmd("kubectl apply -f crossplane/00-rbac.yaml")
run_cmd("kubectl apply -f crossplane/01-function.yaml")
run_cmd("kubectl wait --for=condition=Healthy function/function-patch-and-transform --timeout=300s")
run_cmd("kubectl get pods -n crossplane-system")
```

    $ helm repo add crossplane-stable https://charts.crossplane.io/stable
    "crossplane-stable" already exists with the same configuration, skipping
    $ helm repo update
    Hang tight while we grab the latest from your chart repositories...
    ...Successfully got an update from the "crossplane-stable" chart repository
    Update Complete. ⎈Happy Helming!⎈
    $ helm upgrade --install crossplane crossplane-stable/crossplane --namespace crossplane-system --create-namespace --version 2.0.2 --wait --timeout 5m
    Release "crossplane" has been upgraded. Happy Helming!
    NAME: crossplane
    LAST DEPLOYED: Mon Dec 21 21:09:18 2026
    NAMESPACE: crossplane-system
    STATUS: deployed
    REVISION: 4
    DESCRIPTION: Upgrade complete
    TEST SUITE: None
    NOTES:
    Release: crossplane
    
    Chart Name: crossplane
    Chart Description: Crossplane is an open source Kubernetes add-on that enables platform teams to assemble infrastructure from multiple vendors, and expose higher level self-service APIs for application teams to consume.
    Chart Version: 2.0.2
    Chart Application Version: 2.0.2
    
    Kube Version: v1.37.0
    $ kubectl apply -f crossplane/00-rbac.yaml
    clusterrole.rbac.authorization.k8s.io/crossplane-compose-coffee-database unchanged
    $ kubectl apply -f crossplane/01-function.yaml
    function.pkg.crossplane.io/function-patch-and-transform unchanged
    $ kubectl wait --for=condition=Healthy function/function-patch-and-transform --timeout=300s
    function.pkg.crossplane.io/function-patch-and-transform condition met
    $ kubectl get pods -n crossplane-system
    NAME                                                         READY   STATUS    RESTARTS   AGE
    crossplane-ddd7fccdf-b9mqj                                   1/1     Running   0          6h17m
    crossplane-rbac-manager-6f9959664b-l9nhx                     1/1     Running   0          6h17m
    function-patch-and-transform-c05a9add149b-75c7b797c7-lrqr9   1/1     Running   0          6h17m





    'NAME                                                         READY   STATUS    RESTARTS   AGE\ncrossplane-ddd7fccdf-b9mqj                                   1/1     Running   0          6h17m\ncrossplane-rbac-manager-6f9959664b-l9nhx                     1/1     Running   0          6h17m\nfunction-patch-and-transform-c05a9add149b-75c7b797c7-lrqr9   1/1     Running   0          6h17m'



### 2.2 Create credentials, publish the `CoffeeDatabase` API and provision PostgreSQL

The two secrets are created from **one random password** (re-used if they already exist, so re-running is safe).


```python
# 1) Credentials -----------------------------------------------------------------
creds_secret = "coffee-postgres-credentials"
db_password = get_secret_value(creds_secret, APP_NAMESPACE, "POSTGRES_PASSWORD") or secrets.token_urlsafe(24)

ensure_secret(creds_secret, APP_NAMESPACE, {
    "POSTGRES_DB": DB_NAME,
    "POSTGRES_USER": DB_USER,
    "POSTGRES_PASSWORD": db_password,
})
ensure_secret("coffee-db-secret", APP_NAMESPACE, {
    "DB_HOST": f"coffee-postgres.{APP_NAMESPACE}.svc.cluster.local",
    "DB_PORT": "5432",
    "DB_NAME": DB_NAME,
    "DB_USER": DB_USER,
    "DB_PASSWORD": db_password,
})

# 2) Publish the API (XRD) and the Composition -------------------------------------
run_cmd("kubectl apply -f crossplane/02-xrd.yaml")
run_cmd("kubectl wait --for=condition=Established xrd/coffeedatabases.database.coffeetracker.io --timeout=180s")
run_cmd("kubectl apply -f crossplane/03-composition.yaml")
wait_until(lambda: kube_exists("crd", "coffeedatabases.database.coffeetracker.io"), timeout=120, interval=3,
           desc="CoffeeDatabase CRD")

# 3) Provision PostgreSQL by creating a CoffeeDatabase -----------------------------
retry(lambda: run_cmd("kubectl apply -f crossplane/04-coffeedatabase.yaml"), attempts=10, delay=5)
try:
    run_cmd("kubectl wait --for=condition=Ready coffeedatabase.database.coffeetracker.io/coffee-tracker-db "
            f"-n {APP_NAMESPACE} --timeout=300s")
except RuntimeError:
    print("❌ CoffeeDatabase did not become Ready. Diagnostics:")
    run_cmd(f"kubectl describe coffeedatabase.database.coffeetracker.io coffee-tracker-db -n {APP_NAMESPACE}", check=False)
    run_cmd(f"kubectl get events -n {APP_NAMESPACE} --sort-by=.lastTimestamp", check=False)
    run_cmd("kubectl logs -n crossplane-system deployment/crossplane --tail=40", check=False)
    raise

# 4) Verify PostgreSQL really accepts the role/database ----------------------------
run_cmd(f"kubectl rollout status statefulset/coffee-postgres -n {APP_NAMESPACE} --timeout=240s")
run_cmd(f"kubectl exec -n {APP_NAMESPACE} coffee-postgres-0 -- psql -U {DB_USER} -d {DB_NAME} -c 'select current_user, current_database();'")
run_cmd(f"kubectl get coffeedatabases,statefulsets,svc,pvc,secrets -n {APP_NAMESPACE}")
print("✅ PostgreSQL provisioned by Crossplane; secret 'coffee-db-secret' is ready for the app.")
```

    secret/coffee-postgres-credentials unchanged
    secret/coffee-db-secret unchanged
    $ kubectl apply -f crossplane/02-xrd.yaml
    compositeresourcedefinition.apiextensions.crossplane.io/coffeedatabases.database.coffeetracker.io unchanged
    $ kubectl wait --for=condition=Established xrd/coffeedatabases.database.coffeetracker.io --timeout=180s
    compositeresourcedefinition.apiextensions.crossplane.io/coffeedatabases.database.coffeetracker.io condition met
    $ kubectl apply -f crossplane/03-composition.yaml
    composition.apiextensions.crossplane.io/coffee-postgres unchanged
    ⏳ Waiting for: CoffeeDatabase CRD (max 120s)
       ✓ CoffeeDatabase CRD
    $ kubectl apply -f crossplane/04-coffeedatabase.yaml
    coffeedatabase.database.coffeetracker.io/coffee-tracker-db unchanged
    $ kubectl wait --for=condition=Ready coffeedatabase.database.coffeetracker.io/coffee-tracker-db -n default --timeout=300s
    coffeedatabase.database.coffeetracker.io/coffee-tracker-db condition met
    $ kubectl rollout status statefulset/coffee-postgres -n default --timeout=240s
    partitioned roll out complete: 1 new pods have been updated...
    $ kubectl exec -n default coffee-postgres-0 -- psql -U coffee_user -d coffee_db -c 'select current_user, current_database();'
     current_user | current_database 
    --------------+------------------
     coffee_user  | coffee_db
    (1 row)
    
    $ kubectl get coffeedatabases,statefulsets,svc,pvc,secrets -n default
    NAME                                                         SYNCED   READY   COMPOSITION       AGE
    coffeedatabase.database.coffeetracker.io/coffee-tracker-db   True     True    coffee-postgres   6h16m
    
    NAME                               READY   AGE
    statefulset.apps/coffee-postgres   1/1     6h16m
    
    NAME                      TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)        AGE
    service/coffee-postgres   ClusterIP   10.106.233.226   <none>        5432/TCP       6h16m
    service/coffee-tracker    ClusterIP   10.111.100.21    <none>        80/TCP         5h31m
    service/hello             NodePort    10.104.40.108    <none>        80:32278/TCP   41d
    service/kubernetes        ClusterIP   10.96.0.1        <none>        443/TCP        41d
    
    NAME                                           STATUS   VOLUME                                     CAPACITY   ACCESS MODES   STORAGECLASS   VOLUMEATTRIBUTESCLASS   AGE
    persistentvolumeclaim/data-coffee-postgres-0   Bound    pvc-aff1a890-a035-4fbc-b0f3-1b3db2cb582a   1Gi        RWO            standard       <unset>                 6h16m
    
    NAME                                 TYPE     DATA   AGE
    secret/coffee-db-secret              Opaque   5      6h16m
    secret/coffee-postgres-credentials   Opaque   3      6h16m
    ✅ PostgreSQL provisioned by Crossplane; secret 'coffee-db-secret' is ready for the app.


## Section 3: Phase 3 — Packaging the Coffee Tracker App with Helm

A parameterized **Helm chart** (`helm/coffee-tracker/`) wires `coffee-db-secret` into the FastAPI pods via `envFrom`, exposes port `80 → 8000` through a `Service`, and contains an optional `ServiceMonitor` (disabled until the monitoring stack exists, see Section 5).


```python
helm_dir = REPO_ROOT / "helm" / "coffee-tracker"
tpl_dir = helm_dir / "templates"
tpl_dir.mkdir(parents=True, exist_ok=True)

(helm_dir / "Chart.yaml").write_text("""apiVersion: v2
name: coffee-tracker
description: A cloud-native Python FastAPI service for logging and analyzing specialty coffee, backed by Crossplane PostgreSQL.
type: application
version: 0.1.0
appVersion: "1.0.0"
""")

(helm_dir / "values.yaml").write_text("""replicaCount: 1

image:
  repository: localhost/coffee-tracker
  pullPolicy: Never
  tag: "v1"

nameOverride: ""
fullnameOverride: ""

database:
  secretName: "coffee-db-secret"
  sslMode: "disable"

app:
  logLevel: "info"
  environment: "fedora-minikube-lab"

podSecurityContext:
  runAsNonRoot: true
  runAsUser: 1001
  runAsGroup: 1001
  fsGroup: 1001

containerSecurityContext:
  allowPrivilegeEscalation: false
  readOnlyRootFilesystem: false
  capabilities:
    drop:
      - ALL

service:
  type: ClusterIP
  port: 80
  targetPort: 8000
  portName: http

resources:
  requests:
    cpu: 50m
    memory: 96Mi
  limits:
    cpu: 250m
    memory: 192Mi

probes:
  liveness:
    path: /healthz
    initialDelaySeconds: 10
    periodSeconds: 15
    timeoutSeconds: 3
    failureThreshold: 3
  readiness:
    path: /healthz
    initialDelaySeconds: 5
    periodSeconds: 10
    timeoutSeconds: 3
    failureThreshold: 3

serviceMonitor:
  enabled: false
  interval: 15s
  scrapeTimeout: 10s
  path: /metrics
  labels:
    release: prometheus
""")

(tpl_dir / "_helpers.tpl").write_text("""{{- define "coffee-tracker.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "coffee-tracker.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "coffee-tracker.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "coffee-tracker.labels" -}}
helm.sh/chart: {{ include "coffee-tracker.chart" . }}
{{ include "coffee-tracker.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "coffee-tracker.selectorLabels" -}}
app.kubernetes.io/name: {{ include "coffee-tracker.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}
""")

(tpl_dir / "deployment.yaml").write_text("""apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "coffee-tracker.fullname" . }}
  labels:
    {{- include "coffee-tracker.labels" . | nindent 4 }}
spec:
  replicas: {{ .Values.replicaCount }}
  selector:
    matchLabels:
      {{- include "coffee-tracker.selectorLabels" . | nindent 6 }}
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0
  template:
    metadata:
      labels:
        {{- include "coffee-tracker.selectorLabels" . | nindent 8 }}
    spec:
      securityContext:
        {{- toYaml .Values.podSecurityContext | nindent 8 }}
      containers:
        - name: {{ .Chart.Name }}
          securityContext:
            {{- toYaml .Values.containerSecurityContext | nindent 12 }}
          image: "{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}"
          imagePullPolicy: {{ .Values.image.pullPolicy }}
          ports:
            - name: {{ .Values.service.portName }}
              containerPort: {{ .Values.service.targetPort }}
              protocol: TCP
          env:
            - name: APP_ENV
              value: {{ .Values.app.environment | quote }}
            - name: LOG_LEVEL
              value: {{ .Values.app.logLevel | quote }}
            - name: DB_SSLMODE
              value: {{ .Values.database.sslMode | quote }}
          envFrom:
            - secretRef:
                name: {{ .Values.database.secretName | quote }}
          livenessProbe:
            httpGet:
              path: {{ .Values.probes.liveness.path }}
              port: {{ .Values.service.portName }}
            initialDelaySeconds: {{ .Values.probes.liveness.initialDelaySeconds }}
            periodSeconds: {{ .Values.probes.liveness.periodSeconds }}
            timeoutSeconds: {{ .Values.probes.liveness.timeoutSeconds }}
            failureThreshold: {{ .Values.probes.liveness.failureThreshold }}
          readinessProbe:
            httpGet:
              path: {{ .Values.probes.readiness.path }}
              port: {{ .Values.service.portName }}
            initialDelaySeconds: {{ .Values.probes.readiness.initialDelaySeconds }}
            periodSeconds: {{ .Values.probes.readiness.periodSeconds }}
            timeoutSeconds: {{ .Values.probes.readiness.timeoutSeconds }}
            failureThreshold: {{ .Values.probes.readiness.failureThreshold }}
          resources:
            {{- toYaml .Values.resources | nindent 12 }}
""")

(tpl_dir / "service.yaml").write_text("""apiVersion: v1
kind: Service
metadata:
  name: {{ include "coffee-tracker.fullname" . }}
  labels:
    {{- include "coffee-tracker.labels" . | nindent 4 }}
spec:
  type: {{ .Values.service.type }}
  ports:
    - port: {{ .Values.service.port }}
      targetPort: {{ .Values.service.targetPort }}
      protocol: TCP
      name: {{ .Values.service.portName }}
  selector:
    {{- include "coffee-tracker.selectorLabels" . | nindent 4 }}
""")

(tpl_dir / "servicemonitor.yaml").write_text("""{{- if .Values.serviceMonitor.enabled }}
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: {{ include "coffee-tracker.fullname" . }}
  labels:
    {{- include "coffee-tracker.labels" . | nindent 4 }}
    {{- with .Values.serviceMonitor.labels }}
    {{- toYaml . | nindent 4 }}
    {{- end }}
spec:
  selector:
    matchLabels:
      {{- include "coffee-tracker.selectorLabels" . | nindent 6 }}
  namespaceSelector:
    matchNames:
      - {{ .Release.Namespace }}
  endpoints:
    - port: {{ .Values.service.portName }}
      path: {{ .Values.serviceMonitor.path }}
      interval: {{ .Values.serviceMonitor.interval }}
      scrapeTimeout: {{ .Values.serviceMonitor.scrapeTimeout }}
{{- end }}
""")

print("✅ Generated Helm chart in helm/coffee-tracker/")
```

    ✅ Generated Helm chart in helm/coffee-tracker/


### 3.1 Lint, deploy & end-to-end smoke test

The test talks to the API through a port-forward, writes two tastings, reads them back and inspects `/metrics`. Afterwards the temporary Helm release is removed so that **ArgoCD can take ownership** in Section 4.


```python
run_cmd("helm lint ./helm/coffee-tracker")
run_cmd(f"helm upgrade --install coffee-tracker ./helm/coffee-tracker -n {APP_NAMESPACE} --wait --timeout 3m")
run_cmd(f"kubectl get pods -n {APP_NAMESPACE} -l app.kubernetes.io/name=coffee-tracker")

assert start_port_forward("coffee-api", APP_NAMESPACE, "coffee-tracker", 8000, 80), "port-forward failed"
base = "http://localhost:8000"

retry(lambda: http_json("GET", f"{base}/healthz"), attempts=10, delay=3)

samples = [
    {"bean_name": "Kenya Nyeri AA", "roastery": "Five Elephant", "origin_country": "Kenya",
     "brew_method": "Espresso", "rating": 5, "tasting_notes": "Blackcurrant, grapefruit"},
    {"bean_name": "Ethiopia Guji", "roastery": "Tim Wendelboe", "origin_country": "Ethiopia",
     "brew_method": "V60", "rating": 4, "tasting_notes": "Jasmine, peach"},
]
for sample in samples:
    status, created = http_json("POST", f"{base}/coffees", sample)
    assert status == 201, f"unexpected status {status}"

status, rows = http_json("GET", f"{base}/coffees", show=False)
assert len(rows) >= 2, "expected at least two coffee logs"
print(f"✅ {len(rows)} coffee log(s) stored in PostgreSQL.")

_, metrics_text = http_request("GET", f"{base}/metrics")
print("\n".join(l for l in metrics_text.splitlines() if l.startswith("coffee_")))

stop_port_forward("coffee-api")
run_cmd(f"helm uninstall coffee-tracker -n {APP_NAMESPACE}")
print("✅ Smoke test passed. Temporary Helm release removed (ArgoCD takes over in Section 4).")
```

    $ helm lint ./helm/coffee-tracker
    ==> Linting ./helm/coffee-tracker
    [INFO] Chart.yaml: icon is recommended
    
    1 chart(s) linted, 0 chart(s) failed
    $ helm upgrade --install coffee-tracker ./helm/coffee-tracker -n default --wait --timeout 3m
    Release "coffee-tracker" does not exist. Installing it now.
    NAME: coffee-tracker
    LAST DEPLOYED: Mon Dec 21 21:16:42 2026
    NAMESPACE: default
    STATUS: deployed
    REVISION: 1
    DESCRIPTION: Install complete
    TEST SUITE: None
    $ kubectl get pods -n default -l app.kubernetes.io/name=coffee-tracker
    NAME                              READY   STATUS    RESTARTS   AGE
    coffee-tracker-59c7d4ff99-69bgl   1/1     Running   0          5h38m
    🔌 port-forward 'coffee-api': http(s)://localhost:8000 -> svc/coffee-tracker:80
    GET http://localhost:8000/healthz -> 200
    {
      "status": "healthy",
      "database": "connected"
    }
    POST http://localhost:8000/coffees -> 201
    {
      "id": 18,
      "bean_name": "Kenya Nyeri AA",
      "roastery": "Five Elephant",
      "origin_country": "Kenya",
      "brew_method": "Espresso",
      "rating": 5,
      "tasting_notes": "Blackcurrant, grapefruit",
      "created_at": "2026-12-21T20:16:43.587882Z"
    }
    POST http://localhost:8000/coffees -> 201
    {
      "id": 19,
      "bean_name": "Ethiopia Guji",
      "roastery": "Tim Wendelboe",
      "origin_country": "Ethiopia",
      "brew_method": "V60",
      "rating": 4,
      "tasting_notes": "Jasmine, peach",
      "created_at": "2026-12-21T20:16:43.611696Z"
    }
    ✅ 19 coffee log(s) stored in PostgreSQL.
    coffee_tastings_logged_total 17.0
    coffee_tastings_logged_created 1.797863903551298e+09
    coffee_logs_created_total{brew_method="AeroPress",roastery="Blue Bottle"} 3.0
    coffee_logs_created_total{brew_method="French Press",roastery="Tim Wendelboe"} 1.0
    coffee_logs_created_total{brew_method="Espresso",roastery="Blue Bottle"} 2.0
    coffee_logs_created_total{brew_method="V60",roastery="Tim Wendelboe"} 2.0
    coffee_logs_created_total{brew_method="V60",roastery="Five Elephant"} 1.0
    coffee_logs_created_total{brew_method="Espresso",roastery="Tim Wendelboe"} 1.0
    coffee_logs_created_total{brew_method="French Press",roastery="Blue Bottle"} 1.0
    coffee_logs_created_total{brew_method="Espresso",roastery="Onyx"} 2.0
    coffee_logs_created_total{brew_method="Espresso",roastery="Five Elephant"} 2.0
    coffee_logs_created_total{brew_method="French Press",roastery="Onyx"} 1.0
    coffee_logs_created_total{brew_method="AeroPress",roastery="Onyx"} 1.0
    coffee_logs_created_created{brew_method="AeroPress",roastery="Blue Bottle"} 1.797865393124061e+09
    coffee_logs_created_created{brew_method="French Press",roastery="Tim Wendelboe"} 1.7978653931477609e+09
    coffee_logs_created_created{brew_method="Espresso",roastery="Blue Bottle"} 1.7978653931575024e+09
    coffee_logs_created_created{brew_method="V60",roastery="Tim Wendelboe"} 1.7978653931665852e+09
    coffee_logs_created_created{brew_method="V60",roastery="Five Elephant"} 1.797865393174657e+09
    coffee_logs_created_created{brew_method="Espresso",roastery="Tim Wendelboe"} 1.797865393185036e+09
    coffee_logs_created_created{brew_method="French Press",roastery="Blue Bottle"} 1.797865393201514e+09
    coffee_logs_created_created{brew_method="Espresso",roastery="Onyx"} 1.7978653932087734e+09
    coffee_logs_created_created{brew_method="Espresso",roastery="Five Elephant"} 1.7978653932268612e+09
    coffee_logs_created_created{brew_method="French Press",roastery="Onyx"} 1.7978653932364492e+09
    coffee_logs_created_created{brew_method="AeroPress",roastery="Onyx"} 1.7978653932457557e+09
    coffee_rating_score_count 17.0
    coffee_rating_score_sum 68.0
    coffee_rating_score_created 1.7978639035513391e+09
    $ helm uninstall coffee-tracker -n default
    release "coffee-tracker" uninstalled
    ✅ Smoke test passed. Temporary Helm release removed (ArgoCD takes over in Section 4).


## Section 4: Phase 4 — Full Automation (GitOps with ArgoCD)

We install **ArgoCD** (pinned manifests, **server-side apply**), expose its UI at `https://localhost:8080` and point it at **your** GitHub repository, so every `git push` reconciles the cluster.

### 4.0 Generate the ArgoCD manifest and push everything to GitHub (Git checkpoint)

ArgoCD reads `helm/coffee-tracker` **from GitHub**, not from your laptop. This cell generates `argocd/app-coffee-tracker.yaml`, tries to commit and push the generated project files, and tells you what to do if your Git credentials are not set up.


```python
argocd_dir = REPO_ROOT / "argocd"
argocd_dir.mkdir(exist_ok=True)


def coffee_app_manifest(service_monitor=False):
    """ArgoCD Application for the coffee-tracker Helm chart (optionally with the ServiceMonitor enabled)."""
    params = ""
    if service_monitor:
        params = (
            "      parameters:\n"
            "        - name: serviceMonitor.enabled\n"
            '          value: "true"\n'
        )
    return f"""apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: coffee-tracker-app
  namespace: argocd
  finalizers:
    - resources-finalizer.argocd.argoproj.io
spec:
  project: default
  source:
    repoURL: {REPO_URL_HTTPS}
    targetRevision: HEAD
    path: helm/coffee-tracker
    helm:
      releaseName: coffee-tracker
      valueFiles:
        - values.yaml
{params}  destination:
    server: https://kubernetes.default.svc
    namespace: {APP_NAMESPACE}
  syncPolicy:
    automated:
      prune: true
      selfHeal: true
    syncOptions:
      - CreateNamespace=true
      - SkipDryRunOnMissingResource=true
    retry:
      limit: 5
      backoff:
        duration: 10s
        factor: 2
        maxDuration: 3m
"""


GIT_PATHS = ["app", "crossplane", "helm", "argocd", "monitoring", "README.md", ".gitignore"]


def git_push_all(message):
    """Stage ONLY the project directories (never the notebook), commit and push. Returns True on success."""
    paths = [p for p in GIT_PATHS if (REPO_ROOT / p).exists()]
    steps = [
        ["git", "add", "--"] + paths,
        ["git", "commit", "-m", message],
        ["git", "branch", "-M", "main"],
        ["git", "push", "-u", "origin", "main"],
    ]
    for step in steps:
        r = subprocess.run(step, cwd=REPO_ROOT, text=True, capture_output=True)
        out = (r.stdout + r.stderr).strip()
        if out:
            print(out)
        if r.returncode != 0:
            if step[1] == "commit" and "nothing to commit" in out:
                continue
            return False
    return True


MANUAL_PUSH_HELP = f"""
👉 Push from a terminal (the notebook could not authenticate to GitHub):
   cd {REPO_ROOT}
   git add app crossplane helm argocd monitoring README.md .gitignore
   git commit -m "Add generated Coffee Tracker stack"
   git branch -M main && git push -u origin main
   (credentials: 'gh auth login && gh auth setup-git', see manual Step 2)
"""

(argocd_dir / "app-coffee-tracker.yaml").write_text(coffee_app_manifest(service_monitor=False))
print("✅ Generated argocd/app-coffee-tracker.yaml")

if git_push_all("Add generated Coffee Tracker stack"):
    print("✅ Pushed to GitHub.")
else:
    print(MANUAL_PUSH_HELP)
```

    ✅ Generated argocd/app-coffee-tracker.yaml
    [main ac92809] Add generated Coffee Tracker stack
     2 files changed, 92 deletions(-)
     delete mode 100644 argocd/app-monitoring.yaml
    Branch 'main' folgt nun 'origin/main'.
    To https://github.com/NenadBalaneskovic/cloud-native-coffee-tracker.git
       ce7f8df..ac92809  main -> main
    ✅ Pushed to GitHub.


### 4.0b Verify that GitHub really contains the chart

ArgoCD fails with *"app path does not exist"* if the chart is not on GitHub (for example because the push did not happen). This check **stops here** instead of letting ArgoCD fail later. Push manually if the previous cell asked you to, then run this cell.

Execute the following in the terminal:  

```bash

cd /home/nenadbalaneskovic/Schreibtisch
git status
git add app crossplane helm argocd monitoring README.md .gitignore
git commit -m "Add generated Coffee Tracker stack"
git branch -M main
git push -u origin main
``


```python
needed = ["helm/coffee-tracker/Chart.yaml", "helm/coffee-tracker/values.yaml", "argocd/app-coffee-tracker.yaml"]
fetch = subprocess.run(["git", "fetch", "origin", "main"], cwd=REPO_ROOT, text=True, capture_output=True)
if fetch.returncode != 0:
    raise RuntimeError(f"Could not fetch {REPO_URL_HTTPS} (branch main):\n{fetch.stderr.strip()}\n{MANUAL_PUSH_HELP}")

remote_files = run_cmd("git ls-tree -r --name-only origin/main", capture=True).splitlines()
absent = [p for p in needed if p not in remote_files]
if absent:
    raise RuntimeError(f"GitHub does not contain: {', '.join(absent)}\n{MANUAL_PUSH_HELP}")
print(f"✅ GitHub ({REPO_URL_HTTPS}) contains the Helm chart - ArgoCD can sync it.")
```

    $ git ls-tree -r --name-only origin/main
    ✅ GitHub (https://github.com/NenadBalaneskovic/cloud-native-coffee-tracker.git) contains the Helm chart - ArgoCD can sync it.


### 4.1 Install ArgoCD


```python
run_cmd("kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -")
run_cmd(
    "kubectl apply -n argocd --server-side --force-conflicts "
    f"-f https://raw.githubusercontent.com/argoproj/argo-cd/{ARGOCD_VERSION}/manifests/install.yaml"
)
run_cmd("kubectl wait --for=condition=Established crd/applications.argoproj.io --timeout=120s")
run_cmd("kubectl wait --for=condition=available deployment --all -n argocd --timeout=400s")
run_cmd("kubectl rollout status statefulset/argocd-application-controller -n argocd --timeout=300s")
wait_until(lambda: kube_exists("secret", "argocd-initial-admin-secret", "-n", "argocd"), timeout=120, interval=3,
           desc="argocd-initial-admin-secret")

start_port_forward("argocd-ui", "argocd", "argocd-server", 8080, 443)
print("🔑 ArgoCD UI: https://localhost:8080 (accept the self-signed certificate) | user: admin")
print("   Password (not printed on purpose):")
print("   kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d; echo")
```

    $ kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
    namespace/argocd unchanged
    $ kubectl apply -n argocd --server-side --force-conflicts -f https://raw.githubusercontent.com/argoproj/argo-cd/v3.1.12/manifests/install.yaml
    customresourcedefinition.apiextensions.k8s.io/applications.argoproj.io serverside-applied
    customresourcedefinition.apiextensions.k8s.io/applicationsets.argoproj.io serverside-applied
    customresourcedefinition.apiextensions.k8s.io/appprojects.argoproj.io serverside-applied
    serviceaccount/argocd-application-controller serverside-applied
    serviceaccount/argocd-applicationset-controller serverside-applied
    serviceaccount/argocd-dex-server serverside-applied
    serviceaccount/argocd-notifications-controller serverside-applied
    serviceaccount/argocd-redis serverside-applied
    serviceaccount/argocd-repo-server serverside-applied
    serviceaccount/argocd-server serverside-applied
    role.rbac.authorization.k8s.io/argocd-application-controller serverside-applied
    role.rbac.authorization.k8s.io/argocd-applicationset-controller serverside-applied
    role.rbac.authorization.k8s.io/argocd-dex-server serverside-applied
    role.rbac.authorization.k8s.io/argocd-notifications-controller serverside-applied
    role.rbac.authorization.k8s.io/argocd-redis serverside-applied
    role.rbac.authorization.k8s.io/argocd-server serverside-applied
    clusterrole.rbac.authorization.k8s.io/argocd-application-controller serverside-applied
    clusterrole.rbac.authorization.k8s.io/argocd-applicationset-controller serverside-applied
    clusterrole.rbac.authorization.k8s.io/argocd-server serverside-applied
    rolebinding.rbac.authorization.k8s.io/argocd-application-controller serverside-applied
    rolebinding.rbac.authorization.k8s.io/argocd-applicationset-controller serverside-applied
    rolebinding.rbac.authorization.k8s.io/argocd-dex-server serverside-applied
    rolebinding.rbac.authorization.k8s.io/argocd-notifications-controller serverside-applied
    rolebinding.rbac.authorization.k8s.io/argocd-redis serverside-applied
    rolebinding.rbac.authorization.k8s.io/argocd-server serverside-applied
    clusterrolebinding.rbac.authorization.k8s.io/argocd-application-controller serverside-applied
    clusterrolebinding.rbac.authorization.k8s.io/argocd-applicationset-controller serverside-applied
    clusterrolebinding.rbac.authorization.k8s.io/argocd-server serverside-applied
    configmap/argocd-cm serverside-applied
    configmap/argocd-cmd-params-cm serverside-applied
    configmap/argocd-gpg-keys-cm serverside-applied
    configmap/argocd-notifications-cm serverside-applied
    configmap/argocd-rbac-cm serverside-applied
    configmap/argocd-ssh-known-hosts-cm serverside-applied
    configmap/argocd-tls-certs-cm serverside-applied
    secret/argocd-notifications-secret serverside-applied
    secret/argocd-secret serverside-applied
    service/argocd-applicationset-controller serverside-applied
    service/argocd-dex-server serverside-applied
    service/argocd-metrics serverside-applied
    service/argocd-notifications-controller-metrics serverside-applied
    service/argocd-redis serverside-applied
    service/argocd-repo-server serverside-applied
    service/argocd-server serverside-applied
    service/argocd-server-metrics serverside-applied
    deployment.apps/argocd-applicationset-controller serverside-applied
    deployment.apps/argocd-dex-server serverside-applied
    deployment.apps/argocd-notifications-controller serverside-applied
    deployment.apps/argocd-redis serverside-applied
    deployment.apps/argocd-repo-server serverside-applied
    deployment.apps/argocd-server serverside-applied
    statefulset.apps/argocd-application-controller serverside-applied
    networkpolicy.networking.k8s.io/argocd-application-controller-network-policy serverside-applied
    networkpolicy.networking.k8s.io/argocd-applicationset-controller-network-policy serverside-applied
    networkpolicy.networking.k8s.io/argocd-dex-server-network-policy serverside-applied
    networkpolicy.networking.k8s.io/argocd-notifications-controller-network-policy serverside-applied
    networkpolicy.networking.k8s.io/argocd-redis-network-policy serverside-applied
    networkpolicy.networking.k8s.io/argocd-repo-server-network-policy serverside-applied
    networkpolicy.networking.k8s.io/argocd-server-network-policy serverside-applied
    $ kubectl wait --for=condition=Established crd/applications.argoproj.io --timeout=120s
    customresourcedefinition.apiextensions.k8s.io/applications.argoproj.io condition met
    $ kubectl wait --for=condition=available deployment --all -n argocd --timeout=400s
    deployment.apps/argocd-applicationset-controller condition met
    deployment.apps/argocd-dex-server condition met
    deployment.apps/argocd-notifications-controller condition met
    deployment.apps/argocd-redis condition met
    deployment.apps/argocd-repo-server condition met
    deployment.apps/argocd-server condition met
    $ kubectl rollout status statefulset/argocd-application-controller -n argocd --timeout=300s
    partitioned roll out complete: 1 new pods have been updated...
    ⏳ Waiting for: argocd-initial-admin-secret (max 120s)
       ✓ argocd-initial-admin-secret
    🔌 port-forward 'argocd-ui': http(s)://localhost:8080 -> svc/argocd-server:443
    🔑 ArgoCD UI: https://localhost:8080 (accept the self-signed certificate) | user: admin
       Password (not printed on purpose):
       kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d; echo


### 4.2 Register `coffee-tracker-app` & wait for `Synced / Healthy`

Execute in a terminal:  

```bash
gh repo edit NenadBalaneskovic/cloud-native-coffee-tracker --visibility public --accept-visibility-change-consequences
  
~/Schreibtisch$ gh repo view NenadBalaneskovic/cloud-native-coffee-tracker --json visibility
``` 


```python
def app_state(name):
    r = kube("get", "application", name, "-n", "argocd", "-o",
             "jsonpath={.status.sync.status}/{.status.health.status}")
    return r.stdout.strip()


run_cmd("kubectl apply -f argocd/app-coffee-tracker.yaml")
try:
    wait_until(lambda: app_state("coffee-tracker-app") == "Synced/Healthy", timeout=420, interval=10,
               desc="Application coffee-tracker-app Synced/Healthy")
except TimeoutError:
    print(f"❌ State: {app_state('coffee-tracker-app')}. Conditions reported by ArgoCD:")
    run_cmd("kubectl get application coffee-tracker-app -n argocd -o jsonpath='{.status.conditions}'", check=False)
    run_cmd("kubectl get pods -n default", check=False)
    raise

run_cmd(f"kubectl get deployment,pods,svc -n {APP_NAMESPACE} -l app.kubernetes.io/name=coffee-tracker")
```

    $ kubectl apply -f argocd/app-coffee-tracker.yaml
    Warning: metadata.finalizers: "resources-finalizer.argocd.argoproj.io": prefer a domain-qualified finalizer name including a path (/) to avoid accidental conflicts with other finalizer writers
    application.argoproj.io/coffee-tracker-app created
    ⏳ Waiting for: Application coffee-tracker-app Synced/Healthy (max 420s)
       ✓ Application coffee-tracker-app Synced/Healthy
    $ kubectl get deployment,pods,svc -n default -l app.kubernetes.io/name=coffee-tracker
    NAME                             READY   UP-TO-DATE   AVAILABLE   AGE
    deployment.apps/coffee-tracker   1/1     1            1           20s
    
    NAME                                  READY   STATUS    RESTARTS   AGE
    pod/coffee-tracker-59c7d4ff99-c5w66   1/1     Running   0          20s
    
    NAME                     TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)   AGE
    service/coffee-tracker   ClusterIP   10.111.236.204   <none>        80/TCP    20s





    'NAME                             READY   UP-TO-DATE   AVAILABLE   AGE\ndeployment.apps/coffee-tracker   1/1     1            1           20s\n\nNAME                                  READY   STATUS    RESTARTS   AGE\npod/coffee-tracker-59c7d4ff99-c5w66   1/1     Running   0          20s\n\nNAME                     TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)   AGE\nservice/coffee-tracker   ClusterIP   10.111.236.204   <none>        80/TCP    20s'



### 4.3 Live GitOps scaling test (`replicaCount: 1 → 3 → 1`)

The cell edits `helm/coffee-tracker/values.yaml`, pushes it and waits until ArgoCD has scaled the Deployment. If the push fails, push from a terminal while this cell waits (up to 5 minutes).


```python
values_path = REPO_ROOT / "helm" / "coffee-tracker" / "values.yaml"


def set_replicas(n):
    text = values_path.read_text()
    values_path.write_text(re.sub(r"^replicaCount:\s*\d+", f"replicaCount: {n}", text, count=1, flags=re.M))


def ready_replicas():
    r = kube("get", "deployment", "coffee-tracker", "-n", APP_NAMESPACE, "-o", "jsonpath={.status.readyReplicas}")
    return int(r.stdout.strip() or 0)


def scale_via_git(n):
    set_replicas(n)
    if not git_push_all(f"Scale coffee-tracker to {n} replicas"):
        print(MANUAL_PUSH_HELP)
    kube("annotate", "application", "coffee-tracker-app", "-n", "argocd",
         "argocd.argoproj.io/refresh=hard", "--overwrite")
    wait_until(lambda: ready_replicas() == n, timeout=300, interval=10, desc=f"{n} ready replica(s) via ArgoCD")


scale_via_git(3)
run_cmd(f"kubectl get pods -n {APP_NAMESPACE} -l app.kubernetes.io/name=coffee-tracker")
scale_via_git(1)
print("✅ GitOps loop verified: git push -> ArgoCD -> cluster.")
```

    [main 12eca66] Scale coffee-tracker to 3 replicas
     1 file changed, 1 insertion(+), 1 deletion(-)
    Branch 'main' folgt nun 'origin/main'.
    To https://github.com/NenadBalaneskovic/cloud-native-coffee-tracker.git
       ac92809..12eca66  main -> main
    ⏳ Waiting for: 3 ready replica(s) via ArgoCD (max 300s)
       ✓ 3 ready replica(s) via ArgoCD
    $ kubectl get pods -n default -l app.kubernetes.io/name=coffee-tracker
    NAME                              READY   STATUS    RESTARTS   AGE
    coffee-tracker-59c7d4ff99-6kgn7   1/1     Running   0          19s
    coffee-tracker-59c7d4ff99-c5w66   1/1     Running   0          49s
    coffee-tracker-59c7d4ff99-zs5sc   1/1     Running   0          19s
    [main 485491b] Scale coffee-tracker to 1 replicas
     1 file changed, 1 insertion(+), 1 deletion(-)
    Branch 'main' folgt nun 'origin/main'.
    To https://github.com/NenadBalaneskovic/cloud-native-coffee-tracker.git
       12eca66..485491b  main -> main
    ⏳ Waiting for: 1 ready replica(s) via ArgoCD (max 300s)
       ✓ 1 ready replica(s) via ArgoCD
    ✅ GitOps loop verified: git push -> ArgoCD -> cluster.


## Section 5: Phase 5 — Observability & Monitoring (Prometheus & Grafana)

We deploy a laptop-tuned **`kube-prometheus-stack`** through ArgoCD, then **enable the ServiceMonitor** of the app, add a ready-made **Grafana dashboard**, generate coffee traffic and **verify through the Prometheus API** that the coffee metrics are really scraped.

Execute in the terminal:  

```bash
sudo tee /etc/sysctl.d/99-inotify.conf <<'EOF'
fs.inotify.max_user_instances = 8192
fs.inotify.max_user_watches = 1048576
EOF
sudo sysctl --system
minikube ssh -- "cat /proc/sys/fs/inotify/max_user_instances /proc/sys/fs/inotify/max_user_watches"
minikube ssh -- "echo 8192 | sudo tee /proc/sys/fs/inotify/max_user_instances"
kubectl delete pod -n monitoring prometheus-prometheus-kube-prometheus-prometheus-0 --ignore-not-found
kubectl get pods -n monitoring -w
kubectl get application monitoring-stack -n argocdcd
```


```python
mon_dir = REPO_ROOT / "monitoring"
mon_dir.mkdir(exist_ok=True)

(argocd_dir / "app-monitoring.yaml").write_text("""apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: monitoring-stack
  namespace: argocd
  finalizers:
    - resources-finalizer.argocd.argoproj.io
spec:
  project: default
  source:
    repoURL: https://prometheus-community.github.io/helm-charts
    chart: kube-prometheus-stack
    targetRevision: __KPS_VERSION__
    helm:
      releaseName: prometheus
      valuesObject:
        alertmanager:
          enabled: false
        nodeExporter:
          enabled: false
        kubeControllerManager:
          enabled: false
        kubeScheduler:
          enabled: false
        kubeProxy:
          enabled: false
        kubeEtcd:
          enabled: false
        prometheusOperator:
          admissionWebhooks:
            enabled: false
            patch:
              enabled: false
          tls:
            enabled: false
          resources:
            requests:
              cpu: 50m
              memory: 128Mi
            limits:
              cpu: 250m
              memory: 256Mi
        prometheus:
          prometheusSpec:
            retention: 2d
            scrapeInterval: 15s
            serviceMonitorSelectorNilUsesHelmValues: false
            podMonitorSelectorNilUsesHelmValues: false
            resources:
              requests:
                cpu: 100m
                memory: 350Mi
              limits:
                cpu: 500m
                memory: 800Mi
        grafana:
          enabled: true
          adminPassword: "coffee-admin-password"
          defaultDashboardsEnabled: true
          sidecar:
            dashboards:
              enabled: true
              label: grafana_dashboard
              labelValue: "1"
          resources:
            requests:
              cpu: 50m
              memory: 128Mi
            limits:
              cpu: 250m
              memory: 256Mi
        kube-state-metrics:
          resources:
            requests:
              cpu: 20m
              memory: 64Mi
            limits:
              cpu: 100m
              memory: 128Mi
  destination:
    server: https://kubernetes.default.svc
    namespace: monitoring
  syncPolicy:
    automated:
      prune: true
      selfHeal: true
    syncOptions:
      - CreateNamespace=true
      - ServerSideApply=true
""".replace("__KPS_VERSION__", KPS_CHART_VERSION))

run_cmd("kubectl apply -f argocd/app-monitoring.yaml")
print("⏳ ArgoCD is deploying kube-prometheus-stack (typically 2-5 minutes)...")

wait_until(lambda: kube_exists("crd", "servicemonitors.monitoring.coreos.com"), timeout=420, interval=10,
           desc="ServiceMonitor CRD")
wait_until(lambda: kube_exists("deployment", "prometheus-grafana", "-n", "monitoring"), timeout=420, interval=10,
           desc="Grafana deployment object")
run_cmd("kubectl wait --for=condition=available deployment/prometheus-grafana -n monitoring --timeout=400s")
wait_until(lambda: kube_exists("statefulset", "prometheus-prometheus-kube-prometheus-prometheus", "-n", "monitoring"),
           timeout=420, interval=10, desc="Prometheus StatefulSet object")
run_cmd("kubectl rollout status statefulset/prometheus-prometheus-kube-prometheus-prometheus -n monitoring --timeout=400s")
print("✅ Monitoring stack is running.")
```

    $ kubectl apply -f argocd/app-monitoring.yaml
    application.argoproj.io/monitoring-stack unchanged
    ⏳ ArgoCD is deploying kube-prometheus-stack (typically 2-5 minutes)...
    ⏳ Waiting for: ServiceMonitor CRD (max 420s)
       ✓ ServiceMonitor CRD
    ⏳ Waiting for: Grafana deployment object (max 420s)
       ✓ Grafana deployment object
    $ kubectl wait --for=condition=available deployment/prometheus-grafana -n monitoring --timeout=400s
    deployment.apps/prometheus-grafana condition met
    ⏳ Waiting for: Prometheus StatefulSet object (max 420s)
       ✓ Prometheus StatefulSet object
    $ kubectl rollout status statefulset/prometheus-prometheus-kube-prometheus-prometheus -n monitoring --timeout=400s
    statefulset rolling update complete 1 pods at revision prometheus-prometheus-kube-prometheus-prometheus-74c6bbbbbf...
    ✅ Monitoring stack is running.


### 5.1 Enable the app's ServiceMonitor and add the Grafana dashboard


```python
# 1) Enable the ServiceMonitor through an ArgoCD Helm parameter (the CRD exists now)
(argocd_dir / "app-coffee-tracker.yaml").write_text(coffee_app_manifest(service_monitor=True))
run_cmd("kubectl apply -f argocd/app-coffee-tracker.yaml")
wait_until(lambda: kube_exists("servicemonitor", "coffee-tracker", "-n", APP_NAMESPACE), timeout=240, interval=10,
           desc="ServiceMonitor coffee-tracker created by ArgoCD")

# 2) Grafana dashboard (picked up by the Grafana sidecar via the label grafana_dashboard=1)
DS = {"type": "prometheus", "uid": "prometheus"}


def panel(pid, title, expr, x, y, legend="", ptype="timeseries", w=12, h=8):
    return {
        "id": pid, "type": ptype, "title": title, "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": [{"refId": "A", "expr": expr, "legendFormat": legend, "datasource": DS}],
    }


dashboard = {
    "uid": "coffee-tracker", "title": "Coffee Tracker", "schemaVersion": 39, "version": 1,
    "refresh": "10s", "time": {"from": "now-30m", "to": "now"}, "tags": ["coffee"],
    "panels": [
        panel(1, "Request rate by handler (req/s)",
              'sum(rate(http_requests_total{job="coffee-tracker"}[1m])) by (handler)', 0, 0, "{{handler}}"),
        panel(2, "p95 request latency (s)",
              'histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket{job="coffee-tracker"}[5m])) by (le))',
              12, 0, "p95"),
        panel(3, "Tastings logged by brew method",
              'sum by (brew_method) (coffee_logs_created_total{job="coffee-tracker"})', 0, 8, "{{brew_method}}"),
        panel(4, "Average rating",
              'sum(coffee_rating_score_sum{job="coffee-tracker"}) / sum(coffee_rating_score_count{job="coffee-tracker"})',
              12, 8, "avg rating", ptype="stat"),
    ],
}

configmap = (
    "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: coffee-tracker-dashboard\n  namespace: monitoring\n"
    "  labels:\n    grafana_dashboard: \"1\"\ndata:\n  coffee-tracker.json: |\n"
    + textwrap.indent(json.dumps(dashboard, indent=2), "    ") + "\n"
)
(mon_dir / "coffee-dashboard.yaml").write_text(configmap)
run_cmd("kubectl apply -f monitoring/coffee-dashboard.yaml")

# 3) Keep Git consistent with the cluster (non-fatal if push is not possible)
if not git_push_all("Enable ServiceMonitor and add Grafana dashboard"):
    print(MANUAL_PUSH_HELP)
```

    $ kubectl apply -f argocd/app-coffee-tracker.yaml
    application.argoproj.io/coffee-tracker-app configured
    ⏳ Waiting for: ServiceMonitor coffee-tracker created by ArgoCD (max 240s)
       ✓ ServiceMonitor coffee-tracker created by ArgoCD
    $ kubectl apply -f monitoring/coffee-dashboard.yaml
    configmap/coffee-tracker-dashboard unchanged
    [main 5985bc7] Enable ServiceMonitor and add Grafana dashboard
     2 files changed, 92 insertions(+)
     create mode 100644 argocd/app-monitoring.yaml
    Branch 'main' folgt nun 'origin/main'.
    To https://github.com/NenadBalaneskovic/cloud-native-coffee-tracker.git
       485491b..5985bc7  main -> main


### 5.2 Generate realistic coffee traffic and verify the metrics in Prometheus


```python
import random

assert start_port_forward("coffee-api", APP_NAMESPACE, "coffee-tracker", 8000, 80), "coffee-api port-forward failed"
base = "http://localhost:8000"
retry(lambda: http_json("GET", f"{base}/healthz", show=False), attempts=10, delay=3)

beans = [("Kenya Nyeri AA", "Five Elephant", "Kenya"), ("Ethiopia Guji", "Tim Wendelboe", "Ethiopia"),
         ("Colombia Huila", "Onyx", "Colombia"), ("Brazil Cerrado", "Blue Bottle", "Brazil")]
methods = ["Espresso", "V60", "AeroPress", "French Press"]

for _ in range(15):
    bean, roastery, origin = random.choice(beans)
    http_json("POST", f"{base}/coffees", {
        "bean_name": bean, "roastery": roastery, "origin_country": origin,
        "brew_method": random.choice(methods), "rating": random.randint(3, 5),
        "tasting_notes": "synthetic traffic"}, show=False)
for _ in range(30):
    http_json("GET", f"{base}/coffees", show=False)
print("✅ Sent 15 POST and 30 GET requests.")

_, text = http_request("GET", f"{base}/metrics")
print("\n".join(l for l in text.splitlines() if l.startswith(("coffee_logs_created_total", "coffee_rating_score"))))

# Verify through Prometheus (the scrape interval is 15 s)
assert start_port_forward("prometheus-ui", "monitoring", "prometheus-kube-prometheus-prometheus", 9090, 9090)


def prom_query(expr):
    url = "http://localhost:9090/api/v1/query?query=" + urllib.parse.quote(expr)
    _, parsed = http_json("GET", url, show=False)
    return parsed["data"]["result"]


wait_until(lambda: any(r["value"][1] == "1" for r in prom_query('up{job="coffee-tracker"}')), timeout=240, interval=10,
           desc="Prometheus target coffee-tracker is UP")
wait_until(lambda: len(prom_query("coffee_logs_created_total")) > 0, timeout=240, interval=10,
           desc="coffee_logs_created_total present in Prometheus")
for row in prom_query("sum by (brew_method) (coffee_logs_created_total)"):
    print(f"   {row['metric'].get('brew_method', '?'):14s} {row['value'][1]}")
print("✅ Coffee metrics are scraped by Prometheus.")
```

    🔌 port-forward 'coffee-api': http(s)://localhost:8000 -> svc/coffee-tracker:80
    ✅ Sent 15 POST and 30 GET requests.
    coffee_logs_created_total{brew_method="AeroPress",roastery="Tim Wendelboe"} 2.0
    coffee_logs_created_total{brew_method="Espresso",roastery="Tim Wendelboe"} 2.0
    coffee_logs_created_total{brew_method="French Press",roastery="Tim Wendelboe"} 1.0
    coffee_logs_created_total{brew_method="Espresso",roastery="Five Elephant"} 1.0
    coffee_logs_created_total{brew_method="French Press",roastery="Blue Bottle"} 1.0
    coffee_logs_created_total{brew_method="Espresso",roastery="Onyx"} 3.0
    coffee_logs_created_total{brew_method="V60",roastery="Five Elephant"} 1.0
    coffee_logs_created_total{brew_method="French Press",roastery="Five Elephant"} 1.0
    coffee_logs_created_total{brew_method="V60",roastery="Blue Bottle"} 1.0
    coffee_logs_created_total{brew_method="V60",roastery="Tim Wendelboe"} 2.0
    coffee_rating_score_count 15.0
    coffee_rating_score_sum 65.0
    coffee_rating_score_created 1.7978843375612345e+09
    🔌 port-forward 'prometheus-ui': http(s)://localhost:9090 -> svc/prometheus-kube-prometheus-prometheus:9090
    ⏳ Waiting for: Prometheus target coffee-tracker is UP (max 240s)
       ✓ Prometheus target coffee-tracker is UP
    ⏳ Waiting for: coffee_logs_created_total present in Prometheus (max 240s)
       ✓ coffee_logs_created_total present in Prometheus
       AeroPress      2
       Espresso       6
       French Press   3
       V60            4
    ✅ Coffee metrics are scraped by Prometheus.


### 5.3 Open Grafana

Execute im terminal: 

```bash
kubectl get svc -n monitoring | grep grafana
```

Then in a separate terminal (remains open):

```bash
kubectl port-forward -n monitoring svc/prometheus-grafana 3000:80
```

Then in the previous terminal window:

```bash
kubectl get secret -n monitoring prometheus-grafana -o jsonpath="{.data.admin-password}" | base64 -d; echo
```

Then open Grafana and Prometheus


```text
Grafana    http://localhost:3000   user: admin   password: coffee-admin-password   -> Dashboards -> "Coffee Tracker"
Prometheus http://localhost:9090/targets
```


```python
start_port_forward("grafana-ui", "monitoring", "prometheus-grafana", 3000, 80)
print("📊 Grafana    -> http://localhost:3000  (admin / coffee-admin-password)  Dashboard: 'Coffee Tracker'")
print("🔥 Prometheus -> http://localhost:9090/targets")
```

    🔌 port-forward 'grafana-ui': http(s)://localhost:3000 -> svc/prometheus-grafana:80
    📊 Grafana    -> http://localhost:3000  (admin / coffee-admin-password)  Dashboard: 'Coffee Tracker'
    🔥 Prometheus -> http://localhost:9090/targets


## Section 6: Troubleshooting Diagnostics & Safe Cluster Clean-Up

Inspect cluster health, Crossplane/ArgoCD state and memory use, then stop the tunnels or pause/delete Minikube.


```python
# 1. Diagnostics
run_cmd("kubectl get pods -A", check=False)
run_cmd("kubectl get coffeedatabases -A", check=False)
run_cmd("kubectl get applications -n argocd", check=False)
run_cmd("kubectl top nodes", check=False)
run_cmd("podman stats --no-stream", check=False)
```

    $ kubectl get pods -A
    NAMESPACE           NAME                                                         READY   STATUS    RESTARTS        AGE
    argocd              argocd-application-controller-0                              1/1     Running   0               5h56m
    argocd              argocd-applicationset-controller-656856866f-ct6mq            1/1     Running   0               5h56m
    argocd              argocd-dex-server-5c5cfd9b95-vw84b                           1/1     Running   0               5h56m
    argocd              argocd-notifications-controller-765d5989b-g8qxr              1/1     Running   0               5h56m
    argocd              argocd-redis-745c4cf8b5-kvvjm                                1/1     Running   0               5h56m
    argocd              argocd-repo-server-5774674878-xlgfq                          1/1     Running   0               5h56m
    argocd              argocd-server-5bbb7975bc-7np2h                               1/1     Running   0               5h56m
    crossplane-system   crossplane-ddd7fccdf-b9mqj                                   1/1     Running   0               6h29m
    crossplane-system   crossplane-rbac-manager-6f9959664b-l9nhx                     1/1     Running   0               6h29m
    crossplane-system   function-patch-and-transform-c05a9add149b-75c7b797c7-lrqr9   1/1     Running   0               6h29m
    default             coffee-postgres-0                                            1/1     Running   0               6h28m
    default             coffee-tracker-59c7d4ff99-c5w66                              1/1     Running   0               2m50s
    default             hello-64bc89c744-rzn5w                                       1/1     Running   1 (6h36m ago)   41d
    kube-system         coredns-559f6c778d-zdxth                                     1/1     Running   1 (6h36m ago)   41d
    kube-system         etcd-minikube                                                1/1     Running   1 (6h36m ago)   41d
    kube-system         kindnet-tj5xt                                                1/1     Running   1 (6h36m ago)   41d
    kube-system         kube-apiserver-minikube                                      1/1     Running   1 (6h36m ago)   41d
    kube-system         kube-controller-manager-minikube                             1/1     Running   1 (6h36m ago)   41d
    kube-system         kube-proxy-bnbj8                                             1/1     Running   1 (6h36m ago)   41d
    kube-system         kube-scheduler-minikube                                      1/1     Running   1 (6h36m ago)   41d
    kube-system         storage-provisioner                                          1/1     Running   1 (6h36m ago)   41d
    monitoring          prometheus-grafana-6f6fd5f7bd-4g4p8                          3/3     Running   0               5h38m
    monitoring          prometheus-kube-prometheus-operator-d56bdf699-6t2zz          1/1     Running   0               5h38m
    monitoring          prometheus-kube-state-metrics-8b868455d-mhsbm                1/1     Running   0               5h38m
    monitoring          prometheus-prometheus-kube-prometheus-prometheus-0           2/2     Running   0               5h24m
    $ kubectl get coffeedatabases -A
    NAMESPACE   NAME                SYNCED   READY   COMPOSITION       AGE
    default     coffee-tracker-db   True     True    coffee-postgres   6h28m
    $ kubectl get applications -n argocd
    NAME                 SYNC STATUS   HEALTH STATUS
    coffee-tracker-app   Synced        Healthy
    monitoring-stack     Synced        Healthy
    $ kubectl top nodes
    error: Metrics API not available
    $ podman stats --no-stream
    ID            NAME        CPU %       MEM USAGE / LIMIT  MEM %       NET IO             BLOCK IO           PIDS        CPU TIME       AVG CPU %
    15ac5ecdf844  minikube    6.30%       3.072GB / 16.67GB  18.43%      1.138GB / 491.1MB  816.5MB / 11.17GB  883         24m57.696274s  6.30%





    'ID            NAME        CPU %       MEM USAGE / LIMIT  MEM %       NET IO             BLOCK IO           PIDS        CPU TIME       AVG CPU %\n15ac5ecdf844  minikube    6.30%       3.072GB / 16.67GB  18.43%      1.138GB / 491.1MB  816.5MB / 11.17GB  883         24m57.696274s  6.30%'




```python
# 2. Clean-up action selector
#   "port-forwards" -> stop background tunnels only (cluster keeps running)
#   "pause"         -> stop tunnels + 'minikube stop' (keeps DB and state for tomorrow)
#   "destroy"       -> stop tunnels + 'minikube delete --all --purge' (full reset)
CLEANUP_MODE = "port-forwards"

stop_all_port_forwards()

if CLEANUP_MODE == "pause":
    run_cmd("minikube stop")
    print("😴 Minikube cluster paused.")
elif CLEANUP_MODE == "destroy":
    run_cmd("minikube delete --all --purge")
    print("🧹 Minikube cluster and volumes purged.")
else:
    print("✅ Port-forwards stopped; Minikube cluster remains active.")
```

    ✅ Port-forwards stopped; Minikube cluster remains active.


## Appendix: Troubleshooting cheat sheet

| Symptom | Likely cause | Action |
|---|---|---|
| `minikube start` fails with *rootless … requires containerd/cri-o* or sudo prompts | Rootless mode / runtime flags missing | Re-run cell 0.3 (sets `rootless true` + `--container-runtime=containerd`); if you used another driver before: `minikube delete` first |
| Cell 0.3 stops with *Missing delegated cgroup controllers* | systemd does not delegate `cpu cpuset io memory pids` to your user | Apply the printed `delegate.conf` fix, log out/in, restart JupyterLab |
| `ImagePullBackOff` for `coffee-tracker:v1` | Image not in Minikube | Re-run 1.1; check `minikube image ls` |
| `CoffeeDatabase` never `Ready` | Function not healthy, RBAC missing or Crossplane version mismatch | The cell prints `describe`, events and Crossplane logs; check `kubectl get function,pods -n crossplane-system` |
| ArgoCD *app path does not exist* | Chart not on GitHub | Run the push help from 4.0, then 4.0b |
| ArgoCD Application stuck `OutOfSync` for `ServiceMonitor` | Monitoring CRDs not installed yet | Complete Section 5 first; the app retries automatically |
| Prometheus has no `coffee_*` metrics | ServiceMonitor missing or app not scraped | `kubectl get servicemonitor -n default`; check `http://localhost:9090/targets` |
| Port already in use (8000/8080/3000/9090) | Old port-forward from a previous kernel | `pkill -f "kubectl port-forward"` and re-run the cell |
