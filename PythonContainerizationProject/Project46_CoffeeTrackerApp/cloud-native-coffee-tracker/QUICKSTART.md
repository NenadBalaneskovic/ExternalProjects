# 📋 Quickstart Guide: Cloud-Native Coffee Tracker (Fedora Local Lab)

---

A compact, step-by-step checklist for rapid deployment on your local Fedora notebook.

### Note: 100% Free & Local

The entire cloud-native pipeline in this project is **100% free**—there are zero costs involved, and you never need a credit card or paid cloud account! Although our YAML files reference `xpkg.upbound.io/crossplane-contrib/...` (and "Upbound" also offers commercial cloud services), this setup incurs no charges whatsoever:

#### Why This Is Completely Free

* **Free Open-Source Registry:** `xpkg.upbound.io` is the official public package registry of the Crossplane community (similar to Docker Hub or PyPI for Python). Downloading provider images costs **0 cents** and requires **no registration**.
* **Community Providers (`crossplane-contrib`):** Both `provider-helm` and `provider-sql` are pure open-source projects licensed under the Apache 2.0 License.
* **No External Cloud Providers Used:** Crossplane only incurs cloud costs if you use providers like `provider-aws` or `provider-gcp` to spin up real servers or managed databases on Amazon or Google Cloud. In this project, `provider-helm` operates exclusively inside your **local Minikube cluster** on your Fedora notebook, and `provider-sql` communicates locally with the PostgreSQL container running inside it.

Everything stays completely on your own machine.

---

## GitHub Preparation Phase

1. On GitHub (in your browser), create a new **Public Repository** named `cloud-native-coffee-tracker` *(do not initialize it with a README or License, since you already have all files locally)*.
2. Link your local directory and push everything to GitHub:
```bash
cd ~/cloud-native-coffee-tracker
git init -b main
git add .
git commit -m "Initial commit: Cloud-Native Coffee Tracker Lab"
git remote add origin https://github.com/<YOUR_GITHUB_USER>/cloud-native-coffee-tracker.git
git push -u origin main
```
3. You can then run the automated interactive lab script (or follow the manual steps below):
```bash
# I. Convert Windows line endings (CRLF) to Linux line endings (LF)
# (If dos2unix is not installed, sed is used automatically as a fallback)
dos2unix scripts/run-lab.sh 2>/dev/null || sed -i 's/$//' scripts/run-lab.sh

# II. Make the script executable
chmod +x scripts/run-lab.sh

# III. Launch the interactive lab runner
./scripts/run-lab.sh
```

---

## Step 0: Preparation & Cluster Startup (Chapter 3)

1. **Install CLI tools:**
   ```bash
   sudo dnf install -y podman kubectl minikube helm k9s
   ```
2. **Enable Podman socket & start Minikube:**
   ```bash
   systemctl --user enable --now podman.socket
   minikube start --driver=podman --cpus=4 --memory=6144
   ```
   *(Note: If your notebook has 16 GB+ RAM, use `--memory=7168`)*
3. **Checkpoint:** `kubectl get nodes` → Status must show `Ready`. *(Optionally open `k9s` in a second terminal tab to monitor everything live).*

---

## Step 1: Build the Python App & Load into Minikube (Chapters 4 & 5)

1. **Build the rootless container image:**
   ```bash
   cd app/
   podman build -t localhost/coffee-tracker:v1 .
   ```
2. **Load the image into Minikube's internal cache:**
   ```bash
   minikube image load localhost/coffee-tracker:v1
   ```
3. **Checkpoint:** `minikube image ls | grep coffee-tracker` → must display `localhost/coffee-tracker:v1`.

---

## Step 2: Provision Crossplane & PostgreSQL (Chapter 6)

1. **Install Crossplane Core:**
   ```bash
   cd ..
   helm repo add crossplane-stable https://charts.crossplane.io/stable && helm repo update
   helm install crossplane crossplane-stable/crossplane --namespace crossplane-system --create-namespace --wait
   ```
2. **Install Crossplane Providers & wait for health:**
   ```bash
   kubectl apply -f crossplane/01-providers.yaml
   sleep 5
   kubectl wait --for=condition=Healthy provider/provider-helm provider/provider-sql --timeout=240s
   ```
3. **Apply ProviderConfigs, XRD, Composition & Database Claim:**
   ```bash
   kubectl apply -f crossplane/01b-provider-configs.yaml
   kubectl apply -f crossplane/02-xrd.yaml
   kubectl apply -f crossplane/03-composition.yaml
   kubectl apply -f crossplane/04-claim.yaml
   ```
4. **Checkpoint:** Wait ~60 seconds until `kubectl get coffeedatabase` shows `SYNCED: True` & `READY: True` and `kubectl get secret coffee-db-secret` exists.

---

## Step 3: Validate the Helm Chart & Clean Up (Chapter 7)

1. **Lint & run a test installation:**
   ```bash
   helm lint ./helm/coffee-tracker
   helm install coffee-tracker ./helm/coffee-tracker
   ```
2. **Functional smoke test:**
   * **Terminal A:** `kubectl port-forward svc/coffee-tracker 8000:80`
   * **Terminal B:**
     ```bash
     curl -X POST http://localhost:8000/coffees -H "Content-Type: application/json" -d '{"bean_name":"Test","roastery":"Lab","brew_method":"V60","rating":5}'
     ```
3. **Important for Step 4:** Uninstall the manual test release *(the PostgreSQL database remains intact!)*:
   ```bash
   helm uninstall coffee-tracker
   ```

---

## Step 4: Enable GitOps with ArgoCD (Chapter 8)

1. **Install ArgoCD:**
   ```bash
   kubectl create namespace argocd
   kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
   kubectl wait --for=condition=available deployment argocd-server -n argocd --timeout=300s
   ```
2. **Retrieve the initial admin password & open the Web UI:**
   ```bash
   kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d && echo
   kubectl port-forward svc/argocd-server -n argocd 8080:443
   ```
   *(Browser: `https://localhost:8080`, Username: `admin`)*
3. **Connect your GitHub repository:**
   * Replace `<YOUR_USERNAME>` in `argocd/app-coffee-tracker.yaml`, commit, and push to GitHub.
   * Apply the ArgoCD Application:
     ```bash
     kubectl apply -f argocd/app-coffee-tracker.yaml
     ```
4. **Live GitOps Scaling Test:** Set `replicaCount: 3` in `helm/coffee-tracker/values.yaml` → `git push` → watch 3 pods spin up automatically in K9s and the ArgoCD UI.

---

## Step 5: Enable Prometheus & Grafana (Chapter 9)

1. **Deploy the monitoring stack via ArgoCD:**
   ```bash
   kubectl apply -f argocd/app-monitoring.yaml
   ```
2. **Enable the ServiceMonitor:**
   * Set `serviceMonitor.enabled: true` in `helm/coffee-tracker/values.yaml` → `git commit` & `git push`.
3. **Open Grafana & import the dashboard:**
   ```bash
   kubectl port-forward svc/prometheus-grafana -n monitoring 3000:80
   ```
   * Browser: `http://localhost:3000` (`admin` / `coffee-admin-password`) → **Dashboards → Import** → upload `monitoring/coffee-dashboard.json`.
4. **Generate live traffic:** Send several `POST` and `GET` requests to `http://localhost:8000/coffees` and watch the metrics update in your Grafana dashboard.

---

## Step 6: Wrap-Up & Clean-Up (Chapter 10)

* **Pause cluster (resume later with `minikube start`):**
  ```bash
  minikube stop
  ```
* **Complete teardown (wipes cluster and volumes cleanly):**
  ```bash
  minikube delete --all --purge
  ```
