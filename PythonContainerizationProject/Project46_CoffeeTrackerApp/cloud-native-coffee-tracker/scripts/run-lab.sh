#!/usr/bin/env bash
# ==============================================================================
# Cloud-Native Coffee Tracker — Interactive Fedora Lab Runner & Diagnostic Tool
# ==============================================================================
# Executes Phases 0–6 of the QUICKSTART guide step-by-step, logs Fedora/K8s
# diagnostics into a structured Markdown report, and cleans up safely on exit.
# ==============================================================================

set -euo pipefail

# Resolve repository root regardless of where the script is called from
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
REPORT_FILE="${REPO_ROOT}/lab-report-${TIMESTAMP}.md"

# Background PID tracking for clean port-forward teardown
PF_PIDS=()

# Terminal colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# ------------------------------------------------------------------------------
# Helper Functions: Logging, Reporting & Cleanup
# ------------------------------------------------------------------------------
init_report() {
    cat << EOR > "${REPORT_FILE}"
# ☕ Cloud-Native Coffee Tracker — Lab Execution & Diagnostic Report

- **Date:** $(date '+%Y-%m-%d %H:%M:%S %Z')
- **Host:** $(hostname)
- **User:** $(whoami)
- **Working Directory:** \`${REPO_ROOT}\`

---
EOR
}

log_section() {
    echo -e "\n${BOLD}${BLUE}====================================================================${NC}"
    echo -e "${BOLD}${BLUE}  $1${NC}"
    echo -e "${BOLD}${BLUE}====================================================================${NC}"
    echo -e "\n## $1\n" >> "${REPORT_FILE}"
}

log_info() {
    echo -e "${CYAN}[INFO]${NC} $1"
    echo "- **INFO:** $1" >> "${REPORT_FILE}"
}

log_ok() {
    echo -e "${GREEN}[OK]${NC}   $1"
    echo "- **OK:** $1" >> "${REPORT_FILE}"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
    echo "- **WARN:** $1" >> "${REPORT_FILE}"
}

log_err() {
    echo -e "${RED}[ERR]${NC}  $1"
    echo "- **ERROR:** $1" >> "${REPORT_FILE}"
}

log_explain() {
    echo -e "${BOLD}Didactic Note:${NC} $1"
    echo -e "\n> 💡 **Didactic Note:** $1\n" >> "${REPORT_FILE}"
}

log_cmd_output() {
    local title="$1"
    shift
    echo -e "\n### ${title}\n\n\`\`\`text" >> "${REPORT_FILE}"
    "$@" 2>&1 | tee -a "${REPORT_FILE}" || true
    echo -e "\`\`\`\n" >> "${REPORT_FILE}"
}

pause_step() {
    local prompt_msg="${1:-Press [ENTER] to continue to the next step (or Ctrl+C to exit)...}"
    echo -e "\n${YELLOW}👉 ${prompt_msg}${NC}"
    read -r
}

cleanup() {
    echo -e "\n${BOLD}${CYAN}--- Cleaning Up Background Processes ---${NC}"
    if [ ${#PF_PIDS[@]} -gt 0 ]; then
        for pid in "${PF_PIDS[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                kill "${pid}" 2>/dev/null || true
                log_info "Terminated port-forward background process (PID ${pid})."
            fi
        done
    fi
    echo -e "${GREEN}📄 Full diagnostic and execution report saved to:${NC} ${BOLD}${REPORT_FILE}${NC}"
}

trap cleanup EXIT INT TERM

# ------------------------------------------------------------------------------
# Startup Banner & GitHub Username Detection (Y/N Prompt)
# ------------------------------------------------------------------------------
init_report

echo -e "${BOLD}${CYAN}"
cat << "BANNER"
   ____      __  __             _____               _
  / ___|___ / _|/ _| ___  ___  |_   _| __ __ _  ___| | _____ _ __
 | |   / _ \ |_| |_ / _ \/ _ \   | || '__/ _` |/ __| |/ / _ \ '__|
 | |__| (_) |  _|  _|  __/  __/   | || | | (_| | (__|   <  __/ |
  \____\___/|_| |_|  \___|\___|   |_||_|  \__,_|\___|_|\_\___|_|
             Fedora Local Cloud-Native Lab Runner
BANNER
echo -e "${NC}"

log_section "0. GitHub Configuration & System Diagnostics (Fedora Linux)"

GITHUB_USER=""
read -r -p "Would you like to enter your GitHub username manually? (Y/N): " USER_CHOICE

if [[ "${USER_CHOICE}" =~ ^[Yy]$ ]]; then
    read -r -p "Please enter your GitHub username: " GITHUB_USER
    log_info "GitHub username entered manually: ${GITHUB_USER}"
else
    log_info "Attempting to auto-detect GitHub username via 'git remote get-url origin'..."
    REMOTE_URL="$(git remote get-url origin 2>/dev/null || echo "")"
    if [[ -n "${REMOTE_URL}" ]]; then
        GITHUB_USER="$(echo "${REMOTE_URL}" | sed -E 's#.*github\.com[:/]([^/]+)/.*#\1#')"
        log_ok "Detected Git remote URL: ${REMOTE_URL}"
        log_ok "Auto-detected GitHub username: ${GITHUB_USER}"
    else
        log_warn "No Git remote 'origin' found. Falling back to placeholder '<YOUR_USERNAME>' (GitOps sync will require manual URL update)."
        GITHUB_USER="<YOUR_USERNAME>"
    fi
fi

# ------------------------------------------------------------------------------
# Fedora OS & CLI Tool Diagnostics (with Auto-Install via dnf)
# ------------------------------------------------------------------------------
log_explain "Before starting Minikube, Crossplane, ArgoCD, and Prometheus, we verify your Fedora release, available memory, SELinux state, and required CLI tools—installing any missing packages automatically via dnf."

if [ -f /etc/fedora-release ]; then
    FEDORA_VER="$(cat /etc/fedora-release)"
    log_ok "Operating system detected: ${FEDORA_VER}"
else
    log_warn "No /etc/fedora-release found. This script is primarily tuned for Fedora Workstation."
fi

TOTAL_RAM_MB="$(free -m | awk '/^Mem:/{print $2}')"
AVAIL_RAM_MB="$(free -m | awk '/^Mem:/{print $7}')"
CPU_CORES="$(nproc)"
log_info "Hardware specs: ${CPU_CORES} CPU cores | Total RAM: ${TOTAL_RAM_MB} MB | Available RAM: ${AVAIL_RAM_MB} MB"

if [ "${TOTAL_RAM_MB}" -lt 7500 ]; then
    log_warn "Less than 8 GB total RAM detected (${TOTAL_RAM_MB} MB). Running the full monitoring stack may experience memory pressure!"
else
    log_ok "Sufficient memory available for Minikube + Crossplane + ArgoCD + Prometheus."
fi

if command -v getenforce >/dev/null 2>&1; then
    SELINUX_STATE="$(getenforce)"
    log_info "SELinux mode: ${SELINUX_STATE}"
fi

REQUIRED_TOOLS=(podman kubectl minikube helm k9s curl jq git)
MISSING_TOOLS=()
for tool in "${REQUIRED_TOOLS[@]}"; do
    if command -v "${tool}" >/dev/null 2>&1; then
        log_ok "CLI tool installed: ${tool}"
    else
        log_warn "Missing CLI tool detected: ${tool}"
        MISSING_TOOLS+=("${tool}")
    fi
done

if [ ${#MISSING_TOOLS[@]} -gt 0 ]; then
    log_info "Attempting automatic installation of missing packages via dnf: ${MISSING_TOOLS[*]}"
    if command -v dnf >/dev/null 2>&1; then
        # Map 'kubectl' to 'kubernetes-client' if 'kubectl' package name is unavailable on Fedora
        DNF_PACKAGES=()
        for pkg in "${MISSING_TOOLS[@]}"; do
            if [ "${pkg}" = "kubectl" ] && ! dnf list --available kubectl >/dev/null 2>&1; then
                DNF_PACKAGES+=("kubernetes-client")
            else
                DNF_PACKAGES+=("${pkg}")
            fi
        done

        sudo dnf install -y "${DNF_PACKAGES[@]}"
        # Re-verify all CLI commands after dnf installation
        for tool in "${MISSING_TOOLS[@]}"; do
            if command -v "${tool}" >/dev/null 2>&1; then
                log_ok "Successfully installed CLI tool: ${tool}"
            else
                log_err "Failed to install ${tool} automatically. Please install it manually and re-run the script."
                exit 1
            fi
        done
    else
        log_err "'dnf' package manager not found. Please install manually: ${MISSING_TOOLS[*]}"
        exit 1
    fi
fi

# ------------------------------------------------------------------------------
# Phase 0: Podman Socket & Minikube Cluster Start
# ------------------------------------------------------------------------------
log_section "Phase 0: Starting Minikube with Rootless Podman"
log_explain "On Fedora, Minikube uses the rootless Podman driver. We enable the systemd user socket and start a local single-node Kubernetes cluster."

systemctl --user enable --now podman.socket
log_ok "Systemd user socket 'podman.socket' is active."

MEM_ALLOC=6144
if [ "${TOTAL_RAM_MB}" -ge 15000 ]; then
    MEM_ALLOC=7168
fi

if minikube status >/dev/null 2>&1; then
    log_ok "Minikube cluster is already running."
else
    log_info "Starting Minikube (--driver=podman --cpus=4 --memory=${MEM_ALLOC})..."
    minikube start --driver=podman --cpus=4 --memory="${MEM_ALLOC}"
fi

log_cmd_output "Minikube & Cluster Node Status" kubectl get nodes -o wide
pause_step "Checkpoint 0 reached! Optionally open 'k9s' in a second terminal tab. Press [ENTER] to continue..."

# ------------------------------------------------------------------------------
# Phase 1: Container Build with Podman & Load into Minikube
# ------------------------------------------------------------------------------
log_section "Phase 1: Building Python App with Podman & Loading into Minikube"
log_explain "Podman builds the OCI container image rootlessly as a non-root user (UID 1001). 'minikube image load' transfers it directly into Minikube's internal cache."

if [ ! -f "app/Containerfile" ]; then
    log_err "app/Containerfile not found! Ensure all repository files are in place before running this script."
    exit 1
fi

log_info "Building container image localhost/coffee-tracker:v1..."
podman build -t localhost/coffee-tracker:v1 ./app
log_ok "Container image localhost/coffee-tracker:v1 built successfully."

log_info "Loading container image into Minikube cache..."
minikube image load localhost/coffee-tracker:v1
log_cmd_output "Minikube Image Cache Verification" bash -c "minikube image ls | grep coffee-tracker"

pause_step "Checkpoint 1 reached! Image is cached inside Minikube. Press [ENTER] to continue..."

# ------------------------------------------------------------------------------
# Phase 2: Crossplane & PostgreSQL Provisioning
# ------------------------------------------------------------------------------
log_section "Phase 2: Infrastructure as Code with Crossplane & PostgreSQL"
log_explain "Crossplane deploys the PostgreSQL server via provider-helm and provisions the logical database, user role, and connection Secret via provider-sql."

helm repo add crossplane-stable https://charts.crossplane.io/stable >/dev/null 2>&1 || true
helm repo update >/dev/null 2>&1

if ! helm status crossplane -n crossplane-system >/dev/null 2>&1; then
    log_info "Installing Crossplane Core..."
    helm install crossplane crossplane-stable/crossplane \
        --namespace crossplane-system \
        --create-namespace \
        --wait
    log_ok "Crossplane Core installed."
else
    log_ok "Crossplane Core is already installed."
fi

log_info "Applying Crossplane Providers (provider-helm & provider-sql)..."
kubectl apply -f crossplane/01-providers.yaml
sleep 5
log_info "Waiting for Providers to become Healthy (this may take 1–2 minutes)..."
kubectl wait --for=condition=Healthy provider/provider-helm provider/provider-sql --timeout=240s
log_ok "Both Crossplane Providers are HEALTHY."

log_info "Applying ProviderConfigs, XRD, Composition, and CoffeeDatabase Claim..."
kubectl apply -f crossplane/01b-provider-configs.yaml
kubectl apply -f crossplane/02-xrd.yaml
kubectl apply -f crossplane/03-composition.yaml
kubectl apply -f crossplane/04-claim.yaml

sleep 5
log_info "Waiting for PostgreSQL database provisioning (Claim READY=True)..."
kubectl wait --for=condition=Ready coffeedatabase/coffee-tracker-db -n default --timeout=300s
log_ok "Crossplane Claim 'coffee-tracker-db' is READY!"

log_cmd_output "Crossplane Claim & Generated Secret Status" bash -c "kubectl get coffeedatabase -n default && kubectl get secret coffee-db-secret -n default"
pause_step "Checkpoint 2 reached! PostgreSQL and coffee-db-secret are ready. Press [ENTER] to continue..."

# ------------------------------------------------------------------------------
# Phase 3: Helm Chart Test & Clean Uninstall for ArgoCD
# ------------------------------------------------------------------------------
log_section "Phase 3: Helm Chart Validation & Smoke Test"
log_explain "We lint the Helm chart, deploy a temporary release to verify PostgreSQL connectivity, and uninstall it cleanly so ArgoCD can adopt ownership in Phase 4."

helm lint ./helm/coffee-tracker
helm upgrade --install coffee-tracker ./helm/coffee-tracker --wait
log_ok "Helm release 'coffee-tracker' deployed successfully."

kubectl port-forward svc/coffee-tracker 8000:80 >/dev/null 2>&1 &
PF_APP_PID=$!
PF_PIDS+=("${PF_APP_PID}")
sleep 3

log_info "Sending test coffee tasting entry (POST /coffees)..."
curl -s -X POST http://localhost:8000/coffees \
    -H "Content-Type: application/json" \
    -d '{"bean_name":"Ethiopia Yirgacheffe","roastery":"Fedora Lab Roasters","brew_method":"V60 Pour Over","rating":5,"notes":"Automated lab verification shot"}' | jq .

log_cmd_output "API GET /coffees Response" curl -s http://localhost:8000/coffees

kill "${PF_APP_PID}" 2>/dev/null || true
log_info "Uninstalling manual Helm release so ArgoCD can manage the application declaratively..."
helm uninstall coffee-tracker
log_ok "Manual Helm release removed (Crossplane PostgreSQL database remains intact)."

pause_step "Checkpoint 3 reached! Press [ENTER] to proceed to Phase 4 (GitOps with ArgoCD)..."

# ------------------------------------------------------------------------------
# Phase 4: GitOps with ArgoCD
# ------------------------------------------------------------------------------
log_section "Phase 4: Full Automation (GitOps with ArgoCD)"
log_explain "ArgoCD continuously reconciles your GitHub repository with Minikube, turning Git into your single source of truth."

kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml >/dev/null
log_info "Waiting for ArgoCD Server deployment..."
kubectl wait --for=condition=available deployment argocd-server -n argocd --timeout=300s

ARGO_PWD="$(kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d)"
log_ok "ArgoCD is ready! Initial admin password: ${ARGO_PWD}"

kubectl port-forward svc/argocd-server -n argocd 8080:443 >/dev/null 2>&1 &
PF_PIDS+=("$!")
log_info "ArgoCD Web UI available at: https://localhost:8080 (User: admin | Password: ${ARGO_PWD})"

if [[ "${GITHUB_USER}" != "<YOUR_USERNAME>" ]] && [ -f "argocd/app-coffee-tracker.yaml" ]; then
    sed -i "s|<YOUR_USERNAME>|${GITHUB_USER}|g" argocd/app-coffee-tracker.yaml
    log_info "Injected GitHub username '${GITHUB_USER}' into argocd/app-coffee-tracker.yaml."
    kubectl apply -f argocd/app-coffee-tracker.yaml
    log_ok "Applied ArgoCD Application 'coffee-tracker-app'."
else
    log_warn "Please update '<YOUR_USERNAME>' in argocd/app-coffee-tracker.yaml and run 'kubectl apply -f argocd/app-coffee-tracker.yaml'."
fi

log_cmd_output "ArgoCD Applications Status" kubectl get applications -n argocd
pause_step "Checkpoint 4 reached! Inspect the ArgoCD UI at https://localhost:8080. Press [ENTER] to proceed to Phase 5 (Monitoring)..."

# ------------------------------------------------------------------------------
# Phase 5: Observability with Prometheus & Grafana
# ------------------------------------------------------------------------------
log_section "Phase 5: Observability & Monitoring (Prometheus & Grafana)"
log_explain "We deploy a resource-tuned kube-prometheus-stack via ArgoCD and expose Grafana locally."

if [ -f "argocd/app-monitoring.yaml" ]; then
    kubectl apply -f argocd/app-monitoring.yaml
    log_ok "Applied ArgoCD Application 'monitoring-stack'."
    log_info "Waiting for Grafana deployment in namespace 'monitoring' (this may take 1–2 minutes)..."
    sleep 15
    kubectl wait --for=condition=available deployment prometheus-grafana -n monitoring --timeout=300s || log_warn "Grafana is still initializing; check status in K9s."
fi

if kubectl get svc prometheus-grafana -n monitoring >/dev/null 2>&1; then
    kubectl port-forward svc/prometheus-grafana -n monitoring 3000:80 >/dev/null 2>&1 &
    PF_PIDS+=("$!")
    log_ok "Grafana Web UI available at: http://localhost:3000 (User: admin | Password: coffee-admin-password)"
    log_info "Tip: Import 'monitoring/coffee-dashboard.json' inside Grafana via Dashboards -> Import."
fi

log_cmd_output "Cluster-Wide Pod Overview" kubectl get pods -A
log_cmd_output "Podman Host Resource Usage" podman stats --no-stream

pause_step "🎉 All lab phases completed! Press [ENTER] for clean-up options..."

# ------------------------------------------------------------------------------
# Phase 6: Clean-Up Options
# ------------------------------------------------------------------------------
log_section "Phase 6: Lab Completion & Clean-Up"
echo -e "${BOLD}How would you like to leave your Minikube cluster?${NC}"
echo "  [1] Keep cluster running (only terminate background port-forwards)"
echo "  [2] Pause cluster ('minikube stop' — saves battery/RAM while preserving state)"
echo "  [3] Full teardown ('minikube delete --all --purge' — wipes everything cleanly)"
read -r -p "Select an option (1/2/3): " CLEAN_CHOICE

case "${CLEAN_CHOICE}" in
    2)
        log_info "Stopping Minikube cluster..."
        minikube stop
        log_ok "Minikube cluster paused successfully."
        ;;
    3)
        log_warn "Deleting Minikube cluster and all associated volumes..."
        minikube delete --all --purge
        log_ok "Minikube cluster completely deleted."
        ;;
    *)
        log_info "Leaving Minikube running. You can pause it anytime with 'minikube stop'."
        ;;
esac
