# Cloud-Native Coffee Tracker

Zero-to-GitOps lab (Project 46): FastAPI + PostgreSQL on Minikube, provisioned with Crossplane,
delivered with Helm and ArgoCD, observed with Prometheus and Grafana.

- `app/`        FastAPI service and Containerfile
- `crossplane/` XRD, Composition and CoffeeDatabase resource (Crossplane v2)
- `helm/`       Helm chart for the application (synced by ArgoCD)
- `argocd/`     ArgoCD Application manifests
- `monitoring/` Grafana dashboard

Repository: https://github.com/NenadBalaneskovic/cloud-native-coffee-tracker
