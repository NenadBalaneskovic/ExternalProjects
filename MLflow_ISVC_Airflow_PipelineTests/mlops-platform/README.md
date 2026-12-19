# MLOps-Plattform: Airflow + MLflow + FastAPI (Fedora / Podman)

## Voraussetzungen (einmalig)
    sudo dnf install -y podman podman-compose

## Starten
    cd mlops-platform
    make up            # = podman-compose up -d --build  (erster Build dauert einige Minuten)
    make ps            # alle 3 Container sollten "Up" sein

| Dienst       | URL                        | Login         |
|--------------|----------------------------|---------------|
| Airflow      | http://localhost:8080      | admin / admin |
| MLflow       | http://localhost:5000      | -             |
| Modellserver | http://localhost:9000/docs | -             |

## Pipeline ausfuehren
1. Airflow oeffnen -> DAG `iris_mlops_end_to_end` -> "Trigger DAG" (oder `make trigger`).
2. Nach ca. 1 Minute sind alle 4 Tasks gruen.
3. `make test` -> Prediction vom Modellserver.
4. In MLflow: Experiment `iris` und Registered Model `IrisModel` (Alias `production`).

## Troubleshooting
- Logs:          `make logs` bzw. `podman logs <container>`
- Port belegt:   `ss -tlnp | grep -E '5000|8080|9000'`
- Zuruecksetzen: `make clean` (loescht auch Volumes/Daten)
