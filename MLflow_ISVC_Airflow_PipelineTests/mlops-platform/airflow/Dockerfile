FROM apache/airflow:2.9.3-python3.11

USER root
RUN mkdir -p /opt/airflow/db /opt/airflow/logs \
 && chown -R airflow:0 /opt/airflow/db /opt/airflow/logs
USER airflow

# Eigenes venv fuer ML-Code => keine Dependency-Konflikte mit Airflow
RUN python -m venv /home/airflow/mlenv \
 && /home/airflow/mlenv/bin/pip install --no-cache-dir \
      mlflow==2.17.2 scikit-learn==1.5.2 numpy==1.26.4 pandas==2.2.3 sqlalchemy==2.0.36 requests
