FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.115.4 "uvicorn[standard]==0.32.0" \
    mlflow==2.17.2 scikit-learn==1.5.2 numpy==1.26.4 pandas==2.2.3 sqlalchemy==2.0.36
COPY model_server.py .
EXPOSE 9000
CMD ["uvicorn", "model_server:app", "--host", "0.0.0.0", "--port", "9000"]
