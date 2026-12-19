"""Trainiert RandomForest auf Iris, loggt in MLflow. Letzte stdout-Zeile = run_id (-> XCom)."""
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from common import EXPERIMENT


def main() -> None:
    mlflow.set_experiment(EXPERIMENT)
    iris = load_iris()
    X_tr, X_te, y_tr, y_te = train_test_split(
        iris.data, iris.target, test_size=0.2, stratify=iris.target
    )
    with mlflow.start_run() as run:
        params = {"n_estimators": 100, "max_depth": 5}
        model = RandomForestClassifier(**params).fit(X_tr, y_tr)
        acc = accuracy_score(y_te, model.predict(X_te))
        mlflow.log_params(params)
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, artifact_path="model")
        print(f"accuracy={acc:.4f}")
        print(run.info.run_id)  # LETZTE Zeile!


if __name__ == "__main__":
    main()
