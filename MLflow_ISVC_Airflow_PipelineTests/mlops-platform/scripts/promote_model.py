"""Setzt Alias 'production' auf die neue Version -- nur wenn nicht schlechter als die aktuelle."""
import sys

from mlflow import MlflowClient

from common import ALIAS, MODEL_NAME


def accuracy_of(client: MlflowClient, version) -> float:
    return client.get_run(client.get_model_version(MODEL_NAME, version).run_id).data.metrics["accuracy"]


def main(version: str) -> None:
    client = MlflowClient()
    new_acc = accuracy_of(client, version)
    try:
        cur = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
        cur_acc = accuracy_of(client, cur.version)
    except Exception:  # noch kein Production-Alias
        cur, cur_acc = None, -1.0

    if new_acc >= cur_acc:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
        before = "-" if cur is None else f"v{cur.version} acc={cur_acc:.4f}"
        print(f"Promoted v{version} (acc={new_acc:.4f}, vorher {before})")
    else:
        print(f"Behalte v{cur.version} (acc={cur_acc:.4f}) -- v{version} schlechter ({new_acc:.4f})")


if __name__ == "__main__":
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        sys.exit("Usage: promote_model.py <version>")
    main(sys.argv[1].strip())
