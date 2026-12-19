"""Sagt dem Modellserver, das Production-Modell neu zu laden (mit Retries)."""
import os
import sys
import time

import requests

URL = os.getenv("MODEL_SERVER_URL", "http://localhost:9000")


def main() -> None:
    last = None
    for attempt in range(1, 6):
        try:
            r = requests.post(f"{URL}/reload", timeout=60)
            if r.ok:
                print(r.json())
                return
            last = f"HTTP {r.status_code}: {r.text}"
        except requests.RequestException as exc:
            last = str(exc)
        print(f"Versuch {attempt} fehlgeschlagen: {last}")
        time.sleep(5)
    sys.exit(f"Reload endgueltig fehlgeschlagen: {last}")


if __name__ == "__main__":
    main()
