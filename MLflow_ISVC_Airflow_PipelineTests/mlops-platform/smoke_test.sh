#!/usr/bin/env bash
# Prueft nach dem DAG-Lauf, ob das Modell serviert wird.
set -e
curl -s http://localhost:9000/health; echo
curl -s -X POST http://localhost:9000/predict -H 'Content-Type: application/json' \
     -d '{"data": [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3]]}'; echo
