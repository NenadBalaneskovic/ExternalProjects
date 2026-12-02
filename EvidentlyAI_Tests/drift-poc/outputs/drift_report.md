# Evidently Data Drift Report (Multi-Method PoC)

- **Erstellt (UTC):** 2026-12-01 12:00:43 UTC
- **Datensatz:** `sklearn.datasets.fetch_california_housing`
- **Reference Rows:** 8965
- **Current Rows:** 11675
- **Preset DriftedColumnsCount:** 6 (75.00%)
- **Einzelne Drift-Berechnungen gesamt:** 40

## Angewandte Methoden & Schwellenwert-Logik

| Methode | Typ / Kennzahl | Standard-Threshold | Drift-Bedingung |
|---|---|---:|---|
| `wasserstein` | Normierte Wasserstein-Distanz | `0.1000` | `score >= threshold` |
| `psi` | Population Stability Index | `0.1000` | `score >= threshold` |
| `jensenshannon` | Jensen-Shannon-Distanz | `0.1000` | `score >= threshold` |
| `ks` | Kolmogorov–Smirnov-Test (p-Wert) | `0.0500` | `p_value < threshold` |

## Vergleichstabelle pro Feature (Score / Drift)

| Feature | `wasserstein` | `psi` | `jensenshannon` | `ks` |
|---|---:|---:|---:|---:|
| `MedInc` | 1.4416 (Ja) | 2.0693 (Ja) | 0.4349 (Ja) | 0.0000 (Ja) |
| `HouseAge` | 0.1346 (Ja) | 0.1252 (Ja) | 0.1239 (Ja) | 0.0000 (Ja) |
| `AveRooms` | 0.1268 (Ja) | 0.0156 (Nein) | 0.0196 (Nein) | 0.0000 (Ja) |
| `AveBedrms` | 0.0437 (Nein) | 0.0150 (Nein) | 0.0193 (Nein) | 0.0001 (Ja) |
| `Population` | 0.2321 (Ja) | 0.0421 (Nein) | 0.0636 (Nein) | 0.0000 (Ja) |
| `AveOccup` | 0.0342 (Nein) | 0.0203 (Nein) | 0.0136 (Nein) | 0.0000 (Ja) |
| `Latitude` | 3.3961 (Ja) | 14.5330 (Ja) | 0.7894 (Ja) | 0.0000 (Ja) |
| `Longitude` | 4.1153 (Ja) | 14.9352 (Ja) | 0.8232 (Ja) | 0.0000 (Ja) |

## Detailtabelle aller Drift-Metriken

| Feature | Methode (Evidently) | Drift | Score | Threshold | Regel |
|---|---|---|---:|---:|---|
| `MedInc` | Wasserstein distance (normed) | Ja | 1.4416 | 0.1000 | >= threshold |
| `HouseAge` | Wasserstein distance (normed) | Ja | 0.1346 | 0.1000 | >= threshold |
| `AveRooms` | Wasserstein distance (normed) | Ja | 0.1268 | 0.1000 | >= threshold |
| `AveBedrms` | Wasserstein distance (normed) | Nein | 0.0437 | 0.1000 | >= threshold |
| `Population` | Wasserstein distance (normed) | Ja | 0.2321 | 0.1000 | >= threshold |
| `AveOccup` | Wasserstein distance (normed) | Nein | 0.0342 | 0.1000 | >= threshold |
| `Latitude` | Wasserstein distance (normed) | Ja | 3.3961 | 0.1000 | >= threshold |
| `Longitude` | Wasserstein distance (normed) | Ja | 4.1153 | 0.1000 | >= threshold |
| `MedInc` | wasserstein | Ja | 1.4416 | 0.1000 | >= threshold |
| `MedInc` | psi | Ja | 2.0693 | 0.1000 | >= threshold |
| `MedInc` | jensenshannon | Ja | 0.4349 | 0.1000 | >= threshold |
| `MedInc` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `HouseAge` | wasserstein | Ja | 0.1346 | 0.1000 | >= threshold |
| `HouseAge` | psi | Ja | 0.1252 | 0.1000 | >= threshold |
| `HouseAge` | jensenshannon | Ja | 0.1239 | 0.1000 | >= threshold |
| `HouseAge` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `AveRooms` | wasserstein | Ja | 0.1268 | 0.1000 | >= threshold |
| `AveRooms` | psi | Nein | 0.0156 | 0.1000 | >= threshold |
| `AveRooms` | jensenshannon | Nein | 0.0196 | 0.1000 | >= threshold |
| `AveRooms` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `AveBedrms` | wasserstein | Nein | 0.0437 | 0.1000 | >= threshold |
| `AveBedrms` | psi | Nein | 0.0150 | 0.1000 | >= threshold |
| `AveBedrms` | jensenshannon | Nein | 0.0193 | 0.1000 | >= threshold |
| `AveBedrms` | ks | Ja | 0.0001 | 0.0500 | < threshold |
| `Population` | wasserstein | Ja | 0.2321 | 0.1000 | >= threshold |
| `Population` | psi | Nein | 0.0421 | 0.1000 | >= threshold |
| `Population` | jensenshannon | Nein | 0.0636 | 0.1000 | >= threshold |
| `Population` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `AveOccup` | wasserstein | Nein | 0.0342 | 0.1000 | >= threshold |
| `AveOccup` | psi | Nein | 0.0203 | 0.1000 | >= threshold |
| `AveOccup` | jensenshannon | Nein | 0.0136 | 0.1000 | >= threshold |
| `AveOccup` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `Latitude` | wasserstein | Ja | 3.3961 | 0.1000 | >= threshold |
| `Latitude` | psi | Ja | 14.5330 | 0.1000 | >= threshold |
| `Latitude` | jensenshannon | Ja | 0.7894 | 0.1000 | >= threshold |
| `Latitude` | ks | Ja | 0.0000 | 0.0500 | < threshold |
| `Longitude` | wasserstein | Ja | 4.1153 | 0.1000 | >= threshold |
| `Longitude` | psi | Ja | 14.9352 | 0.1000 | >= threshold |
| `Longitude` | jensenshannon | Ja | 0.8232 | 0.1000 | >= threshold |
| `Longitude` | ks | Ja | 0.0000 | 0.0500 | < threshold |