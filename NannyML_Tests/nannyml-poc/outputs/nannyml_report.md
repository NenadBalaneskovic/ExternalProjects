# NannyML Drift & Performance Estimation Report (Project 47 PoC)

- **Erstellt (UTC):** 2026-12-14 22:25:11 UTC
- **NannyML Version:** `0.13.1`
- **Datensatz:** `sklearn.datasets.fetch_california_housing` (zeitlich gechunkt)
- **Reference Rows:** 6000 | **Analysis Rows:** 8640 | **Chunk Size:** 1000
- **Analysis Chunks:** 9

## 1. Direct Loss Estimation (DLE) — Geschätzte Modell-Performance ohne Labels

| Chunk | Start | Ende | Est. RMSE | RMSE Alert | Est. MAE | MAE Alert |
|---|---|---|---:|---|---:|---|
| `[0:999]` | 2027-05-16 00:00 | 2027-06-26 15:00 | 0.8680 | Nein | 0.5381 | Nein |
| `[1000:1999]` | 2027-06-26 16:00 | 2027-08-07 07:00 | 0.5893 | Nein | 0.3245 | Nein |
| `[2000:2999]` | 2027-08-07 08:00 | 2027-09-17 23:00 | 1.8465 | Ja | 1.6278 | Ja |
| `[3000:3999]` | 2027-09-18 00:00 | 2027-10-29 15:00 | 1.7005 | Ja | 1.4296 | Ja |
| `[4000:4999]` | 2027-10-29 16:00 | 2027-12-10 07:00 | 0.8633 | Nein | 0.5868 | Nein |
| `[5000:5999]` | 2027-12-10 08:00 | 2028-01-20 23:00 | 0.6803 | Nein | 0.4449 | Nein |
| `[6000:6999]` | 2028-01-21 00:00 | 2028-03-02 15:00 | 0.6217 | Nein | 0.4216 | Nein |
| `[7000:7999]` | 2028-03-02 16:00 | 2028-04-13 07:00 | 0.6722 | Nein | 0.4527 | Nein |
| `[8000:8639]` | 2028-04-13 08:00 | 2028-05-09 23:00 | 0.6526 | Nein | 0.4122 | Nein |

## 2. Multivariate Drift (PCA Data Reconstruction Error)

| Chunk | Reconstruction Error | Lower Threshold | Upper Threshold | Drift Alert |
|---|---:|---:|---:|---|
| `[0:999]` | 1.5497 | 0.7316 | 1.7486 | Nein |
| `[1000:1999]` | 1.7077 | 0.7316 | 1.7486 | Nein |
| `[2000:2999]` | 1.3889 | 0.7316 | 1.7486 | Nein |
| `[3000:3999]` | 1.6629 | 0.7316 | 1.7486 | Nein |
| `[4000:4999]` | 2.6059 | 0.7316 | 1.7486 | Ja |
| `[5000:5999]` | 2.7800 | 0.7316 | 1.7486 | Ja |
| `[6000:6999]` | 3.0732 | 0.7316 | 1.7486 | Ja |
| `[7000:7999]` | 2.9603 | 0.7316 | 1.7486 | Ja |
| `[8000:8639]` | 2.1401 | 0.7316 | 1.7486 | Ja |

## 3. Univariate Drift Summary (Anzahl gedrifteter Chunks pro Feature & Methode)

| Feature | `jensen_shannon` (Alerts / Max) | `wasserstein` (Alerts / Max) | `kolmogorov_smirnov` (Alerts / Max) |
|---|---:|---:|---:|
| `MedInc` | 4/9 (max: 0.6039) | 4/9 (max: 3.6102) | 5/9 (max: 0.5845) |
| `HouseAge` | 1/9 (max: 0.4409) | 0/9 (max: 7.2183) | 0/9 (max: 0.3452) |
| `AveRooms` | 0/9 (max: 0.1626) | 0/9 (max: 0.7884) | 0/9 (max: 0.1877) |
| `AveBedrms` | 0/9 (max: 0.1726) | 1/9 (max: 0.1200) | 0/9 (max: 0.1743) |
| `Population` | 0/9 (max: 0.1079) | 3/9 (max: 312.3960) | 0/9 (max: 0.1022) |
| `AveOccup` | 0/9 (max: 0.1785) | 1/9 (max: 1.4827) | 0/9 (max: 0.2123) |
| `Latitude` | 7/9 (max: 0.9951) | 4/9 (max: 4.8114) | 2/9 (max: 0.9950) |
| `Longitude` | 9/9 (max: 1.0000) | 2/9 (max: 3.3945) | 2/9 (max: 1.0000) |