from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nannyml as nml
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor

CHUNK_SIZE = 1000
UNIVARIATE_METHODS = ["jensen_shannon", "wasserstein", "kolmogorov_smirnov"]


def load_demo_datasets_with_predictions() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Loads California Housing, fits a baseline regressor, and creates Reference vs. Analysis slices."""
    housing = fetch_california_housing(as_frame=True)
    df: pd.DataFrame = housing.frame.copy()
    df["timestamp"] = pd.date_range(start="2026-01-01", periods=len(df), freq="1h")

    feature_cols = [c for c in housing.feature_names]
    target_col = "MedHouseVal"

    # 1. Train split (first 6,000 rows), Reference split (next 6,000 rows), Analysis split (remaining rows)
    train_df = df.iloc[:6000].copy()
    ref_df = df.iloc[6000:12000].reset_index(drop=True)
    ana_df = df.iloc[12000:].reset_index(drop=True)

    model = HistGradientBoostingRegressor(max_depth=5, random_state=42)
    model.fit(train_df[feature_cols], train_df[target_col])

    ref_df["y_pred"] = model.predict(ref_df[feature_cols])

    # 2. Inject covariate shift in the second half of the analysis window
    drift_start = len(ana_df) // 2
    ana_df.loc[drift_start:, "MedInc"] = ana_df.loc[drift_start:, "MedInc"] * 1.40 + 1.1
    ana_df.loc[drift_start:, "Latitude"] = ana_df.loc[drift_start:, "Latitude"] + 1.5
    ana_df.loc[drift_start:, "HouseAge"] = np.clip(ana_df.loc[drift_start:, "HouseAge"] * 1.25, 1, 52)

    ana_df["y_pred"] = model.predict(ana_df[feature_cols])
    # Simulate production setting where ground truth is unavailable in analysis window
    ana_df = ana_df.drop(columns=[target_col])

    return ref_df, ana_df, feature_cols


def _run_nannyml_calculators(
    ref_df: pd.DataFrame,
    ana_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Fits and runs UnivariateDriftCalculator, DataReconstructionDriftCalculator, and DLE."""
    udc = nml.UnivariateDriftCalculator(
        column_names=feature_cols,
        timestamp_column_name="timestamp",
        continuous_methods=UNIVARIATE_METHODS,
        chunk_size=CHUNK_SIZE,
    )
    udc.fit(ref_df)
    uni_res = udc.calculate(ana_df)

    pca_calc = nml.DataReconstructionDriftCalculator(
        column_names=feature_cols,
        timestamp_column_name="timestamp",
        chunk_size=CHUNK_SIZE,
    )
    pca_calc.fit(ref_df)
    pca_res = pca_calc.calculate(ana_df)

    dle = nml.DLE(
        feature_column_names=feature_cols,
        y_pred="y_pred",
        y_true="MedHouseVal",
        timestamp_column_name="timestamp",
        metrics=["rmse", "mae"],
        chunk_size=CHUNK_SIZE,
    )
    dle.fit(ref_df)
    dle_res = dle.estimate(ana_df)

    return {"univariate": uni_res, "pca": pca_res, "dle": dle_res}


def write_markdown_report(
    output_path: Path,
    ref_df: pd.DataFrame,
    ana_df: pd.DataFrame,
    feature_cols: list[str],
    results: dict[str, Any],
) -> Path:
    """Serializes NannyML chunk results (DLE, Multivariate PCA, Univariate Drift) into a Markdown report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    dle_df = results["dle"].filter(period="analysis").to_df()
    pca_df = results["pca"].filter(period="analysis").to_df()
    uni_df = results["univariate"].filter(period="analysis").to_df()

    lines: list[str] = [
        "# NannyML Drift & Performance Estimation Report (Project 47 PoC)",
        "",
        f"- **Erstellt (UTC):** {now_utc}",
        f"- **NannyML Version:** `{nml.__version__}`",
        "- **Datensatz:** `sklearn.datasets.fetch_california_housing` (zeitlich gechunkt)",
        f"- **Reference Rows:** {len(ref_df)} | **Analysis Rows:** {len(ana_df)} | **Chunk Size:** {CHUNK_SIZE}",
        f"- **Analysis Chunks:** {len(dle_df)}",
        "",
        "## 1. Direct Loss Estimation (DLE) — Geschätzte Modell-Performance ohne Labels",
        "",
        "| Chunk | Start | Ende | Est. RMSE | RMSE Alert | Est. MAE | MAE Alert |",
        "|---|---|---|---:|---|---:|---|",
    ]

    for _, row in dle_df.iterrows():
        c_key = row[("chunk", "key")]
        c_start = str(row[("chunk", "start_date")])[:16]
        c_end = str(row[("chunk", "end_date")])[:16]
        rmse_val = row[("rmse", "value")]
        rmse_alert = "Ja" if bool(row[("rmse", "alert")]) else "Nein"
        mae_val = row[("mae", "value")]
        mae_alert = "Ja" if bool(row[("mae", "alert")]) else "Nein"
        lines.append(
            f"| `{c_key}` | {c_start} | {c_end} | {rmse_val:.4f} | {rmse_alert} | {mae_val:.4f} | {mae_alert} |"
        )

    lines.extend([
        "",
        "## 2. Multivariate Drift (PCA Data Reconstruction Error)",
        "",
        "| Chunk | Reconstruction Error | Lower Threshold | Upper Threshold | Drift Alert |",
        "|---|---:|---:|---:|---|",
    ])

    for _, row in pca_df.iterrows():
        c_key = row[("chunk", "key")]
        rec_err = row[("reconstruction_error", "value")]
        low_th = row[("reconstruction_error", "lower_threshold")]
        up_th = row[("reconstruction_error", "upper_threshold")]
        alert = "Ja" if bool(row[("reconstruction_error", "alert")]) else "Nein"
        lines.append(f"| `{c_key}` | {rec_err:.4f} | {low_th:.4f} | {up_th:.4f} | {alert} |")

    lines.extend([
        "",
        "## 3. Univariate Drift Summary (Anzahl gedrifteter Chunks pro Feature & Methode)",
        "",
        "| Feature | `jensen_shannon` (Alerts / Max) | `wasserstein` (Alerts / Max) | `kolmogorov_smirnov` (Alerts / Max) |",
        "|---|---:|---:|---:|",
    ])

    n_chunks = len(uni_df)
    for col in feature_cols:
        cells = []
        for method in UNIVARIATE_METHODS:
            alerts = int(uni_df[(col, method, "alert")].sum())
            max_val = float(uni_df[(col, method, "value")].max())
            cells.append(f"{alerts}/{n_chunks} (max: {max_val:.4f})")
        lines.append(f"| `{col}` | " + " | ".join(cells) + " |")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_nannyml_job(output_file: str | Path = "outputs/nannyml_report.md") -> Path:
    ref_df, ana_df, feature_cols = load_demo_datasets_with_predictions()
    results = _run_nannyml_calculators(ref_df, ana_df, feature_cols)
    return write_markdown_report(Path(output_file), ref_df, ana_df, feature_cols, results)


if __name__ == "__main__":
    out = run_nannyml_job()
    print(f"Report geschrieben nach: {out.resolve()}")