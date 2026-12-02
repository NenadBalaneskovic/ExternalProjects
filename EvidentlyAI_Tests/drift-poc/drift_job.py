from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import fetch_california_housing

from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift
from evidently.presets import DataDriftPreset, DataSummaryPreset


# Methoden, die zusätzlich vergleichend gerechnet werden sollen:
# (method_name, threshold, drift_direction)
# drift_direction: "gte" -> Drift bei score >= threshold (Distanzen/PSI)
#                 "lt"  -> Drift bei score < threshold  (p-Werte wie KS-Test)
COMPARISON_METHODS: list[tuple[str, float, str]] = [
    ("wasserstein", 0.10, "gte"),
    ("psi", 0.10, "gte"),
    ("jensenshannon", 0.10, "gte"),
    ("ks", 0.05, "lt"),
]


def load_demo_datasets() -> tuple[pd.DataFrame, pd.DataFrame, DataDefinition]:
    """Lädt den California-Housing-Datensatz und erzeugt Reference- sowie Current-Daten mit Drift."""
    housing = fetch_california_housing(as_frame=True)
    df: pd.DataFrame = housing.frame.copy()

    reference_df = df[df["Longitude"] <= -119.5].reset_index(drop=True)
    current_df = df[df["Longitude"] > -119.5].reset_index(drop=True)

    # Gezielter Drift auf MedInc zur Demonstration
    if "MedInc" in current_df.columns and not current_df.empty:
        current_df["MedInc"] = current_df["MedInc"] * 1.35 + 1.2

    feature_cols = [c for c in df.columns if c != "MedHouseVal"]
    schema = DataDefinition(numerical_columns=feature_cols)
    return reference_df, current_df, schema


def _is_drift_detected(
    score: float | None,
    threshold: float | None,
    direction: str,
) -> bool | None:
    if score is None or threshold is None:
        return None
    if direction == "lt":
        return score < threshold
    return score >= threshold


def _run_evidently_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    schema: DataDefinition,
) -> dict[str, Any]:
    """Führt DataDriftPreset + verschiedene ValueDrift-Methoden aus."""
    ref_dataset = Dataset.from_pandas(reference_df, data_definition=schema)
    cur_dataset = Dataset.from_pandas(current_df, data_definition=schema)

    metrics: list[Any] = [
        DataDriftPreset(),
        DataSummaryPreset(),
    ]

    for col in schema.numerical_columns or []:
        for method_name, thresh, _ in COMPARISON_METHODS:
            metrics.append(
                ValueDrift(
                    column=col,
                    method=method_name,
                    threshold=thresh,
                )
            )

    report = Report(metrics=metrics)
    result = report.run(cur_dataset, ref_dataset)

    if hasattr(result, "dict"):
        return result.dict()
    if hasattr(report, "as_dict"):
        return report.as_dict()
    raise RuntimeError("Kein Dict aus Evidently-Ergebnis erzeugbar.")


def _parse_all_metrics(
    result_dict: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extrahiert Dataset-Summary und alle einzelnen Drift-Einträge."""
    summary: dict[str, Any] = {
        "count": None,
        "share": None,
        "drift_share": None,
    }
    entries: list[dict[str, Any]] = []

    direction_map = {m_name: direction for m_name, _, direction in COMPARISON_METHODS}

    for m in result_dict.get("metrics", []):
        if not isinstance(m, dict):
            continue

        name = str(m.get("metric_name", ""))
        cfg = m.get("config") if isinstance(m.get("config"), dict) else {}
        val = m.get("value")

        if name.startswith("DriftedColumnsCount"):
            if isinstance(val, dict):
                summary["count"] = val.get("count")
                summary["share"] = val.get("share")
            summary["drift_share"] = cfg.get("drift_share")
            continue

        if name.startswith("ValueDrift"):
            col = cfg.get("column")
            if col is None:
                continue

            method_raw = str(cfg.get("method", "–"))
            thresh = float(cfg["threshold"]) if isinstance(cfg.get("threshold"), (int, float)) else None
            score = float(val) if isinstance(val, (int, float)) else None

            # Methodenschlüssel für Vergleichstabelle ableiten
            method_key = method_raw.lower()
            if "wasserstein" in method_key:
                short_method = "wasserstein"
            elif "psi" in method_key or "population stability" in method_key:
                short_method = "psi"
            elif "jensen" in method_key:
                short_method = "jensenshannon"
            elif "kolmogorov" in method_key or method_key == "ks":
                short_method = "ks"
            else:
                short_method = method_raw

            direction = direction_map.get(short_method, "gte")
            detected = _is_drift_detected(score, thresh, direction)

            entries.append(
                {
                    "feature": str(col),
                    "short_method": short_method,
                    "method_label": method_raw,
                    "drift_detected": detected,
                    "drift_label": (
                        "Ja" if detected is True else ("Nein" if detected is False else "–")
                    ),
                    "score": score,
                    "score_str": f"{score:.4f}" if score is not None else str(val),
                    "threshold": thresh,
                    "threshold_str": f"{thresh:.4f}" if thresh is not None else "–",
                    "rule": "< threshold" if direction == "lt" else ">= threshold",
                }
            )

    return summary, entries


def write_markdown_report(
    output_path: Path,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    result_dict: dict[str, Any],
) -> Path:
    """Schreibt einen Markdown-Report mit Methodenvergleich und Detail-Metriken."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    summary, entries = _parse_all_metrics(result_dict)

    share_txt = (
        f"{float(summary['share']):.2%}"
        if isinstance(summary.get("share"), (int, float))
        else "–"
    )
    count_txt = (
        f"{int(float(summary['count']))}"
        if isinstance(summary.get("count"), (int, float))
        else "–"
    )

    lines: list[str] = [
        "# Evidently Data Drift Report (Multi-Method PoC)",
        "",
        f"- **Erstellt (UTC):** {now_utc}",
        "- **Datensatz:** `sklearn.datasets.fetch_california_housing`",
        f"- **Reference Rows:** {len(reference_df)}",
        f"- **Current Rows:** {len(current_df)}",
        f"- **Preset DriftedColumnsCount:** {count_txt} ({share_txt})",
        f"- **Einzelne Drift-Berechnungen gesamt:** {len(entries)}",
        "",
        "## Angewandte Methoden & Schwellenwert-Logik",
        "",
        "| Methode | Typ / Kennzahl | Standard-Threshold | Drift-Bedingung |",
        "|---|---|---:|---|",
        "| `wasserstein` | Normierte Wasserstein-Distanz | `0.1000` | `score >= threshold` |",
        "| `psi` | Population Stability Index | `0.1000` | `score >= threshold` |",
        "| `jensenshannon` | Jensen-Shannon-Distanz | `0.1000` | `score >= threshold` |",
        "| `ks` | Kolmogorov–Smirnov-Test (p-Wert) | `0.0500` | `p_value < threshold` |",
        "",
        "## Vergleichstabelle pro Feature (Score / Drift)",
        "",
    ]

    # Features in Reihenfolge ihres ersten Auftretens sammeln
    features: list[str] = []
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for e in entries:
        if e["feature"] not in features:
            features.append(e["feature"])
        lookup[(e["feature"], e["short_method"])] = e

    method_cols = [m for m, _, _ in COMPARISON_METHODS]
    if features:
        header = "| Feature | " + " | ".join(f"`{m}`" for m in method_cols) + " |"
        align = "|---|" + "|".join("---:" for _ in method_cols) + "|"
        lines.extend([header, align])

        for feat in features:
            cells: list[str] = []
            for m in method_cols:
                item = lookup.get((feat, m))
                if item:
                    mark = "Ja" if item["drift_detected"] is True else (
                        "Nein" if item["drift_detected"] is False else "–"
                    )
                    cells.append(f"{item['score_str']} ({mark})")
                else:
                    cells.append("–")
            lines.append(f"| `{feat}` | " + " | ".join(cells) + " |")
    else:
        lines.append("_Keine Drift-Einträge gefunden._")

    lines.extend(
        [
            "",
            "## Detailtabelle aller Drift-Metriken",
            "",
            "| Feature | Methode (Evidently) | Drift | Score | Threshold | Regel |",
            "|---|---|---|---:|---:|---|",
        ]
    )

    for e in entries:
        lines.append(
            f"| `{e['feature']}` | {e['method_label']} | {e['drift_label']} | "
            f"{e['score_str']} | {e['threshold_str']} | {e['rule']} |"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_drift_job(output_file: str | Path = "outputs/drift_report.md") -> Path:
    ref_df, cur_df, schema = load_demo_datasets()
    res_dict = _run_evidently_drift(ref_df, cur_df, schema)
    return write_markdown_report(Path(output_file), ref_df, cur_df, res_dict)


if __name__ == "__main__":
    out = run_drift_job()
    print(f"Report geschrieben nach: {out.resolve()}")