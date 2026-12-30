"""Persistence and reporting utilities for Phase 18 offline evaluation artifacts.

Writes under ``artifacts/evaluation/``:
    - ``evaluation_metrics.json`` (strictly finite JSON, ``allow_nan=False``)
    - ``evaluation_summary.csv``
    - ``evaluation_by_user_segment.csv``
    - ``evaluation_metadata.json``
    - ``evaluation_user_results.parquet``
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def compute_file_sha256(path: Path) -> str | None:
    """Return hex SHA-256 digest of ``path``, or ``None`` if it does not exist."""
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON refusing NaN or Infinity values."""
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    path.write_text(serialized + "\n", encoding="utf-8")


def build_summary_dataframe(metrics_payload: dict[str, Any]) -> pd.DataFrame:
    """Flatten overall strategy metrics into a tabular DataFrame for CSV export."""
    rows: list[dict[str, Any]] = []
    for strategy_name, strategy_data in metrics_payload["strategies"].items():
        for cohort_name, cohort_metrics in strategy_data["overall"].items():
            row: dict[str, Any] = {
                "strategy": strategy_name,
                "cohort": cohort_name,
            }
            row.update(cohort_metrics)
            cov10 = strategy_data.get("coverage_and_diversity", {}).get("k_10", {})
            if cov10:
                row["catalogue_coverage_at_10"] = cov10["catalogue_coverage"]
                row["avg_category_diversity_at_10"] = cov10["avg_category_diversity"]
            rows.append(row)
    return pd.DataFrame(rows)


def build_segment_dataframe(metrics_payload: dict[str, Any]) -> pd.DataFrame:
    """Flatten warm/cold-start segment metrics into a tabular DataFrame for CSV export."""
    rows: list[dict[str, Any]] = []
    for strategy_name, strategy_data in metrics_payload["strategies"].items():
        for segment_name, segment_cohorts in strategy_data["segments"].items():
            for cohort_name, cohort_metrics in segment_cohorts.items():
                row: dict[str, Any] = {
                    "strategy": strategy_name,
                    "segment": segment_name,
                    "cohort": cohort_name,
                }
                row.update(cohort_metrics)
                rows.append(row)
    return pd.DataFrame(rows)


def save_evaluation_artifacts(
    output_dir: Path,
    *,
    metrics_payload: dict[str, Any],
    metadata_payload: dict[str, Any],
    user_results_df: pd.DataFrame,
) -> dict[str, Path]:
    """Persist all Phase 18 evaluation artifacts to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "evaluation_metrics.json"
    summary_csv_path = output_dir / "evaluation_summary.csv"
    segment_csv_path = output_dir / "evaluation_by_user_segment.csv"
    metadata_path = output_dir / "evaluation_metadata.json"
    user_results_path = output_dir / "evaluation_user_results.parquet"

    _write_strict_json(metrics_path, metrics_payload)
    _write_strict_json(metadata_path, metadata_payload)

    summary_df = build_summary_dataframe(metrics_payload)
    summary_df.to_csv(summary_csv_path, index=False)

    segment_df = build_segment_dataframe(metrics_payload)
    segment_df.to_csv(segment_csv_path, index=False)

    user_results_df.to_parquet(user_results_path, index=False)

    return {
        "evaluation_metrics_json": metrics_path,
        "evaluation_summary_csv": summary_csv_path,
        "evaluation_by_user_segment_csv": segment_csv_path,
        "evaluation_metadata_json": metadata_path,
        "evaluation_user_results_parquet": user_results_path,
    }
