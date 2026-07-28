"""
experiment_log.py
-----------------
Append-only experiment logging to CSV (and optional SQLite) for run comparison.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "experiments" / "runs.csv"
DEFAULT_SQLITE = PROJECT_ROOT / "experiments" / "runs.sqlite"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        return str(obj)


def new_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{uuid.uuid4().hex[:8]}"


def log_experiment(
    config: dict,
    metrics: dict,
    features_used: list[str],
    log_path: Optional[str | Path] = None,
    sqlite_path: Optional[str | Path] = None,
    run_id: Optional[str] = None,
    notes: str = "",
) -> str:
    """
    Append one experiment row to CSV; also upsert into SQLite if path given.

    Returns the run_id.
    """
    run_id = run_id or new_run_id()
    csv_path = Path(log_path) if log_path else DEFAULT_CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
        "features_used": json.dumps(list(features_used)),
        "n_features": len(features_used),
        "config_json": json.dumps({k: _jsonable(v) for k, v in config.items()}, default=str),
        **{f"metric_{k}": _jsonable(v) for k, v in metrics.items()},
    }

    df_row = pd.DataFrame([row])
    if csv_path.exists():
        df_row.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        df_row.to_csv(csv_path, mode="w", header=True, index=False)

    db_path = Path(sqlite_path) if sqlite_path else DEFAULT_SQLITE
    _log_sqlite(db_path, row)
    return run_id


def _log_sqlite(db_path: Path, row: dict) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                timestamp_utc TEXT,
                notes TEXT,
                features_used TEXT,
                n_features INTEGER,
                config_json TEXT,
                metrics_json TEXT
            )
            """
        )
        metric_keys = {k: v for k, v in row.items() if k.startswith("metric_")}
        conn.execute(
            """
            INSERT OR REPLACE INTO runs
            (run_id, timestamp_utc, notes, features_used, n_features, config_json, metrics_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["run_id"],
                row["timestamp_utc"],
                row["notes"],
                row["features_used"],
                row["n_features"],
                row["config_json"],
                json.dumps(metric_keys),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_experiments(log_path: Optional[str | Path] = None) -> pd.DataFrame:
    csv_path = Path(log_path) if log_path else DEFAULT_CSV
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)
