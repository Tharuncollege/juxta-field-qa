"""Turn a raw session into a clean, reproducible training set.

Steps: drop bad rows, resample to a fixed rate, mark filled samples,
split by time into train and validation, and hash every output file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .simulate import GNSS_COLUMNS, IMU_COLUMNS


def clean_imu(imu: pd.DataFrame) -> pd.DataFrame:
    """Sort by time, drop duplicate timestamps and rows without a time."""
    if imu is None or imu.empty:
        return pd.DataFrame(columns=IMU_COLUMNS)
    df = imu.copy()
    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="first")
    return df.reset_index(drop=True)


def find_gaps(imu: pd.DataFrame, factor: float = 3.0) -> list[tuple[float, float]]:
    """Return (start, end) of every break longer than `factor` normal steps."""
    if len(imu) < 10:
        return []
    stamps = imu["timestamp"].to_numpy(dtype=float)
    steps = np.diff(stamps)
    limit = factor * float(np.median(steps))
    breaks = []
    for index, step in enumerate(steps):
        if step > limit:
            breaks.append((float(stamps[index]), float(stamps[index + 1])))
    return breaks


def resample_imu(imu: pd.DataFrame, target_hz: float = 100.0) -> tuple[pd.DataFrame, list[tuple[float, float]]]:
    """Put IMU samples on an even time grid and flag the filled samples."""
    df = clean_imu(imu)
    if df.empty:
        return df, []

    gaps = find_gaps(df)
    stamps = df["timestamp"].to_numpy(dtype=float)
    grid = np.arange(stamps[0], stamps[-1], 1.0 / target_hz)
    out = {"timestamp": grid}

    for col in IMU_COLUMNS[1:]:
        if col in df.columns:
            out[col] = np.interp(grid, stamps, df[col].to_numpy(dtype=float))

    # A sample is "filled" when it sits inside a gap in the raw data.
    filled = np.zeros(len(grid), dtype=bool)
    for start, end in gaps:
        filled |= (grid > start) & (grid < end)
    out["interpolated"] = filled

    cleaned = pd.DataFrame(out)
    return cleaned, gaps


def clean_gnss(gnss: pd.DataFrame) -> pd.DataFrame:
    """Keep only fixes with a sane position and a usable HDOP."""
    if gnss is None or gnss.empty:
        return pd.DataFrame(columns=GNSS_COLUMNS)
    df = gnss.copy()
    df = df.dropna(subset=["timestamp", "lat", "lon"])
    df = df[df["lat"].between(-90, 90) & df["lon"].between(-180, 180)]
    if "hdop" in df.columns:
        df = df[df["hdop"] < 5.0]
    return df.sort_values("timestamp").reset_index(drop=True)


def split_by_time(imu: pd.DataFrame, train_ratio: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time, never at random, so no future sample leaks into training."""
    if imu.empty:
        return imu, imu.iloc[0:0]
    cut = int(len(imu) * train_ratio)
    return imu.iloc[:cut].copy(), imu.iloc[cut:].copy()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def write_outputs(
    train_imu: pd.DataFrame,
    val_imu: pd.DataFrame,
    gnss: pd.DataFrame,
    output_dir: Path,
) -> tuple[Path, dict]:
    """Write the training files and a manifest that proves what was produced."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "train_imu.csv": train_imu,
        "val_imu.csv": val_imu,
        "gnss.csv": gnss,
    }
    for name, frame in files.items():
        frame.to_csv(output_dir / name, index=False)

    manifest = {
        "files": {
            name: {
                "rows": int(len(frame)),
                "sha256": sha256_file(output_dir / name),
            }
            for name, frame in files.items()
        },
        "split": {
            "train_rows": int(len(train_imu)),
            "val_rows": int(len(val_imu)),
            "rule": "time-based 80/20, no shuffle",
        },
        "interpolated_rows": int(train_imu.get("interpolated", pd.Series(dtype=bool)).sum())
        + int(val_imu.get("interpolated", pd.Series(dtype=bool)).sum()),
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return output_dir, manifest
