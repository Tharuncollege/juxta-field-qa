"""The eight quality checks that run on every collection session.

Each check returns PASS, WARN or FAIL plus one plain sentence that says
what is wrong and where. The score is the share of checks that pass,
with a WARN counting as half.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulate import GNSS_COLUMNS, IMU_COLUMNS, IMU_HZ

REQUIRED_META = ["session_id", "device", "collector", "site", "started_at", "protocol_version"]
ACCEL_COLUMNS = ["ax", "ay", "az"]
GYRO_COLUMNS = ["gx", "gy", "gz"]


@dataclass
class Check:
    name: str
    status: str          # "PASS", "WARN" or "FAIL"
    detail: str

    @property
    def icon(self) -> str:
        return {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}[self.status]


def _missing_columns(df: pd.DataFrame, needed: list[str]) -> list[str]:
    return [col for col in needed if col not in df.columns]


def _check_files(errors: list[str]) -> Check:
    if errors:
        return Check("Required files", "FAIL", "; ".join(errors) + ".")
    return Check("Required files", "PASS", "imu.csv, gnss.csv and meta.json all loaded.")


def _check_schema(imu, gnss) -> Check:
    problems = []
    if imu is None:
        problems.append("imu.csv not loaded")
    else:
        missing = _missing_columns(imu, IMU_COLUMNS)
        if missing:
            problems.append("imu.csv missing columns: " + ", ".join(missing))
    if gnss is None:
        problems.append("gnss.csv not loaded")
    else:
        missing = _missing_columns(gnss, GNSS_COLUMNS)
        if missing:
            problems.append("gnss.csv missing columns: " + ", ".join(missing))
    if problems:
        return Check("Column schema", "FAIL", "; ".join(problems) + ".")
    return Check("Column schema", "PASS", "Both files have every column from the protocol.")


def _check_metadata(meta: dict) -> Check:
    missing = [key for key in REQUIRED_META if not meta.get(key)]
    if not missing:
        return Check("Session metadata", "PASS", "All six required fields are filled.")
    status = "FAIL" if len(missing) >= 3 else "WARN"
    return Check(
        "Session metadata",
        status,
        f"{len(missing)} required field(s) empty: " + ", ".join(missing) + ".",
    )


def _check_timestamps(imu) -> Check:
    if imu is None or "timestamp" not in imu.columns:
        return Check("Timestamps", "FAIL", "No timestamp column to check.")
    stamps = imu["timestamp"].to_numpy(dtype=float)
    duplicates = int(pd.Series(stamps).duplicated().sum())
    back_steps = int((np.diff(stamps) < 0).sum())
    if duplicates or back_steps:
        return Check(
            "Timestamps",
            "FAIL",
            f"{duplicates} duplicate and {back_steps} out-of-order timestamps. "
            "The recorder clock is not reliable.",
        )
    return Check("Timestamps", "PASS", "Timestamps always move forward, with no duplicates.")


def _check_gaps(imu) -> tuple[Check, float]:
    """Return the gap check and the gap threshold used, for reuse in plots."""
    if imu is None or len(imu) < 10:
        return Check("Sampling gaps", "FAIL", "Too few samples to measure gaps."), 0.0
    steps = np.diff(imu["timestamp"].to_numpy(dtype=float))
    median = float(np.median(steps))
    limit = 3 * median
    gaps = steps[steps > limit]
    if gaps.size == 0:
        return Check("Sampling gaps", "PASS", f"No gap longer than {limit * 1000:.0f} ms."), limit
    lost_seconds = float(gaps.sum() - gaps.size * median)
    longest = float(gaps.max())
    status = "FAIL" if longest > 2.0 else "WARN"
    return (
        Check(
            "Sampling gaps",
            status,
            f"{gaps.size} gap(s). Longest {longest:.2f} s, about {lost_seconds:.1f} s of data lost.",
        ),
        limit,
    )


def _check_rate(imu, meta: dict) -> Check:
    if imu is None or len(imu) < 10:
        return Check("Sample rate", "FAIL", "Too few samples to measure the rate.")
    steps = np.diff(imu["timestamp"].to_numpy(dtype=float))
    hz = 1.0 / float(np.median(steps))
    expected = float(meta.get("expected_imu_hz") or IMU_HZ)
    error = abs(hz - expected) / expected
    # Jitter: how uneven the spacing is at the 95th percentile.
    jitter_ms = float(np.percentile(steps, 95) * 1000)

    if error > 0.10:
        return Check(
            "Sample rate",
            "FAIL",
            f"Measured {hz:.0f} Hz but the protocol expects {expected:.0f} Hz "
            f"({error * 100:.0f}% off). Model training will misread time.",
        )
    if error > 0.02 or jitter_ms > 25:
        return Check(
            "Sample rate",
            "WARN",
            f"{hz:.1f} Hz (expected {expected:.0f} Hz), p95 step {jitter_ms:.0f} ms.",
        )
    return Check("Sample rate", "PASS", f"{hz:.1f} Hz, p95 step {jitter_ms:.0f} ms. Stable.")


def _check_sensors(imu) -> Check:
    if imu is None:
        return Check("Sensor health", "FAIL", "imu.csv not loaded.")
    problems = []

    sensor_cols = [c for c in ACCEL_COLUMNS + GYRO_COLUMNS if c in imu.columns]
    if sensor_cols:
        nan_rate = float(imu[sensor_cols].isna().mean().mean()) * 100
        if nan_rate > 0.5:
            problems.append(f"{nan_rate:.1f}% empty sensor values")

    # A frozen sensor repeats one value. Look at 1 second windows.
    window = int(IMU_HZ)
    for col in sensor_cols:
        series = imu[col].to_numpy(dtype=float)
        if len(series) < window * 3:
            continue
        frozen_windows = 0
        for start in range(0, len(series) - window, window):
            if np.nanstd(series[start:start + window]) < 1e-6:
                frozen_windows += 1
        if frozen_windows >= 2:
            problems.append(f"{col} flat for {frozen_windows} whole window(s)")

    if all(c in imu.columns for c in ACCEL_COLUMNS):
        magnitude = np.sqrt((imu[ACCEL_COLUMNS] ** 2).sum(axis=1))
        spikes = int((magnitude > 39.2).sum())    # over 4 g
        if spikes > len(imu) * 0.01:
            problems.append(f"{spikes} accel spikes over 4 g")

    if problems:
        status = "FAIL" if any("frozen" in p for p in problems) else "WARN"
        return Check("Sensor health", status, "; ".join(problems) + ".")
    return Check("Sensor health", "PASS", "No frozen channel, no empty values, no clipping.")


def _check_gnss(gnss, imu) -> Check:
    if gnss is None or imu is None or gnss.empty:
        return Check("GNSS coverage", "FAIL", "No satellite fixes at all.")
    duration = float(imu["timestamp"].iloc[-1] - imu["timestamp"].iloc[0])
    coverage = min(1.0, len(gnss) / max(duration, 1.0))     # 1 Hz fixes
    longest_gap = float(np.diff(gnss["timestamp"].to_numpy(dtype=float)).max()) if len(gnss) > 1 else duration

    if coverage < 0.25:
        return Check(
            "GNSS coverage",
            "WARN",
            f"{coverage * 100:.0f}% coverage. Fine for an indoor test, "
            "but the session cannot be used as a GPS reference.",
        )
    if coverage < 0.8 or longest_gap > 10:
        return Check(
            "GNSS coverage",
            "WARN",
            f"{coverage * 100:.0f}% coverage, longest gap {longest_gap:.0f} s.",
        )
    return Check("GNSS coverage", "PASS", f"{coverage * 100:.0f}% coverage, 1 Hz fixes.")


def run_checks(session: dict, load_errors: list[str] | None = None) -> list[Check]:
    """Run all eight checks in protocol order."""
    errors = load_errors or []
    imu, gnss, meta = session.get("imu"), session.get("gnss"), session.get("meta") or {}
    gap_check, _ = _check_gaps(imu)
    return [
        _check_files(errors),
        _check_schema(imu, gnss),
        _check_metadata(meta),
        _check_timestamps(imu),
        gap_check,
        _check_rate(imu, meta),
        _check_sensors(imu),
        _check_gnss(gnss, imu),
    ]


def health_score(results: list[Check]) -> int:
    """0-100 score: PASS = 1 point, WARN = 0.5 point."""
    points = sum({"PASS": 1.0, "WARN": 0.5, "FAIL": 0.0}[c.status] for c in results)
    return int(round(100 * points / max(len(results), 1)))


def verdict(results: list[Check]) -> str:
    """One word for the top of the page."""
    if any(c.status == "FAIL" for c in results):
        return "REJECT"
    if any(c.status == "WARN" for c in results):
        return "REVIEW"
    return "ACCEPT"


def timeline_frame(imu) -> pd.DataFrame:
    """Per-sample step size in ms, for the sampling plot."""
    if imu is None or len(imu) < 2:
        return pd.DataFrame({"timestamp": [], "step_ms": []})
    stamps = imu["timestamp"].to_numpy(dtype=float)
    return pd.DataFrame({
        "timestamp": stamps[1:],
        "step_ms": np.diff(stamps) * 1000,
    })
