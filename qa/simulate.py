"""Create, save and load a field collection session.

A session is the same shape as a real Juxta collection run:

    session_folder/
        imu.csv     100 Hz accelerometer + gyroscope log
        gnss.csv    1 Hz satellite position fixes
        meta.json   who collected, where, with which device

The walk is generated, not recorded. The movement is simple physics
(speed, heading, footfall) so the numbers behave like a real walk.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

IMU_HZ = 100.0          # expected accelerometer sample rate
GNSS_HZ = 1.0           # expected satellite fix rate
IMU_COLUMNS = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz", "temp_c"]
GNSS_COLUMNS = ["timestamp", "lat", "lon", "hdop"]

# Each fault is a real problem seen during field collection.
FAULTS = {
    "wrong_sample_rate": "Device logs at 60 Hz instead of the 100 Hz protocol.",
    "packet_dropout": "Radio drops a 12 second burst of IMU samples.",
    "frozen_sensor": "Gyro sticks on one value for 8 seconds.",
    "battery_cutoff": "Recorder dies at 70% of the walk.",
    "missing_metadata": "meta.json lacks device, collector and site.",
    "gnss_blackout": "No satellite fix for most of the walk (indoor test).",
}


def _walk(minutes: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (imu, gnss) for one straight-forward indoor/outdoor walk."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * IMU_HZ)
    dt = 1.0 / IMU_HZ
    t = np.arange(n) * dt

    # Speed moves slowly. Heading turns now and then, like a person walking.
    speed = 1.25 + 0.18 * np.sin(2 * np.pi * t / 45.0)
    turn_deg = np.zeros(n)
    for start in range(0, n, int(20 * IMU_HZ)):
        turn_deg[start:start + int(3 * IMU_HZ)] = rng.uniform(-25, 25)
    yaw_rate = np.deg2rad(turn_deg)              # rad/s
    heading = np.cumsum(yaw_rate) * dt           # rad

    forward = np.gradient(speed, dt)
    forward = np.convolve(forward, np.ones(51) / 51, mode="same")
    lateral = speed * yaw_rate
    vertical = 9.81 + 0.35 * np.sin(2 * np.pi * t * 1.8)   # footfall bounce

    imu = pd.DataFrame({
        "timestamp": t,
        "ax": forward + rng.normal(0, 0.05, n),
        "ay": lateral + rng.normal(0, 0.05, n),
        "az": vertical + rng.normal(0, 0.05, n),
        "gx": rng.normal(0, 0.02, n),
        "gy": rng.normal(0, 0.02, n),
        "gz": yaw_rate + rng.normal(0, 0.01, n),
        "temp_c": 29.5 + rng.normal(0, 0.05, n),
    })

    # Convert the path to local east/north metres, then to lat/lon.
    east = np.cumsum(speed * np.cos(heading)) * dt
    north = np.cumsum(speed * np.sin(heading)) * dt
    step = int(IMU_HZ / GNSS_HZ)
    lat0, lon0 = 37.7749, -122.4194
    gnss = pd.DataFrame({
        "timestamp": t[::step],
        "lat": lat0 + (north[::step] + rng.normal(0, 1.2, len(t[::step]))) / 111_320.0,
        "lon": lon0 + (east[::step] + rng.normal(0, 1.2, len(t[::step]))) / 88_000.0,
        "hdop": np.round(np.abs(rng.normal(1.1, 0.25, len(t[::step]))), 2),
    })
    return imu, gnss


def make_session(minutes: float = 6.0, seed: int = 7, faults: tuple[str, ...] = ()) -> dict:
    """Build one session. `faults` injects real field problems."""
    imu, gnss = _walk(minutes, seed)
    meta = {
        "session_id": f"JX-{seed:03d}-{int(minutes * 60)}",
        "device": "NODE1 dev board #14",
        "firmware": "0.9.3",
        "collector": "field team A",
        "site": "Bay Area warehouse, aisle 4",
        "environment": "indoor",
        "protocol_version": "imu-protocol v2",
        "started_at": "2026-11-18T09:14:00-08:00",
        "expected_imu_hz": IMU_HZ,
        "notes": "Baseline walk, no faults expected.",
    }

    if "wrong_sample_rate" in faults:
        rate = 60.0
        grid = np.arange(0.0, imu["timestamp"].iloc[-1], 1.0 / rate)
        imu = pd.DataFrame({
            col: np.interp(grid, imu["timestamp"], imu[col].to_numpy())
            for col in IMU_COLUMNS
        })

    if "packet_dropout" in faults:
        start = imu["timestamp"].iloc[len(imu) // 3]
        imu = imu[~imu["timestamp"].between(start, start + 12.0)]

    if "frozen_sensor" in faults:
        start = imu["timestamp"].iloc[len(imu) // 2]
        window = imu["timestamp"].between(start, start + 8.0)
        imu.loc[window, ["gx", "gy", "gz"]] = 0.0

    if "battery_cutoff" in faults:
        imu = imu.iloc[: int(len(imu) * 0.7)]
        gnss = gnss[gnss["timestamp"] <= imu["timestamp"].iloc[-1]]

    if "gnss_blackout" in faults:
        gnss = gnss.iloc[: max(1, int(len(gnss) * 0.1))]
        meta["environment"] = "indoor, deep aisle"

    if "missing_metadata" in faults:
        for key in ("device", "collector", "site"):
            meta.pop(key, None)

    return {"imu": imu, "gnss": gnss, "meta": meta, "faults": list(faults)}


def write_session(session: dict, folder: Path) -> Path:
    """Write imu.csv, gnss.csv and meta.json to `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    session["imu"].to_csv(folder / "imu.csv", index=False)
    session["gnss"].to_csv(folder / "gnss.csv", index=False)
    with open(folder / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(session["meta"], handle, indent=2)
    return folder


def load_session(folder: Path) -> tuple[dict, list[str]]:
    """Read a session folder back. Never raises: bad files become error notes."""
    folder = Path(folder)
    errors: list[str] = []
    session: dict = {"imu": None, "gnss": None, "meta": {}, "faults": []}

    for name, key in (("imu.csv", "imu"), ("gnss.csv", "gnss")):
        path = folder / name
        if not path.exists():
            errors.append(f"{name} is missing")
            continue
        try:
            session[key] = pd.read_csv(path)
        except Exception as exc:                     # corrupt or empty file
            errors.append(f"{name} cannot be read ({exc.__class__.__name__})")

    meta_path = folder / "meta.json"
    if not meta_path.exists():
        errors.append("meta.json is missing")
    else:
        try:
            session["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            errors.append("meta.json is not valid JSON")
    return session, errors
