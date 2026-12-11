"""Write the documents that travel with a session.

- QA report: what went wrong, in plain text, for the field team.
- Dataset card: what the data is, for the people who will train on it.
- Session log: machine-readable record for the data pipeline.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from .checks import Check, health_score, verdict


def qa_report(session: dict, results: list[Check], load_errors: list[str] | None = None) -> str:
    """Markdown QA report, ready to paste into a ticket."""
    meta = session.get("meta") or {}
    score = health_score(results)
    lines = [
        "# Field Session QA Report",
        "",
        f"- Session: `{meta.get('session_id', 'unknown')}`",
        f"- Device: {meta.get('device', 'missing')}",
        f"- Collector: {meta.get('collector', 'missing')}",
        f"- Site: {meta.get('site', 'missing')}",
        f"- Verdict: **{verdict(results)}** (health score {score}/100)",
        "",
        "## Checks",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for check in results:
        lines.append(f"| {check.name} | {check.icon} {check.status} | {check.detail} |")

    failed = [c for c in results if c.status != "PASS"]
    lines += ["", "## What to do next", ""]
    if not failed:
        lines.append("Session is clean. Send it to the training queue.")
    else:
        for check in failed:
            lines.append(f"- **{check.name}**: {check.detail}")

    if load_errors:
        lines += ["", "## File errors", ""] + [f"- {error}" for error in load_errors]
    return "\n".join(lines) + "\n"


def dataset_card(
    session: dict,
    results: list[Check],
    train_rows: int,
    val_rows: int,
    target_hz: float,
    interpolated_rows: int,
) -> str:
    """A short datasheet that explains the dataset's limits."""
    meta = session.get("meta") or {}
    warnings = [c.detail for c in results if c.status != "PASS"]
    lines = [
        "# Dataset Card",
        "",
        "## What this data is",
        f"One field session of inertial movement and satellite fixes for positioning model training.",
        "",
        "## Where it came from",
        f"- Session: `{meta.get('session_id', 'unknown')}`",
        f"- Environment: {meta.get('environment', 'unknown')}",
        f"- Device and firmware: {meta.get('device', 'missing')}, {meta.get('firmware', 'unknown')}",
        f"- Collector: {meta.get('collector', 'missing')}",
        f"- Protocol: {meta.get('protocol_version', 'unknown')}",
        f"- Collected: {meta.get('started_at', 'unknown')}",
        "",
        "## Shape",
        f"- Sample rate after cleaning: {target_hz:.0f} Hz",
        f"- Train rows: {train_rows:,} (first 80% of the walk)",
        f"- Validation rows: {val_rows:,} (last 20%, never shuffled)",
        f"- Filled samples inside gaps: {interpolated_rows:,}",
        "",
        "## Known limits",
    ]
    lines += [f"- {text}" for text in warnings] or ["- No quality issues found."]
    lines += [
        "",
        "## Use",
        "Train on `train_imu.csv`, validate on `val_imu.csv`. Drop rows where "
        "`interpolated` is true if the model must see real sensor data only.",
        "",
        f"_Card generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}._",
    ]
    return "\n".join(lines) + "\n"


def session_log(session: dict, results: list[Check], made_by: str = "juxta-field-qa") -> dict:
    """JSON record for the pipeline. One entry per session."""
    counts = pd.Series([c.status for c in results]).value_counts().to_dict()
    return {
        "made_by": made_by,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session": session.get("meta") or {},
        "score": health_score(results),
        "verdict": verdict(results),
        "counts": {key: int(value) for key, value in counts.items()},
        "checks": [{"name": c.name, "status": c.status, "detail": c.detail} for c in results],
        "injected_faults": session.get("faults", []),
    }


def to_json(data: dict) -> str:
    return json.dumps(data, indent=2)
