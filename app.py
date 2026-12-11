"""Juxta Field Session QA — check and clean a field collection session.

Run:
    streamlit run app.py

Three steps, three tabs:
    1. QA report   — run the eight checks and see what is wrong.
    2. Clean       — resample, split, and download a training set.
    3. Documents   — QA report, dataset card and session log.
"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from qa import checks as qa_checks
from qa import prep, report
from qa import simulate

st.set_page_config(page_title="Juxta Field Session QA", page_icon="📡", layout="wide")


# --------------------------------------------------------------------------
# Session handling
# --------------------------------------------------------------------------
def load_from_folder(folder: Path) -> None:
    """Read a session folder from disk and store it in the page state."""
    session, errors = simulate.load_session(folder)
    st.session_state["folder"] = folder
    st.session_state["session"] = session
    st.session_state["errors"] = errors
    st.session_state["results"] = qa_checks.run_checks(session, errors)


def make_new_session(minutes: float, seed: int, faults: list[str]) -> None:
    """Generate a session, write it to a temp folder, then load it back."""
    old = st.session_state.get("folder")
    if old and Path(old).exists():
        shutil.rmtree(old, ignore_errors=True)
    session = simulate.make_session(minutes=minutes, seed=seed, faults=tuple(faults))
    folder = Path(tempfile.mkdtemp(prefix="juxta_session_"))
    simulate.write_session(session, folder)
    load_from_folder(folder)
    # load_session reads the files, so the injected faults are noted here.
    st.session_state["session"]["faults"] = list(faults)


def zip_bytes(files: dict[str, bytes]) -> bytes:
    """Pack several files into one zip download."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------
# Sidebar: collection setup and the fault injector
# --------------------------------------------------------------------------
st.sidebar.title("Collection session")
st.sidebar.caption("The demo walk is generated, never recorded. Same file shape as the field.")

minutes = st.sidebar.slider("Walk length (minutes)", 2, 10, 6)
seed = st.sidebar.number_input("Session seed", 1, 999, 7, help="Same seed, same walk.")
faults = st.sidebar.multiselect(
    "Fault injector",
    options=list(simulate.FAULTS),
    format_func=lambda key: key.replace("_", " "),
    help="Add real field problems, then watch the QA checks catch them.",
)
for key in faults:
    st.sidebar.caption(f"• {simulate.FAULTS[key]}")
st.sidebar.caption("Press Generate session to apply the faults.")

if st.sidebar.button("Generate session", width="stretch", type="primary"):
    make_new_session(minutes, int(seed), faults)

uploaded = st.sidebar.file_uploader("Or open a session .zip", type="zip")
if uploaded is not None:
    if st.session_state.get("upload_name") != uploaded.name:
        extract_to = Path(tempfile.mkdtemp(prefix="juxta_upload_"))
        with zipfile.ZipFile(uploaded) as archive:
            archive.extractall(extract_to)
        # Sessions are often zipped one level down.
        folder = extract_to
        for child in extract_to.iterdir():
            if child.is_dir() and (child / "imu.csv").exists():
                folder = child
                break
        load_from_folder(folder)
        st.session_state["upload_name"] = uploaded.name

if "session" not in st.session_state:
    make_new_session(minutes, int(seed), [])

session = st.session_state["session"]
results = st.session_state["results"]
errors = st.session_state["errors"]
imu, gnss, meta = session.get("imu"), session.get("gnss"), session.get("meta") or {}

score = qa_checks.health_score(results)
state = qa_checks.verdict(results)


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("📡 Field Session QA")
st.caption("Catch a bad collection session before it reaches model training.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Health score", f"{score}/100")
col2.metric("Verdict", state)
col3.metric("IMU rows", f"{0 if imu is None else len(imu):,}")
col4.metric(
    "Duration",
    "–" if imu is None or imu.empty else f"{imu['timestamp'].iloc[-1] - imu['timestamp'].iloc[0]:.1f} s",
)

if session.get("faults"):
    st.warning("Injected faults in this session: " + ", ".join(session["faults"]))
elif score == 100:
    st.success("Clean session. All eight protocol checks pass.")

# Filled in by tab 2 and reused by tab 3.
clean_imu = train_imu = val_imu = None
clean_gnss = None
target_hz = 100.0
filled_rows = 0

tab_qa, tab_prep, tab_docs = st.tabs(["1 · QA report", "2 · Clean and split", "3 · Documents"])


# --------------------------------------------------------------------------
# Tab 1: the checks
# --------------------------------------------------------------------------
with tab_qa:
    table = pd.DataFrame(
        [{"": c.icon, "Check": c.name, "Status": c.status, "Detail": c.detail} for c in results]
    )
    st.dataframe(table, hide_index=True, width="stretch")

    if errors:
        st.error("File errors: " + "; ".join(errors))

    st.subheader("Sampling timeline")
    steps = qa_checks.timeline_frame(imu)
    if steps.empty:
        st.info("No IMU samples to plot.")
    else:
        figure = px.line(steps, x="timestamp", y="step_ms", labels={"timestamp": "seconds", "step_ms": "milliseconds between samples"})
        figure.add_hline(y=float(steps["step_ms"].median()), line_dash="dot", annotation_text="median")
        figure.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(figure, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Satellite fixes")
        if gnss is None or gnss.empty:
            st.info("No GNSS fixes in this session.")
        else:
            path_figure = px.scatter(
                gnss, x="lon", y="lat", color="hdop",
                labels={"lon": "longitude", "lat": "latitude", "hdop": "HDOP"},
            )
            path_figure.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(path_figure, width="stretch")
    with right:
        st.subheader("Session metadata")
        st.json(meta if meta else {"status": "missing"})

    with st.expander("Look at the raw rows"):
        if imu is not None:
            st.write("imu.csv")
            st.dataframe(imu.head(200), width="stretch")
        if gnss is not None:
            st.write("gnss.csv")
            st.dataframe(gnss.head(50), width="stretch")

    st.download_button(
        "Download QA report",
        data=report.qa_report(session, results, errors).encode("utf-8"),
        file_name="qa_report.md",
        mime="text/markdown",
    )


# --------------------------------------------------------------------------
# Tab 2: clean and split
# --------------------------------------------------------------------------
with tab_prep:
    st.subheader("Build the training set")
    col_a, col_b = st.columns(2)
    target_hz = col_a.selectbox("Resample to", [100.0, 50.0, 20.0], index=0)
    train_ratio = col_b.slider("Training share", 0.5, 0.9, 0.8, 0.05)

    if imu is None or imu.empty:
        st.error("No IMU data. Fix the session files first.")
    else:
        clean_imu, gaps = prep.resample_imu(imu, target_hz)
        train_imu, val_imu = prep.split_by_time(clean_imu, train_ratio)
        clean_gnss = prep.clean_gnss(gnss)
        filled_rows = int(clean_imu["interpolated"].sum())

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Raw rows", f"{len(imu):,}")
        col2.metric("Clean rows", f"{len(clean_imu):,}")
        col3.metric("Train / val", f"{len(train_imu):,} / {len(val_imu):,}")
        col4.metric("Filled samples", f"{filled_rows:,}")

        if gaps:
            st.info(f"{len(gaps)} gap(s) were filled by interpolation. Those rows are marked.")

        with st.expander("Look at the cleaned rows"):
            st.dataframe(clean_imu.head(200), width="stretch")

        folder = Path(tempfile.mkdtemp(prefix="juxta_out_"))
        out_dir, manifest = prep.write_outputs(train_imu, val_imu, clean_gnss, folder)
        st.code(json.dumps(manifest, indent=2), language="json")

        payload = {name: (out_dir / name).read_bytes() for name in manifest["files"]}
        payload["manifest.json"] = (out_dir / "manifest.json").read_bytes()
        st.download_button(
            "Download training set (.zip)",
            data=zip_bytes(payload),
            file_name="juxta_training_set.zip",
            mime="application/zip",
            type="primary",
        )


# --------------------------------------------------------------------------
# Tab 3: the documents
# --------------------------------------------------------------------------
with tab_docs:
    st.subheader("QA report")
    text = report.qa_report(session, results, errors)
    st.markdown(text)

    card = report.dataset_card(
        session,
        results,
        train_rows=0 if train_imu is None else len(train_imu),
        val_rows=0 if val_imu is None else len(val_imu),
        target_hz=target_hz,
        interpolated_rows=filled_rows,
    )
    st.subheader("Dataset card")
    st.markdown(card)

    log = report.session_log(session, results)
    st.subheader("Session log")
    st.json(log)

    st.download_button(
        "Download documents (.zip)",
        data=zip_bytes({
            "qa_report.md": text.encode("utf-8"),
            "dataset_card.md": card.encode("utf-8"),
            "session_log.json": report.to_json(log).encode("utf-8"),
        }),
        file_name="juxta_session_documents.zip",
        mime="application/zip",
    )
