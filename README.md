# Juxta Field Session QA

A small tool for the job Juxta's data team does every day: collect sensor data in the field, then check that it is good enough to train a positioning model.

One command. One page. It answers three questions in under ten seconds:

1. **Is this session usable?** Eight protocol checks, each with a plain reason.
2. **What is wrong with it?** Gap timeline, satellite coverage, frozen sensors, bad metadata.
3. **Can it go to training?** Clean, resample, split by time, and write a hashed manifest.

---

## The problem

Juxta sends collectors out to record IMU and GNSS data in warehouses, hospitals and GPS-denied sites. One bad session — wrong sample rate, a 12 second dropout, a frozen gyro, missing metadata — can quietly poison a training run. Today that is found late, by hand, after the team is already back at the office.

This tool checks the session at the moment of collection and turns raw files into a clean, reproducible training set with a record of what was found.

## Quick start

```bash
git clone https://github.com/Tharuncollege/juxta-field-qa.git
cd juxta-field-qa
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Opens on `http://localhost:8501`. No keys, no database, no internet needed.

## Architecture

```mermaid
flowchart LR
    A[Field session<br/>imu.csv · gnss.csv · meta.json] --> B[qa/simulate.py<br/>write + load]
    B --> C[qa/checks.py<br/>8 protocol checks]
    C --> D{Score and verdict}
    D -->|ACCEPT| E[qa/prep.py<br/>clean · resample · split]
    D -->|REVIEW or REJECT| F[Field team<br/>fix and re-collect]
    E --> G[train_imu.csv<br/>val_imu.csv<br/>manifest.json]
    C --> H[qa/report.py<br/>QA report · dataset card · session log]
    F --> A
```

## Screenshots

| QA report | Fault injector |
| --- | --- |
| _add screenshot: `docs/qa-tab.png`_ | _add screenshot: `docs/faults.png`_ |

## The eight checks

| Check | Catches |
| --- | --- |
| Required files | missing `imu.csv`, `gnss.csv` or `meta.json`, unreadable files, invalid JSON |
| Column schema | a file that does not follow the protocol |
| Session metadata | empty device, collector, site, protocol version |
| Timestamps | duplicate or backward timestamps from a bad clock |
| Sampling gaps | dropouts, with the longest gap and lost seconds |
| Sample rate | wrong rate (for example 60 Hz instead of 100 Hz) and jitter |
| Sensor health | frozen channels, empty values, acceleration spikes over 4 g |
| GNSS coverage | too few satellite fixes for the walk |

The score gives PASS one point and WARN half a point. Any FAIL makes the verdict **REJECT**.

## Why I built the fault injector

A checker is only as good as the failures it catches. The fault injector puts six real collection problems into a clean walk — wrong sample rate, packet dropout, frozen gyro, battery cutoff, missing metadata, GNSS blackout — so you can watch each one get caught, with the exact timestamp or field named.

This is the part I would show in an interview. It shows I understand *how* field collection fails, not only how to write a validation rule. It also works as a training tool: new collectors can see what a bad session looks like before they cause one.

## Project layout

```
app.py             Streamlit page: three tabs, no business logic
qa/simulate.py     generate a realistic walk, write and load a session
qa/checks.py       the eight rules, the score and the verdict
qa/prep.py         clean, resample, time-based split, SHA-256 manifest
qa/report.py       QA report, dataset card, JSON session log
```

Six files, about 900 lines, no hidden magic.

## Try these

- Click **Generate session** with no faults: score 100, verdict ACCEPT.
- Add `wrong_sample_rate` and `frozen_sensor`: sample rate and sensor health fail.
- Add `packet_dropout`: one 12 second gap, and 1,203 filled samples appear in tab 2.
- Open the **Documents** tab and download the document pack.

## Limits and next steps

- The walk is simulated. Real sessions need the same three files; the loader and checks do not care where they come from.
- GNSS coordinates are treated as a reference only. Time sync between IMU and GNSS is a check I would add next.
- The next real step is a watcher on the upload folder that runs these checks automatically and writes the session log to a table.
