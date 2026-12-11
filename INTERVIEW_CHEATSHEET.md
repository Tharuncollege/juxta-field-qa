# Interview Cheatsheet — Juxta Data Collection/Processing Intern

Repo: https://github.com/Tharuncollege/juxta-field-qa

## 30-second pitch

"I built a session QA tool for Juxta-style field data. A collector records IMU and GNSS data into three files. My tool runs eight protocol checks on the spot and names the exact problem, like a 12 second dropout or a 60 Hz log when the protocol says 100 Hz. Then it cleans the session, resamples it to a fixed rate, splits it by time, and writes a hashed manifest so the training set is reproducible. To test the checker, I added a fault injector that puts six real collection failures into a clean walk. Each one gets caught."

## Walking through the architecture

1. **`qa/simulate.py`** — builds a walk from speed, heading and footfall, writes `imu.csv`, `gnss.csv`, `meta.json`, and loads them back without crashing on bad files. A corrupt JSON becomes an error note, not a traceback.
2. **`qa/checks.py`** — eight rules. Files, schema, metadata, timestamps, gaps, sample rate, sensor health, GNSS coverage. PASS is 1 point, WARN is 0.5, FAIL is 0. Any FAIL means REJECT.
3. **`qa/prep.py`** — drops duplicate timestamps, interpolates onto a fixed grid, marks every filled sample, splits 80/20 by time, and hashes each output.
4. **`qa/report.py`** — three documents: a QA report for the field team, a dataset card for the model team, and a JSON session log for the pipeline.
5. **`app.py`** — Streamlit page with three tabs. No logic in the UI.

## Five hard questions, with answers

**1. Why split by time and not at random?**
Because neighbouring sensor samples are almost the same. A random split puts sample 4,201 in training and 4,202 in validation. The model then looks good because it has seen the answer. A time split keeps the last 20% of the walk unseen, so the score means something.

**2. You interpolate gaps. Does that not fake data?**
It fills them, and it marks every filled row with `interpolated = True`. The dataset card reports the count, and the training team can drop those rows. Hiding the gap would be worse than filling it with a flag.

**3. How do you know the checks work?**
The fault injector. Each fault maps to a specific failure: `wrong_sample_rate` gives 60 Hz and fails the rate check, `packet_dropout` gives one 12 second gap, `frozen_sensor` gives flat windows on `gx`, `gy` and `gz`. I ran a clean session and a session with all six faults. Clean scores 100, all six score 52 and REJECT. If a check stops firing, the fault test shows it.

**4. What would you add before this goes near real data?**
Three things. A time-sync check between IMU and GNSS clocks, because that is a silent failure. A per-device drift baseline, because some units are just noisier. And a watcher on the upload folder so nobody has to press a button.

**5. Why is the data simulated?**
Because I cannot ship someone's field recording, and because a simulator lets me control the failure. The important part is the file contract: three files, same column names, same units. Real sessions drop in through the same loader. The tool does not care where the bytes came from.

## Known trade-offs

- **Simulated walk.** Realistic motion and noise, but not real terrain, multipath, or device quirks. Say this first, not last.
- **Fixed thresholds.** The gap limit is 3× the median step. A 20 Hz device would need its own limits, so the protocol version should drive the thresholds.
- **Interpolation is linear.** Good enough to keep a timeline intact, not good enough for high-dynamic motion.
- **No database.** Sessions are folders and JSON files. Fine for one intern and a shared drive, not for a team of ten.
- **GNSS is a reference only.** A low-coverage indoor session gets a WARN, not a FAIL, because indoor collection without satellites is the normal case for Juxta.

## If they ask what I would build next

A batch runner that checks a whole upload folder and returns one table: session, score, verdict, reason. That is the version a data operations team would actually use every morning.
