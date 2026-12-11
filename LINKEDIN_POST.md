# LinkedIn Post

> Draft only. Do not auto-post.

---

A 12 second gap in a sensor log looks like nothing. It can ruin a week of model training.

I spent the day building a small tool for the problem Juxta solves every day: collecting IMU and GNSS data in the field, then proving it is good enough to train on.

The tool runs eight protocol checks on a session and names the exact fault. Wrong sample rate. Frozen gyro. Missing metadata. A dropout with the timestamp. Then it cleans the file, resamples it to a fixed rate, splits it by time, and writes a hashed manifest, so the training set is reproducible.

The part I like most is the fault injector. It puts six real collection failures into a clean walk, so you can watch each one get caught. A checker you cannot break is a checker you cannot trust.

Python, Pandas, NumPy, Streamlit. Six files, one command.

Repo: [REPO LINK]

I am looking for a data collection and processing internship where this kind of detail matters. If that is your team, I would like to talk.

---

**Word count:** 165. Cut the last line to reach 140 if needed.
