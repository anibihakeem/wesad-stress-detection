# Wearable Stress Detection: Can a Wrist Device Recognise Stress in Someone It Has Never Seen?

Stress affects health, wellbeing and performance, and wrist wearables such as smartwatches make it possible to monitor it cheaply and unobtrusively. But a stress model is only useful in practice if it works for **new people**, not just the people it was trained on.

This project uses the public **WESAD** dataset to build a wrist-based stress detector and test it the honest way: **always on a person the model has never seen**.

**Live dashboard:** *add your Streamlit link here after deploying*

![Person explorer: body signals and the model's stress prediction for one held-out participant](images/person_explorer.png)

---

## Key results

All scores are macro-F1 on **unseen people** (leave-one-subject-out), wrist sensors only, unless stated otherwise. 1.00 is perfect.

| Question | Result |
|---|---|
| Stress vs non-stress, best model (gradient boosting on hand-crafted features) | **0.948** |
| Baseline vs stress vs amusement (three classes) | **0.714** |
| Same model, but with a random split that mixes people | **0.999** |
| 1D CNN on raw wrist signals (deep learning) | **0.851** |
| Range across individual people | **0.62 to 1.00** |

**What this shows**
- **A wrist device detects stress well in new people.** Testing on unseen people gives 0.948 for stress vs non-stress.
- **Random splits are misleading.** Mixing the same person's data into training and test pushes the score to 0.999. With overlapping time windows, the model partly recognises *the person* rather than their state.
- **Hand-crafted features beat deep learning on small data.** Features built on physiology (heart rate variability, sweat responses) outperformed a 1D CNN learning from raw signals (0.948 vs 0.851). With only 15 people, there isn't enough data for the CNN to learn patterns that hold for a new person.
- **Three classes are much harder.** Amusement produces only small physical changes compared with calm, so it's hard to tell apart from baseline.
- **Performance varies between people.** Most people are detected very well, but a few are not (lowest 0.62). A real system has to handle these cases.

The notebook also compares wrist vs chest sensors, tests which wrist sensors are needed, and measures the effect of per-person normalisation (section 5). All of these results appear in the dashboard's **Experiments** tab.

---

## Data

**WESAD** (Wearable Stress and Affect Detection), Schmidt et al. (2018). There are 15 participants (S2 to S17; S1 and S12 were excluded by the authors because of sensor problems). Each wore:
- an **Empatica E4 wristband:** motion (32 Hz), pulse/BVP (64 Hz), skin conductance (4 Hz) and skin temperature (4 Hz)
- a **RespiBAN chest strap:** ECG, respiration, skin conductance, temperature and motion (all 700 Hz)

Each session has a **baseline** (calm reading), a **stress** condition (Trier Social Stress Test: public speaking and mental arithmetic) and an **amusement** condition (funny video clips).

The raw data (about 14 GB unzipped) is **not included** in this repository. Download it from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection).

---

## Method

1. **Windowing.** Each recording is cut into 60-second windows, one every 5 seconds. Only windows that lie entirely inside one condition are kept, which gives 6,102 windows in total.
2. **Signal processing and features** (NumPy and SciPy):
   - **Skin conductance:** split into a slow *tonic* level and fast *phasic* responses; count the sweat responses.
   - **Pulse (wrist) and ECG (chest):** band-pass filter, detect each heartbeat, compute heart rate and heart rate variability (SDNN, RMSSD, pNN50).
   - **Respiration:** breathing rate.
   - **Temperature and motion:** level, spread and trend.
3. **Per-person normalisation.** Each person's features are compared with their own data, because resting heart rate and sweat levels differ a lot between people.
4. **Models.** Logistic regression, random forest and gradient boosting (scikit-learn), plus a 1D CNN (PyTorch) on raw wrist signals.
5. **Validation.** **Leave-one-subject-out:** train on 14 people, test on the 15th, repeated for everyone. A random split is reported only to show how much it overstates performance.
6. **Metric.** Macro-F1, so the model can't score well just by predicting the most common class.

---

## Dashboard

An interactive Streamlit app (`app/app.py`) with five tabs:
- **Overview:** headline scores, key findings, and results for each person.
- **Person explorer:** pick a participant and see their skin conductance, heart rate and the model's predicted probability of stress over the session, with the true conditions shaded. Includes an adjustable alert threshold.
- **Live replay:** plays a session minute by minute, as if the person were wearing the watch.
- **Experiments:** wrist vs chest, which sensors are needed, and normalisation.
- **About:** method, limitations and citation.

Every prediction shown comes from a model that never saw that person.

**Overview**
![Dashboard overview: headline scores and results for each person](images/overview.png)

**Live replay**
![Live replay: the predicted probability of stress drawn minute by minute](images/live_replay.png)

**Experiments**
![Experiments: wrist vs chest and which wrist sensors are needed](images/experiments.png)

---

## How to run

**Requirements:** Python 3.10 or newer. A normal laptop is enough; no GPU is needed.

```bash
pip install -r requirements.txt
```

**1. Run the notebook**
1. Download and unzip WESAD.
2. Open `wesad_stress_detection.ipynb` and set `WESAD_DIR` in the first code cell to the folder that contains `S2`, `S3`, ...
3. Run all cells.

On a laptop CPU, feature extraction takes a few minutes and the experiments take about 40 minutes. The optional CNN (section 6, `RUN_CNN = True`) adds about an hour. Section 9 saves the dashboard files to `app/data/`.

**2. Run the dashboard**
```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

**Deploying the dashboard (free)**
1. Push this repository to GitHub, including `app/data/` (small derived files only, no raw data).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, choose this repository and set the main file to `app/app.py`.

---

## Repository structure

```
wesad-stress-detection/
├── README.md
├── requirements.txt              notebook dependencies
├── wesad_stress_detection.ipynb  the full analysis, with outputs
├── app/
│   ├── app.py                    Streamlit dashboard
│   ├── requirements.txt          dashboard dependencies
│   └── data/                     small files exported by notebook section 9
│       ├── predictions.csv
│       ├── signals.csv.gz
│       └── results.json
├── images/                       dashboard screenshots used in this README
└── .gitignore                    keeps raw data and large outputs out of git
```

---

## Limitations

- **A laboratory study.** WESAD's stress is psychological (public speaking and arithmetic) in mostly seated participants. In daily life, physical activity also raises heart rate and sweating, so a model trained here could confuse exercise or physical work with stress.
- **Only 15 people.** Results vary between individuals, and a larger, more diverse group is needed before real-world use.
- **No tuning.** The models and the CNN use reasonable default settings and a single run; tuning might change the exact scores.

## Next steps

- Combine **activity recognition** (what the person is doing) with physiological signals (how their body is responding), so the system can tell physical effort from stress.
- Test on data recorded during **everyday activities**, outside the lab.
- Explore **personalisation:** adapting the model to a new user with a few minutes of their own data.

---

## Reference

Schmidt, P., Reiss, A., Duerichen, R., Marberger, C. and Van Laerhoven, K. (2018). Introducing WESAD, a multimodal dataset for wearable stress and affect detection. *Proceedings of the 20th ACM International Conference on Multimodal Interaction (ICMI)*, 400–408.

## Author

Hakeem Adedeji Anibi, MSc Data Science, University of Naples Federico II. [GitHub](https://github.com/anibihakeem)
