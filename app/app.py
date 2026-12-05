"""Streamlit dashboard: wrist-based stress detection on WESAD, tested on unseen people.

The files in app/data/ are written by section 9 of wesad_stress_detection.ipynb.
Run locally:  streamlit run app/app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

DATA = Path(__file__).parent / "data"
CONDITIONS = {1: ("Baseline (calm)", "#257de0"), 2: ("Stress task", "#f47230"), 3: ("Amusement", "#00b894")}
SIGNAL = "#8c8c8c"     # neutral grey, readable in light and dark mode
PRED = "#f47230"
THRESH = "#8c8c8c"

st.set_page_config(page_title="Wearable stress detection", layout="wide")


@st.cache_data
def load():
    pred = pd.read_csv(DATA / "predictions.csv")
    pred["mid_min"] = (pred["start_s"] + 30) / 60
    sig = pd.read_csv(DATA / "signals.csv.gz")
    res = json.loads((DATA / "results.json").read_text())
    return pred, sig, res


# ------------------------------------------------------------------ chart helpers

def segments(labels: np.ndarray, t: np.ndarray):
    """Contiguous runs of one condition, as (start_min, end_min, label)."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if labels[start] in CONDITIONS:
                out.append((t[start] / 60, t[i - 1] / 60, int(labels[start])))
            start = i
    return out


def with_gaps(df, x="mid_min", gap=0.5):
    """Insert empty rows where windows are missing, so lines do not bridge unlabelled phases."""
    df = df.sort_values(x)
    breaks = df[x].diff() > gap
    if not breaks.any():
        return df
    blanks = df[breaks].copy()
    blanks[x] = blanks[x] - 0.01
    blanks[[c for c in blanks.columns if c != x]] = np.nan
    return pd.concat([df, blanks]).sort_values(x)


def shade(fig, segs, rows=None):
    """Background bands for the true condition."""
    for a, b, lab in segs:
        for r in (rows or [None]):
            kw = dict(row=r, col=1) if r else {}
            fig.add_vrect(x0=a, x1=b, fillcolor=CONDITIONS[lab][1], opacity=0.15, line_width=0, **kw)


def band_legend(fig, **kw):
    """Legend entries for the shaded bands (bands themselves have no legend)."""
    for name, colour in CONDITIONS.values():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"True condition: {name.lower()}",
                                 marker=dict(symbol="square", size=12, color=colour, opacity=0.5),
                                 hoverinfo="skip"), **kw)


def table(df):
    """Show scores with three decimals."""
    st.dataframe(df.style.format("{:.3f}"), width="stretch")


def style(fig, height, title=None, legend=True, legend_below=False):
    """Layout shared by all charts. Colours and fonts follow Streamlit's light or dark theme."""
    where = dict(yanchor="top", y=-0.08) if legend_below else dict(yanchor="bottom", y=1.02)
    fig.update_layout(height=height, hovermode="x unified", showlegend=legend,
                      margin=dict(l=10, r=10, t=70 if title else 30, b=90 if legend_below else 10),
                      legend=dict(orientation="h", x=0, title_text="", **where))
    if title:
        fig.update_layout(title=dict(text=title, x=0, y=0.98, yanchor="top", font=dict(size=16)))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(zeroline=False)
    return fig


# ------------------------------------------------------------------ data

pred, sig, res = load()
best = res["best_model"]
people = sorted(pred["subject"].unique(), key=lambda s: int(s[1:]))
sensor_sets = pd.DataFrame(res["sensor_sets"])
validation = pd.DataFrame(res["validation"]).set_index("model")

st.title("Can a wrist device recognise stress in someone it has never seen?")
st.caption(f"WESAD dataset: {res['n_people']} people (S2 to S17) wearing wrist and chest sensors during calm, stress "
           "and amusement conditions. Every prediction shown here comes from a model trained without that person.")

tab_overview, tab_person, tab_replay, tab_exp, tab_about = st.tabs(
    ["Overview", "Person explorer", "Live replay", "Experiments", "About"])

# ------------------------------------------------------------------ overview
with tab_overview:
    binary = sensor_sets[sensor_sets.task == "binary"]
    wrist = binary[(binary.sensors == "wrist") & (binary.model == best)].iloc[0]
    chest = binary[binary.sensors == "chest"].sort_values("macro_f1").iloc[-1]
    random_split = validation.loc[best, "Random split (people mixed)"]

    st.markdown("**Headline scores** (macro-F1, stress vs non-stress; 1.00 = perfect)")
    c = st.columns(4)
    c[0].metric("Wrist device, unseen people", f"{wrist.macro_f1:.2f}", help=f"{best} on wrist features")
    c[1].metric("Chest strap, unseen people", f"{chest.macro_f1:.2f}", help=f"Best chest model: {chest.model}")
    if "cnn" in res:
        c[2].metric("1D CNN on raw wrist signals", f"{res['cnn']['macro_f1']:.2f}",
                    delta=f"{res['cnn']['macro_f1'] - wrist.macro_f1:+.2f} vs features")
    else:
        c[2].metric("Wrist, three classes", f"{res['three_class_macro_f1']:.2f}")
    c[3].metric("Same model, random split", f"{random_split:.2f}",
                help="A random split mixes the same people into training and test, which inflates the score")

    imp = pd.Series(res["sensor_importance"]).sort_values(ascending=False)
    pp = pd.Series(res["per_person"])
    st.markdown(
        f"""
**Key findings**
- A **wrist device** detects stress in people it has never seen with macro-F1 **{wrist.macro_f1:.2f}**,
  close to a **chest strap** ({chest.macro_f1:.2f}).
- A random split scores **{random_split:.2f}**: mixing the same people into training and test overstates performance.
- Most of the signal comes from **{imp.index[0]}** and **{imp.index[1]}**.
- Performance varies between people: from **{pp.min():.2f}** ({pp.idxmin()}) to **{pp.max():.2f}**.
"""
        + (f"- Hand-crafted features: **{wrist.macro_f1:.2f}**, 1D CNN on raw signals: **{res['cnn']['macro_f1']:.2f}**, "
           f"with data from only {res['n_people']} people.\n" if "cnn" in res else "")
    )

    order = pp.sort_values().index
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(order), y=pp[order], name=f"Hand-crafted features ({best})",
                         marker_color=CONDITIONS[1][1], hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    if "cnn" in res:
        cp = pd.Series(res["cnn"]["per_person"])
        fig.add_trace(go.Bar(x=list(order), y=cp.reindex(order), name="1D CNN on raw signals",
                             marker_color=CONDITIONS[2][1], hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="Participant (each one held out from training)")
    fig.update_yaxes(range=[0, 1.05], title_text="Macro-F1 (1 = perfect)")
    fig = style(fig, 400, title="How well stress was detected for each person")
    fig.update_layout(barmode="group", hovermode="closest")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ person explorer
with tab_person:
    left, right = st.columns([1, 3])
    with left:
        person = st.selectbox("Participant (held out from training)", people, key="explorer")
        if person in res["per_person"]:
            st.metric("Macro-F1 for this person", f"{res['per_person'][person]:.2f}")
        threshold = st.slider("Alert threshold", 0.1, 0.9, 0.5, 0.05,
                              help="An alert is raised when the predicted probability of stress is above this value")
        p = pred[pred["subject"] == person]
        hit = ((p["p_stress"] >= threshold) == (p["label"] == 2)).mean()
        st.metric("Minutes classified correctly", f"{hit:.0%}")
        st.caption("**How to read it:** the coloured bands show what the person was really doing. "
                   "A good model keeps the orange line high inside the stress band and low elsewhere.")

    s = sig[sig["subject"] == person]
    segs = segments(s["label"].to_numpy(), s["t_s"].to_numpy())
    pg = with_gaps(p[["mid_min", "w_bvp_hr_mean", "p_stress"]])
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Skin conductance (sweat response)", "Heart rate",
                                        "Model output: predicted probability of stress"))
    fig.add_trace(go.Scatter(x=s["t_s"] / 60, y=s["eda"], line=dict(color=SIGNAL, width=1.5),
                             name="Skin conductance", showlegend=False,
                             hovertemplate="%{y:.2f} µS<extra>Skin conductance</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=pg["mid_min"], y=pg["w_bvp_hr_mean"], line=dict(color=SIGNAL, width=1.5),
                             name="Heart rate", showlegend=False,
                             hovertemplate="%{y:.0f} bpm<extra>Heart rate</extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=pg["mid_min"], y=pg["p_stress"], line=dict(color=PRED, width=2.5),
                             name="Predicted probability of stress",
                             hovertemplate="%{y:.0%}<extra>P(stress)</extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(x=[0, s["t_s"].max() / 60], y=[threshold, threshold], mode="lines",
                             line=dict(color=THRESH, dash="dash", width=1.5), name=f"Alert threshold ({threshold:.2f})",
                             hoverinfo="skip"), row=3, col=1)
    band_legend(fig, row=1, col=1)
    shade(fig, segs, rows=(1, 2, 3))
    fig.update_yaxes(title_text="µS", row=1, col=1)
    fig.update_yaxes(title_text="beats / min", row=2, col=1)
    fig.update_yaxes(title_text="probability", range=[0, 1.02], row=3, col=1)
    fig.update_xaxes(title_text="Minutes into the session", row=3, col=1)
    with right:
        st.plotly_chart(style(fig, 760, title=f"{person}: body signals and the model's stress prediction",
                              legend_below=True), width="stretch")

# ------------------------------------------------------------------ live replay
with tab_replay:
    st.markdown("Replay a held-out person's session minute by minute, as if they were wearing the watch. "
                "Use **Play**, **Pause** and **Stop** under the chart, or drag the slider to jump to any minute.")
    a, b = st.columns(2)
    person_r = a.selectbox("Participant", people, index=len(people) - 1, key="replay")
    speed = b.select_slider("Speed (minutes of data per second)", options=[5, 10, 20, 40], value=20)

    p = pred[pred["subject"] == person_r].sort_values("mid_min").reset_index(drop=True)
    sr = sig[sig["subject"] == person_r]
    segs_r = segments(sr["label"].to_numpy(), sr["t_s"].to_numpy())
    t_max = sr["t_s"].max() / 60

    def title(k):
        row = p.iloc[k]
        alert = "STRESS ALERT" if row["p_stress"] >= 0.5 else "calm"
        return (f"Live replay: {person_r}<br><sup>Minute {row['mid_min']:.0f}  |  predicted P(stress) "
                f"{row['p_stress']:.0%}  |  device says: <b>{alert}</b>  |  really: {row['label_name']}</sup>")

    def line_upto(k):
        seen = with_gaps(p.iloc[: k + 1][["mid_min", "p_stress"]])
        return go.Scatter(x=seen["mid_min"], y=seen["p_stress"], line=dict(color=PRED, width=2.5),
                          name="Predicted probability of stress")

    # The animation runs in the browser, so the chart updates smoothly instead of being redrawn each step.
    frames = [go.Frame(data=[line_upto(k)], traces=[0], name=str(k), layout=go.Layout(title_text=title(k)))
              for k in range(len(p))]
    fig = go.Figure(data=[line_upto(0)], frames=frames)
    fig.add_trace(go.Scatter(x=[0, t_max], y=[0.5, 0.5], mode="lines", line=dict(color=THRESH, dash="dash", width=1.5),
                             name="Alert threshold (0.50)", hoverinfo="skip"))
    band_legend(fig)
    shade(fig, segs_r)
    fig.update_yaxes(range=[0, 1.02], title_text="Predicted probability of stress")
    fig.update_xaxes(range=[0, t_max], title_text="Minutes into the session")
    ms = int(1000 / speed)
    play = dict(frame=dict(duration=ms, redraw=True), fromcurrent=True, transition=dict(duration=0))
    jump = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    fig = style(fig, 520, title=title(0))
    fig.update_layout(
        hovermode=False, margin=dict(l=10, r=10, t=90, b=110),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.22, xanchor="left", yanchor="top",
                          showactive=False, pad=dict(r=6, t=6),
                          buttons=[dict(label="▶ Play", method="animate", args=[None, play]),
                                   dict(label="❚❚ Pause", method="animate", args=[[None], jump]),
                                   dict(label="■ Stop", method="animate", args=[["0"], jump])])],
        sliders=[dict(x=0.25, y=-0.2, len=0.75, currentvalue=dict(visible=False), pad=dict(t=6),
                      steps=[dict(method="animate", label="", args=[[str(k)], jump]) for k in range(len(p))])])
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ experiments
with tab_exp:
    st.subheader("Wrist device vs chest strap")
    task = st.radio("Task", ["binary", "three_class"], horizontal=True,
                    format_func=lambda t: {"binary": "Stress vs non-stress",
                                           "three_class": "Baseline vs stress vs amusement"}[t])
    scores = sensor_sets[sensor_sets.task == task].pivot(index="model", columns="sensors", values="macro_f1")
    scores = scores[[c for c in ("wrist", "chest", "wrist + chest") if c in scores]]
    scores.columns = [f"{c} sensors" for c in scores.columns]
    st.caption("Macro-F1 on unseen people (1.00 = perfect)")
    table(scores.rename_axis("Model"))

    st.subheader("Unseen people vs a random split")
    st.caption("Stress vs non-stress, wrist sensors, macro-F1. The random split mixes the same people into "
               "training and test, so its score is too optimistic.")
    table(validation.rename_axis("Model"))

    abl = pd.DataFrame(res["ablation"]).sort_values("macro_f1")
    colours = [CONDITIONS[3][1] if v.startswith("all wrist") else CONDITIONS[1][1] if v.startswith("only")
               else CONDITIONS[2][1] for v in abl["variant"]]
    fig = go.Figure(go.Bar(x=abl["macro_f1"], y=abl["variant"], orientation="h", marker_color=colours,
                           texttemplate="%{x:.2f}", textposition="outside", showlegend=False,
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    for name, colour in (("One sensor only", CONDITIONS[1][1]), ("All but one sensor", CONDITIONS[2][1]),
                         ("All wrist sensors", CONDITIONS[3][1])):
        fig.add_trace(go.Bar(x=[None], y=[None], name=name, marker_color=colour))
    fig.update_xaxes(range=[0, 1.1], title_text="Macro-F1 on unseen people, stress vs non-stress (1 = perfect)")
    fig.update_yaxes(title_text="Wrist sensors used")
    fig = style(fig, 440, title=f"Which wrist sensors are needed? ({best})")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Per-person normalisation")
    st.caption("Macro-F1 on unseen people. 'Per person, no labels' compares each person with all of their own "
               "data; 'per person, calm baseline' uses a few minutes of known calm data from each person.")
    table(pd.DataFrame(res["normalisation"]).set_index("normalisation").rename_axis("Normalisation"))

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown(
        """
**Method.** 60-second windows, one every 5 seconds. Wrist features: heart rate and heart rate variability from the
pulse signal, skin conductance level and responses, temperature and motion. Each person's features are normalised
against their own data. Models are tested with leave-one-subject-out validation: trained on all but one person,
tested on the person left out, repeated for everyone.

**Limitations.** WESAD is a laboratory study: psychological stress (public speaking and mental arithmetic) in mostly
seated participants. In daily life, physical activity also raises heart rate and sweating, so a model trained here
could confuse exercise or physical work with stress. Only 15 people took part.

**Next step.** Combine activity recognition (what the person is doing) with physiological signals (how their body is
responding), and test on data recorded during everyday activities.

**Data.** Schmidt, P., Reiss, A., Duerichen, R., Marberger, C. and Van Laerhoven, K. (2018). Introducing WESAD, a
multimodal dataset for wearable stress and affect detection. ICMI 2018.
"""
    )
