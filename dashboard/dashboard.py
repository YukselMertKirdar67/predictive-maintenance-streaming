"""
Live dashboard (Streamlit).

Reads the Parquet files that Spark writes and refreshes every few seconds.
Run:  streamlit run dashboard.py   ->  http://localhost:8501
"""
import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "../output")
PRED_PATH = os.path.join(OUTPUT_DIR, "predictions")
METRICS_PATH = os.path.join(OUTPUT_DIR, "metrics.json")
WARN_PROB = 0.30          # probability above this = "watch", prediction 1 = "alert"

MACHINE_COLORS = {"M1": "#2a78d6", "M2": "#e8833a", "M3": "#2f9e6e",
                  "M4": "#8a5cd1", "M5": "#d1495b"}

st.set_page_config(page_title="Predictive Maintenance Monitor", page_icon="⚙️",
                   layout="wide")


def load_predictions():
    try:
        df = pd.read_parquet(PRED_PATH)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    for c in ("event_time", "processed_at"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df.sort_values("event_time")


def load_metrics():
    try:
        with open(METRICS_PATH) as f:
            return json.load(f)
    except Exception:
        return None


st.title("⚙️ Predictive Maintenance Monitor")
st.caption("Kafka → Spark Structured Streaming → MLlib → live machine failure alerts")

with st.sidebar:
    st.header("Settings")
    window_min = st.slider("Time window (minutes)", 1, 60, 10)
    sensor = st.selectbox("Sensor to plot",
                          ["torque_nm", "rpm", "tool_wear_min", "temp_diff_k",
                           "power_w", "process_temp_k", "air_temp_k"])
    machines = st.multiselect("Machines", list(MACHINE_COLORS), default=list(MACHINE_COLORS))


@st.fragment(run_every="5s")
def live_panel():
    df = load_predictions()
    if df.empty:
        st.info("Waiting for the first predictions from Spark ...")
        return

    now = df["event_time"].max()
    win = df[(df["event_time"] >= now - pd.Timedelta(minutes=window_min))
             & df["machine_id"].isin(machines)]
    last_min = df[df["event_time"] >= now - pd.Timedelta(minutes=1)]

    # ---- KPI row -------------------------------------------------------------
    tp = int(((df.prediction == 1) & (df.label == 1)).sum())
    fp = int(((df.prediction == 1) & (df.label == 0)).sum())
    fn = int(((df.prediction == 0) & (df.label == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    delay = (win["processed_at"] - win["event_time"]).dt.total_seconds().median()

    k = st.columns(6)
    k[0].metric("Events processed", f"{len(df):,}")
    k[1].metric("Events / min", len(last_min))
    k[2].metric(f"Alerts ({window_min} min)", int(win.prediction.sum()))
    k[3].metric("Alert rate", f"{win.prediction.mean():.1%}" if len(win) else "–")
    k[4].metric("Live precision / recall", f"{precision:.0%} / {recall:.0%}")
    k[5].metric("Median delay", f"{delay:.1f} s" if pd.notna(delay) else "–")

    # ---- machine status cards -----------------------------------------------
    st.subheader("Machine status")
    cols = st.columns(len(machines) or 1)
    latest = df.groupby("machine_id").tail(1).set_index("machine_id")
    for col, m in zip(cols, machines):
        if m not in latest.index:
            col.write(f"**{m}** – no data")
            continue
        r = latest.loc[m]
        if r.prediction == 1:
            status = "🔴 FAILURE RISK"
        elif r.failure_probability >= WARN_PROB:
            status = "🟠 WATCH"
        else:
            status = "🟢 OK"
        with col.container(border=True):
            st.markdown(f"**{m}** · type {r.type}  \n{status}")
            st.caption(f"p(failure) = {r.failure_probability:.2f}  \n"
                       f"{r.rpm:.0f} rpm · {r.torque_nm:.1f} Nm · wear {r.tool_wear_min:.0f} min")

    # ---- charts --------------------------------------------------------------
    left, right = st.columns(2)
    per_min = (win.set_index("event_time")
               .resample("30s")
               .agg(events=("udi", "count"), alerts=("prediction", "sum"))
               .reset_index())
    fig = px.bar(per_min, x="event_time", y=["events", "alerts"], barmode="group",
                 color_discrete_sequence=["#9db4c7", "#d1495b"],
                 title="Events and alerts per 30 s")
    fig.update_layout(height=320, legend_title=None, xaxis_title=None, yaxis_title=None,
                      margin=dict(l=10, r=10, t=40, b=10))
    left.plotly_chart(fig, width="stretch")

    fig = px.line(win, x="event_time", y="failure_probability", color="machine_id",
                  color_discrete_map=MACHINE_COLORS, title="Failure probability per machine")
    fig.add_hline(y=0.5, line_dash="dot", line_color="#d1495b")
    fig.update_layout(height=320, legend_title=None, xaxis_title=None, yaxis_title=None,
                      yaxis_range=[0, 1], margin=dict(l=10, r=10, t=40, b=10))
    right.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    fig = px.line(win, x="event_time", y=sensor, color="machine_id",
                  color_discrete_map=MACHINE_COLORS, title=f"Sensor: {sensor}")
    fig.update_layout(height=320, legend_title=None, xaxis_title=None, yaxis_title=None,
                      margin=dict(l=10, r=10, t=40, b=10))
    left.plotly_chart(fig, width="stretch")

    alerts = df[df.prediction == 1]
    by_type = (alerts.assign(outcome=alerts.label.map({1: "real failure", 0: "false alarm"}))
               .groupby(["failure_type", "outcome"]).size().reset_index(name="count"))
    fig = px.bar(by_type, x="failure_type", y="count", color="outcome",
                 color_discrete_map={"real failure": "#d1495b", "false alarm": "#c9c9c9"},
                 title="Alerts by true failure type (all time)")
    fig.update_layout(height=320, legend_title=None, xaxis_title=None, yaxis_title=None,
                      margin=dict(l=10, r=10, t=40, b=10))
    right.plotly_chart(fig, width="stretch")

    # ---- latest alerts table -------------------------------------------------
    st.subheader("Latest alerts")
    show = alerts.tail(15).iloc[::-1][
        ["event_time", "machine_id", "type", "rpm", "torque_nm", "tool_wear_min",
         "temp_diff_k", "failure_probability", "label", "failure_type"]]
    show = show.assign(event_time=show.event_time.dt.strftime("%H:%M:%S"))
    st.dataframe(show, hide_index=True, width="stretch")


live_panel()

# ---- offline model results (static) ----------------------------------------------
metrics = load_metrics()
if metrics:
    with st.expander("Offline model evaluation (held-out test set)"):
        rows = [{"model": k, **{m: v for m, v in d.items() if m != "confusion_matrix"}}
                for k, d in metrics["models"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.write(f"Selected model: **{metrics['best_model']}** · "
                 f"train rows {metrics['train_rows']:,} · test rows {metrics['test_rows']:,}")
        imp = metrics.get("feature_importances") or {}
        if imp:
            fi = pd.DataFrame({"feature": list(imp), "importance": list(imp.values())})
            fig = px.bar(fi.iloc[::-1], x="importance", y="feature", orientation="h",
                         title="Feature importance", color_discrete_sequence=["#2a78d6"])
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")
