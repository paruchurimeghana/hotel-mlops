"""Streamlit serving application for the Hotel Cancellation MLOps pipeline.

Features:
- Live cancellation-risk prediction with probability visualisation.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata and lineage inspector.
- Real-time data drift monitoring dashboard.

The app uses the SAME feature code (src/features.py) as the training pipeline.
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import MONTH_TO_NUM, RAW_FEATURE_COLUMNS, engineer_features
from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    load_reference_features,
    log_inference,
)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "model.pkl"
SELECTION_PATH = ROOT / "reports" / "model_selection.json"
METRICS_PATH = ROOT / "reports" / "metrics.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
REFERENCE_PATH = ROOT / REFERENCE_DATA_PATH

# Probability above which a booking is flagged "likely to cancel".
DECISION_THRESHOLD = 0.5

st.set_page_config(
    page_title="Hotel Cancellation MLOps Portal",
    page_icon="🏨",
    layout="wide",
)


@st.cache_resource
def load_champion_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return selection, metrics


@st.cache_data
def load_reference_raw():
    """Training bookings: source of form choices and sensible defaults."""
    if not REFERENCE_PATH.exists():
        return None
    return pd.read_csv(REFERENCE_PATH)


def top_choices(series: pd.Series, n: int = 25):
    return [str(v) for v in series.dropna().value_counts().head(n).index]


# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
model = load_champion_model()
selection, metrics = load_reports()

with st.sidebar:
    st.title("🏨 MLOps Platform")
    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Val Acc", f"{crit.get('validation_accuracy_pct', 0.0):.1f}%")
            st.metric("Latency", f"{crit.get('prediction_time_ms', 0.0):.2f} ms")
        with col_b:
            if metrics:
                st.metric("Test Acc", f"{metrics.get('accuracy', 0.0) * 100:.1f}%")
                st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.3f}")
            st.metric("Size", f"{crit.get('model_size_mb', 0.0):.3f} MB")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria rules."))
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    st.metric("Logged Inferences", len(load_inference_logs(ROOT / INFERENCE_LOG_PATH)))
    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "🏨 Cancellation Risk",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    st.header("Booking Cancellation Risk")
    st.write("Describe a booking to get the champion model's probability that it will be cancelled.")

    ref = load_reference_raw()
    if model is None or ref is None:
        st.error(
            f"Champion model or reference data missing (`{MODEL_PATH}`, `{REFERENCE_PATH}`). "
            "Please run `dvc repro` to train and select the champion model."
        )
        st.stop()

    months = list(MONTH_TO_NUM.keys())

    st.subheader("Stay")
    c1, c2, c3, c4 = st.columns(4)
    hotel = c1.selectbox("Hotel", sorted(ref["hotel"].unique()))
    arrival_month = c2.selectbox("Arrival month", months, index=6)
    lead_time = c3.number_input("Lead time (days)", 0, 750, 60, step=5)
    adr = c4.number_input("Average daily rate (€)", 0.0, 1000.0, 100.0, step=5.0)

    c1, c2, c3, c4 = st.columns(4)
    weekend_nights = c1.number_input("Weekend nights", 0, 20, 1)
    week_nights = c2.number_input("Week nights", 0, 40, 2)
    meal = c3.selectbox("Meal plan", sorted(ref["meal"].unique()))
    reserved_room = c4.selectbox("Reserved room type", sorted(ref["reserved_room_type"].unique()))

    st.subheader("Guests")
    c1, c2, c3, c4 = st.columns(4)
    adults = c1.number_input("Adults", 0, 10, 2)
    children = c2.number_input("Children", 0, 10, 0)
    babies = c3.number_input("Babies", 0, 5, 0)
    country = c4.selectbox("Country", top_choices(ref["country"]) + ["Other"])

    st.subheader("Booking channel & terms")
    c1, c2, c3, c4 = st.columns(4)
    market_segment = c1.selectbox("Market segment", sorted(ref["market_segment"].unique()))
    distribution_channel = c2.selectbox("Distribution channel", sorted(ref["distribution_channel"].unique()))
    deposit_type = c3.selectbox("Deposit type", sorted(ref["deposit_type"].unique()))
    customer_type = c4.selectbox("Customer type", sorted(ref["customer_type"].unique()))

    c1, c2, c3, c4 = st.columns(4)
    agent_choice = c1.selectbox("Booking agent", ["None"] + top_choices(ref["agent"].dropna().astype(int), 20))
    has_company = c2.checkbox("Booked via a company", value=False)
    days_waiting = c3.number_input("Days on waiting list", 0, 400, 0)
    booking_changes = c4.number_input("Booking changes", 0, 20, 0)

    c1, c2, c3, c4 = st.columns(4)
    repeated = c1.checkbox("Repeated guest", value=False)
    prev_cancel = c2.number_input("Previous cancellations", 0, 30, 0)
    prev_ok = c3.number_input("Previous stays not cancelled", 0, 80, 0)
    special_requests = c4.number_input("Special requests", 0, 5, 0)
    parking = st.number_input("Parking spaces required", 0, 8, 0)

    booking = pd.DataFrame([{
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_month": arrival_month,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights,
        "adults": adults,
        "children": float(children),
        "babies": babies,
        "meal": meal,
        "country": country,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": int(repeated),
        "previous_cancellations": prev_cancel,
        "previous_bookings_not_canceled": prev_ok,
        "reserved_room_type": reserved_room,
        "booking_changes": booking_changes,
        "deposit_type": deposit_type,
        "agent": np.nan if agent_choice == "None" else float(agent_choice),
        "company": 1.0 if has_company else np.nan,
        "days_in_waiting_list": days_waiting,
        "customer_type": customer_type,
        "adr": adr,
        "required_car_parking_spaces": parking,
        "total_of_special_requests": special_requests,
    }], columns=RAW_FEATURE_COLUMNS)

    if st.button("Predict cancellation risk", type="primary"):
        if (adults + children + babies) == 0 or (weekend_nights + week_nights) == 0:
            st.warning("A booking needs at least one guest and one night.")
        else:
            features = engineer_features(booking)
            p_cancel = float(model.predict_proba(features)[0, 1])
            label = "Canceled" if p_cancel >= DECISION_THRESHOLD else "Not canceled"

            log_inference(
                features, label,
                {"canceled": p_cancel, "not_canceled": 1 - p_cancel},
                log_path=ROOT / INFERENCE_LOG_PATH,
            )

            if p_cancel >= DECISION_THRESHOLD:
                st.error(f"### ⚠️ Likely to cancel — {p_cancel:.1%}")
            else:
                st.success(f"### ✅ Likely to stay — cancellation risk {p_cancel:.1%}")

            st.write("##### Prediction probabilities")
            proba_df = pd.DataFrame(
                {"Probability": [1 - p_cancel, p_cancel]},
                index=["Not canceled", "Canceled"],
            )
            st.bar_chart(proba_df)

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")
    st.write("All 6 candidate models were evaluated across 6 criteria to pick the production champion:")

    if COMPARISON_PATH.exists():
        st.dataframe(pd.read_csv(COMPARISON_PATH))
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

    if metrics:
        st.subheader("Champion test-set metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        m2.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        m3.metric("Precision (canceled)", f"{metrics['precision_canceled']:.3f}")
        m4.metric("Recall (canceled)", f"{metrics['recall_canceled']:.3f}")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference training data: "
        "**Kolmogorov-Smirnov** for numeric features, **chi-square** for categorical ones."
    )

    run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(ROOT / INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if (run_check or len(log_df) >= 5) and REFERENCE_PATH.exists():
            report = analyze_drift(load_reference_features(REFERENCE_PATH), log_df)

            status_color = "red" if report["dataset_drift_detected"] else "green"
            status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"
            st.markdown(f"#### Status: :{status_color}[{status_msg}]")
            st.write(
                f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                f"({report['drift_share_pct']}%)"
            )

            rows = []
            for feat, d in report["features"].items():
                rows.append({
                    "Feature": feat,
                    "Test": d["test"],
                    "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                    "p-value": round(d["p_value"], 4),
                    "Statistic": round(d["statistic"], 4),
                })
            st.dataframe(pd.DataFrame(rows))

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10))
    else:
        st.info("No production inferences logged yet. Head over to the 'Cancellation Risk' tab to submit predictions.")
