import numpy as np
import pandas as pd

from src.features import RAW_FEATURE_COLUMNS, engineer_features
from src.monitor_drift import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    analyze_drift,
    generate_alert_markdown,
    load_inference_logs,
    log_inference,
    send_drift_alert,
)


def make_frame(n, rng, shift=0.0, deposit="No Deposit"):
    data = {col: rng.normal(100 + shift, 10, n) for col in NUMERIC_FEATURES}
    data.update({
        "hotel": rng.choice(["City Hotel", "Resort Hotel"], n),
        "deposit_type": [deposit] * n,
        "market_segment": rng.choice(["Online TA", "Direct"], n),
        "customer_type": rng.choice(["Transient", "Group"], n),
    })
    return pd.DataFrame(data)


def test_log_inference_writes_record(tmp_path):
    test_log = tmp_path / "test_logs.csv"
    booking = pd.DataFrame([{
        "hotel": "City Hotel", "lead_time": 45, "arrival_date_month": "August",
        "stays_in_weekend_nights": 1, "stays_in_week_nights": 3, "adults": 2,
        "children": 0.0, "babies": 0, "meal": "BB", "country": "PRT",
        "market_segment": "Online TA", "distribution_channel": "TA/TO",
        "is_repeated_guest": 0, "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0, "reserved_room_type": "A",
        "booking_changes": 0, "deposit_type": "No Deposit", "agent": 9.0,
        "company": np.nan, "days_in_waiting_list": 0, "customer_type": "Transient",
        "adr": 100.0, "required_car_parking_spaces": 0, "total_of_special_requests": 1,
    }], columns=RAW_FEATURE_COLUMNS)

    log_inference(engineer_features(booking), "Canceled",
                  {"canceled": 0.9, "not_canceled": 0.1}, log_path=test_log)

    assert test_log.exists()
    logged = load_inference_logs(test_log)
    assert len(logged) == 1
    assert logged.iloc[0]["predicted_class"] == "Canceled"
    assert logged.iloc[0]["total_nights"] == 4
    assert logged.iloc[0]["deposit_type"] == "No Deposit"
    assert logged.iloc[0]["prob_canceled"] == 0.9


def test_analyze_drift_no_drift_when_identical():
    rng = np.random.RandomState(42)
    df = make_frame(200, rng)
    report = analyze_drift(df, df.copy())
    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["total_features"] == len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)


def test_analyze_drift_detects_distribution_shift():
    rng = np.random.RandomState(42)
    ref = make_frame(300, rng)
    cur = make_frame(300, rng, shift=60, deposit="Non Refund")
    cur["market_segment"] = "Groups"
    cur["hotel"] = "Resort Hotel"
    cur["customer_type"] = "Group"
    report = analyze_drift(ref, cur)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == report["total_features"] - 0 or report["drift_share_pct"] >= 50
    assert report["features"]["lead_time"]["test"] == "ks_2samp"
    assert report["features"]["market_segment"]["test"] == "chi2_contingency"
    assert report["features"]["market_segment"]["drift_detected"] is True


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    rng = np.random.RandomState(42)
    ref = make_frame(150, rng)
    cur = make_frame(150, rng, shift=80, deposit="Non Refund")
    alert_path = tmp_path / "test_alert.md"
    md_text = generate_alert_markdown(analyze_drift(ref, cur), output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "chi-square" in md_text


def test_send_drift_alert_graceful_without_webhook(monkeypatch):
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    report = {"dataset_drift_detected": True, "drifted_features": 6,
              "total_features": 12, "drift_share_pct": 50.0}
    assert send_drift_alert(report, webhook_url=None) is False
