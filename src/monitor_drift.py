"""Data drift monitoring module for production inference tracking.

Compares production inference logs against the baseline training data:
  * numeric features     -> two-sample Kolmogorov-Smirnov (KS) test
  * categorical features -> chi-square test on category counts
Generates structured JSON metrics, an HTML dashboard and a Markdown alert.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.features import RAW_FEATURE_COLUMNS, engineer_features

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
MODEL_PATH = Path("models/model.pkl")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

# Engineered features that are monitored (all exist in engineer_features()).
NUMERIC_FEATURES = [
    "lead_time",
    "adr",
    "total_nights",
    "total_guests",
    "previous_cancellations",
    "booking_changes",
    "total_of_special_requests",
    "days_in_waiting_list",
]
CATEGORICAL_FEATURES = ["hotel", "deposit_type", "market_segment", "customer_type"]
MONITORED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LOG_COLUMNS = (
    ["timestamp"]
    + MONITORED_FEATURES
    + ["predicted_class", "prob_canceled", "prob_not_canceled"]
)


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Robustly load production inference logs with schema enforcement."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path, keep_default_na=False, na_values=[""])
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip", keep_default_na=False, na_values=[""])
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df


def log_inference(
    features: pd.DataFrame,
    prediction,
    probabilities: dict = None,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append one inference payload (engineered features of one booking).

    `features` is the single-row output of engineer_features().
    `probabilities` maps {"canceled": p, "not_canceled": q}.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    probabilities = probabilities or {}

    row = {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    for col in NUMERIC_FEATURES:
        row[col] = float(features[col].iloc[0])
    for col in CATEGORICAL_FEATURES:
        row[col] = str(features[col].iloc[0])
    row["predicted_class"] = prediction
    row["prob_canceled"] = probabilities.get("canceled", np.nan)
    row["prob_not_canceled"] = probabilities.get("not_canceled", np.nan)

    df_row = pd.DataFrame([row], columns=LOG_COLUMNS)
    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def load_reference_features(reference_path: Path = REFERENCE_DATA_PATH) -> pd.DataFrame:
    """Reference distribution = engineered features of the training split."""
    raw = pd.read_csv(reference_path)
    return engineer_features(raw)


def generate_sample_inferences(
    n_samples: int = 200,
    drift: bool = False,
    reference_path: Path = REFERENCE_DATA_PATH,
    log_path: Path = INFERENCE_LOG_PATH,
    model_path: Path = MODEL_PATH,
):
    """Generate synthetic inference logs with the canonical schema.

    Normal traffic is a bootstrap sample of the training bookings. Drifted
    traffic shifts lead time, price, stay length and the booking mix. If a
    champion model exists it produces the predictions; otherwise random ones.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    raw = pd.read_csv(reference_path)
    sample = raw.sample(n=n_samples, replace=True, random_state=42).reset_index(drop=True)
    sample = sample[RAW_FEATURE_COLUMNS].copy()

    if drift:
        sample["lead_time"] = (sample["lead_time"] * 1.8 + 120).round().astype(int)
        sample["adr"] = (sample["adr"] * 1.5 + 40).round(2)
        sample["stays_in_week_nights"] = sample["stays_in_week_nights"] + 3
        sample["total_of_special_requests"] = 0
        sample["booking_changes"] = rng.poisson(2.5, n_samples)
        non_refund = rng.rand(n_samples) < 0.7
        sample.loc[non_refund, "deposit_type"] = "Non Refund"
        groups = rng.rand(n_samples) < 0.6
        sample.loc[groups, "market_segment"] = "Groups"
        sample.loc[groups, "customer_type"] = "Transient-Party"

    feats = engineer_features(sample)

    probs = None
    if model_path.exists():
        try:
            import joblib
            probs = joblib.load(model_path).predict_proba(feats)[:, 1]
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Note: could not score sample with champion ({exc}); using random scores.")
    if probs is None:
        probs = np.clip(rng.beta(2, 4, n_samples), 0, 1)

    timestamps = [
        (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(n_samples)
    ]
    out = feats[MONITORED_FEATURES].copy()
    out.insert(0, "timestamp", timestamps)
    out["predicted_class"] = np.where(probs >= 0.5, "Canceled", "Not canceled")
    out["prob_canceled"] = np.round(probs, 4)
    out["prob_not_canceled"] = np.round(1 - probs, 4)
    out = out[LOG_COLUMNS]

    out.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return out


# --------------------------------------------------------------------------
# Drift analysis
# --------------------------------------------------------------------------
def _numeric_test(ref_vals, cur_vals, p_value_threshold):
    ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
    return {
        "type": "numeric",
        "test": "ks_2samp",
        "drift_detected": bool(p_val < p_value_threshold),
        "p_value": float(p_val),
        "statistic": float(ks_stat),
        "threshold": p_value_threshold,
        "reference_mean": float(np.mean(ref_vals)),
        "reference_std": float(np.std(ref_vals)),
        "current_mean": float(np.mean(cur_vals)),
        "current_std": float(np.std(cur_vals)),
        "mean_shift": float(np.mean(cur_vals) - np.mean(ref_vals)),
    }


def _categorical_test(ref_vals, cur_vals, p_value_threshold):
    ref_counts = pd.Series(ref_vals).astype(str).value_counts()
    cur_counts = pd.Series(cur_vals).astype(str).value_counts()
    cats = sorted(set(ref_counts.index) | set(cur_counts.index))
    table = np.array([[ref_counts.get(c, 0) for c in cats],
                      [cur_counts.get(c, 0) for c in cats]])
    if len(cats) < 2:
        chi2, p_val = 0.0, 1.0
    else:
        chi2, p_val, _, _ = chi2_contingency(table)
    return {
        "type": "categorical",
        "test": "chi2_contingency",
        "drift_detected": bool(p_val < p_value_threshold),
        "p_value": float(p_val),
        "statistic": float(chi2),
        "threshold": p_value_threshold,
        "reference_top": str(ref_counts.index[0]),
        "reference_top_share": float(ref_counts.iloc[0] / ref_counts.sum()),
        "current_top": str(cur_counts.index[0]),
        "current_top_share": float(cur_counts.iloc[0] / cur_counts.sum()),
    }


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
    numeric_features=None,
    categorical_features=None,
) -> dict:
    """Per-feature drift tests; dataset drift if the share of drifted
    features reaches `dataset_drift_threshold`."""
    numeric_features = NUMERIC_FEATURES if numeric_features is None else numeric_features
    categorical_features = CATEGORICAL_FEATURES if categorical_features is None else categorical_features

    features_report = {}
    drifted_count = 0

    for col in list(numeric_features) + list(categorical_features):
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        if col in numeric_features:
            ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
            cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
            if len(ref_vals) == 0 or len(cur_vals) == 0:
                continue
            entry = _numeric_test(ref_vals, cur_vals, p_value_threshold)
        else:
            ref_vals = reference_df[col].dropna().values
            cur_vals = current_df[col].dropna().values
            if len(ref_vals) == 0 or len(cur_vals) == 0:
                continue
            entry = _categorical_test(ref_vals, cur_vals, p_value_threshold)

        drifted_count += int(entry["drift_detected"])
        features_report[col] = entry

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": drift_share >= dataset_drift_threshold,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def _describe(data: dict, which: str) -> str:
    if data["type"] == "numeric":
        key = "reference" if which == "ref" else "current"
        return f"{data[key + '_mean']:.2f} (±{data[key + '_std']:.2f})"
    key = "reference" if which == "ref" else "current"
    return f"{data[key + '_top']} ({data[key + '_top_share'] * 100:.0f}%)"


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone HTML dashboard for the drift analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = ""
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        cards_html += f"""
        <div style="border:1px solid #e2e8f0;border-radius:8px;padding:16px;margin-bottom:12px;background:white;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <strong style="font-size:16px;color:#1e293b;">{feat}
                  <span style="font-weight:normal;color:#64748b;font-size:12px;">({data['test']})</span></strong>
                <span style="background:{feat_color};color:white;padding:3px 10px;border-radius:12px;font-weight:bold;font-size:12px;">{feat_status}</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;font-size:13px;color:#64748b;">
                <div>p-value: <b style="color:#0f172a;">{data['p_value']:.4f}</b></div>
                <div>statistic: <b style="color:#0f172a;">{data['statistic']:.4f}</b></div>
                <div>Reference: <b style="color:#0f172a;">{_describe(data, 'ref')}</b></div>
                <div>Production: <b style="color:#0f172a;">{_describe(data, 'cur')}</b></div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Hotel Cancellation - Data Drift Monitoring</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; margin:0; padding:24px; color:#1e293b; }}
        .container {{ max-width: 900px; margin: 0 auto; }}
        .header {{ background:white; padding:24px; border-radius:12px; border:1px solid #e2e8f0; margin-bottom:24px; }}
        .badge {{ display:inline-block; padding:6px 14px; border-radius:16px; color:white; font-weight:bold; font-size:14px; background:{status_color}; }}
        .stats {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-top:16px; }}
        .stat-card {{ background:#f1f5f9; padding:12px; border-radius:8px; text-align:center; }}
        .stat-num {{ font-size:20px; font-weight:bold; color:#0f172a; }}
        .stat-label {{ font-size:12px; color:#64748b; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <h1 style="margin:0 0 6px 0;font-size:24px;">🏨 Production Data Drift Report</h1>
                    <div style="color:#64748b;font-size:13px;">Analyzed at: {report['timestamp']}</div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card"><div class="stat-num">{report['reference_samples']}</div><div class="stat-label">Reference Samples</div></div>
                <div class="stat-card"><div class="stat-num">{report['current_samples']}</div><div class="stat-label">Production Logs</div></div>
                <div class="stat-card"><div class="stat-num">{report['drifted_features']} / {report['total_features']}</div><div class="stat-label">Drifted Features</div></div>
                <div class="stat-card"><div class="stat-num">{report['drift_share_pct']}%</div><div class="stat-label">Drift Share</div></div>
            </div>
        </div>
        <h2 style="font-size:18px;margin-bottom:12px;">Feature Drift Tests (KS for numeric, chi-square for categorical)</h2>
        {cards_html}
    </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Markdown incident report for GitHub Issues, Slack, or the step summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "⚠️ **DRIFT**" if data["drift_detected"] else "✅ OK"
        rows.append(
            f"| `{feat}` | {data['test']} | {status} | `{data['p_value']:.4f}` | "
            f"`{data['statistic']:.4f}` | `{_describe(data, 'ref')}` | `{_describe(data, 'cur')}` |"
        )
    table_content = "\n".join(rows)

    action_text = (
        "⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. "
        "Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation."
        if report["dataset_drift_detected"]
        else "✅ **No Action Needed:** Production traffic matches the reference baseline distribution within statistical tolerance."
    )

    md = f"""# {drift_header}

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### 🔬 Statistical Drift Tests (Kolmogorov-Smirnov / chi-square)
| Feature | Test | Status | p-value | Statistic | Reference | Production |
|---|---|---|---|---|---|---|
{table_content}

---
### ⚙️ Action & Continuous Training Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send a webhook alert to Slack/Discord/Teams if configured and drift detected."""
    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            f"🚨 *[MLOps Alert] Hotel cancellation model: production data drift detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/{report['total_features']} ({report['drift_share_pct']}%)\n"
            f"• Action: Triggering automated continuous retraining pipeline (`dvc repro`)."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"Warning: Failed to deliver alert to webhook: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL for alerts.")
    args = parser.parse_args()

    if not args.reference.exists():
        print(f"Error: Reference training data not found at {args.reference}. Run dvc repro first.")
        sys.exit(1)
    ref_df = load_reference_features(args.reference)

    logs_df = load_inference_logs(args.logs)
    if args.generate_sample_data or args.simulate_drift:
        logs_df = generate_sample_inferences(
            drift=args.simulate_drift, reference_path=args.reference, log_path=args.logs
        )
    elif len(logs_df) < 5:
        print(f"Inference log file {args.logs} is empty or has < 5 entries. Auto-generating sample traffic...")
        logs_df = generate_sample_inferences(
            drift=False, reference_path=args.reference, log_path=args.logs
        )

    report = analyze_drift(ref_df, logs_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED ⚠️' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY ✅'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:26s}: [{flag}] {data['test']:16s} p={data['p_value']:.4f}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()
