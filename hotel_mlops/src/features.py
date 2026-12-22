"""Shared feature engineering for the hotel-cancellation project.

This module is used by BOTH the DVC pipeline (src/feature_engineering.py) and
the serving layer (app.py, src/monitor_drift.py). Using one implementation in
training and serving prevents train/serve skew.

Contract
--------
* Input : a DataFrame holding the RAW_FEATURE_COLUMNS (one row per booking).
* Output: a DataFrame holding FEATURE_COLUMNS = NUMERIC_FEATURES +
          CATEGORICAL_FEATURES. No scaling or encoding happens here; both live
          inside the sklearn Pipeline so cross-validation stays leakage-free.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "is_canceled"

MONTH_TO_NUM = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

# Raw booking columns the model needs. Everything else in the CSV is either
# target leakage (reservation_status*, assigned_room_type) or deliberately
# unused (arrival year/week/day) - see params.yaml -> data.drop_columns.
RAW_FEATURE_COLUMNS = [
    "hotel",
    "lead_time",
    "arrival_date_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "booking_changes",
    "deposit_type",
    "agent",
    "company",
    "days_in_waiting_list",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_month",
    "month_sin",
    "month_cos",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "total_nights",
    "adults",
    "children",
    "babies",
    "total_guests",
    "is_family",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "has_agent",
    "has_company",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "agent_id",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw booking rows into model features (stateless, row-wise)."""
    missing = sorted(set(RAW_FEATURE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing raw columns for feature engineering: {missing}")

    month_num = df["arrival_date_month"].map(MONTH_TO_NUM)
    if month_num.isna().any():
        bad = sorted(df.loc[month_num.isna(), "arrival_date_month"].astype(str).unique())
        raise ValueError(f"Unrecognised arrival_date_month values: {bad}")
    month_num = month_num.astype(int)

    children = pd.to_numeric(df["children"], errors="coerce").fillna(0)
    adults = pd.to_numeric(df["adults"], errors="coerce").fillna(0)
    babies = pd.to_numeric(df["babies"], errors="coerce").fillna(0)
    weekend = pd.to_numeric(df["stays_in_weekend_nights"], errors="coerce").fillna(0)
    week = pd.to_numeric(df["stays_in_week_nights"], errors="coerce").fillna(0)

    out = pd.DataFrame(index=df.index)
    out["lead_time"] = pd.to_numeric(df["lead_time"], errors="coerce").fillna(0)
    out["arrival_month"] = month_num
    out["month_sin"] = np.sin(2 * np.pi * month_num / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month_num / 12.0)
    out["stays_in_weekend_nights"] = weekend
    out["stays_in_week_nights"] = week
    out["total_nights"] = weekend + week
    out["adults"] = adults
    out["children"] = children
    out["babies"] = babies
    out["total_guests"] = adults + children + babies
    out["is_family"] = ((children + babies) > 0).astype(int)
    out["is_repeated_guest"] = pd.to_numeric(df["is_repeated_guest"], errors="coerce").fillna(0)
    out["previous_cancellations"] = pd.to_numeric(df["previous_cancellations"], errors="coerce").fillna(0)
    out["previous_bookings_not_canceled"] = pd.to_numeric(
        df["previous_bookings_not_canceled"], errors="coerce"
    ).fillna(0)
    out["booking_changes"] = pd.to_numeric(df["booking_changes"], errors="coerce").fillna(0)
    out["days_in_waiting_list"] = pd.to_numeric(df["days_in_waiting_list"], errors="coerce").fillna(0)
    out["adr"] = pd.to_numeric(df["adr"], errors="coerce").fillna(0)
    out["required_car_parking_spaces"] = pd.to_numeric(
        df["required_car_parking_spaces"], errors="coerce"
    ).fillna(0)
    out["total_of_special_requests"] = pd.to_numeric(
        df["total_of_special_requests"], errors="coerce"
    ).fillna(0)

    # agent / company are mostly-missing numeric IDs. company is ~94% missing,
    # so only its presence is kept; agent is kept as a categorical ID.
    agent = pd.to_numeric(df["agent"], errors="coerce")
    company = pd.to_numeric(df["company"], errors="coerce")
    out["has_agent"] = agent.notna().astype(int)
    out["has_company"] = company.notna().astype(int)
    out["agent_id"] = pd.Series(
        ["agent_none" if pd.isna(v) else f"agent_{int(v)}" for v in agent],
        index=df.index,
        dtype="object",
    )

    for col in ["hotel", "meal", "market_segment", "distribution_channel",
                "reserved_room_type", "deposit_type", "customer_type"]:
        out[col] = df[col].astype(str).astype("object")
    # NaN country -> explicit "Unknown" bucket.
    out["country"] = df["country"].fillna("Unknown").astype(str).astype("object")

    return out[FEATURE_COLUMNS]


def read_feature_csv(path) -> pd.DataFrame:
    """Read a CSV written from engineer_features() with the right dtypes.

    Category labels such as 'None'/'NA' must not be parsed as missing values.
    """
    dtypes = {c: "object" for c in CATEGORICAL_FEATURES}
    return pd.read_csv(Path(path), dtype=dtypes, keep_default_na=False)
