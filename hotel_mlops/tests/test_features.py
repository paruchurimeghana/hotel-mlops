import numpy as np
import pandas as pd
import pytest

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RAW_FEATURE_COLUMNS,
    engineer_features,
)


def make_booking(**overrides):
    row = {
        "hotel": "City Hotel", "lead_time": 45, "arrival_date_month": "August",
        "stays_in_weekend_nights": 1, "stays_in_week_nights": 3,
        "adults": 2, "children": 1.0, "babies": 0, "meal": "BB", "country": "PRT",
        "market_segment": "Online TA", "distribution_channel": "TA/TO",
        "is_repeated_guest": 0, "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0, "reserved_room_type": "A",
        "booking_changes": 0, "deposit_type": "No Deposit", "agent": 9.0,
        "company": np.nan, "days_in_waiting_list": 0, "customer_type": "Transient",
        "adr": 100.0, "required_car_parking_spaces": 0, "total_of_special_requests": 1,
    }
    row.update(overrides)
    return pd.DataFrame([row], columns=RAW_FEATURE_COLUMNS)


def test_feature_columns_and_derived_values():
    out = engineer_features(make_booking())
    assert list(out.columns) == FEATURE_COLUMNS
    assert out.loc[0, "total_nights"] == 4
    assert out.loc[0, "total_guests"] == 3
    assert out.loc[0, "is_family"] == 1
    assert out.loc[0, "arrival_month"] == 8
    assert out.loc[0, "has_agent"] == 1 and out.loc[0, "has_company"] == 0
    assert out.loc[0, "agent_id"] == "agent_9"


def test_missing_values_are_handled():
    out = engineer_features(make_booking(agent=np.nan, country=np.nan, children=np.nan))
    assert out.loc[0, "agent_id"] == "agent_none"
    assert out.loc[0, "country"] == "Unknown"
    assert out.loc[0, "children"] == 0
    assert not out[NUMERIC_FEATURES].isna().any().any()


def test_categoricals_are_strings():
    out = engineer_features(make_booking())
    for col in CATEGORICAL_FEATURES:
        assert isinstance(out.loc[0, col], str)


def test_bad_month_and_missing_column_raise():
    with pytest.raises(ValueError):
        engineer_features(make_booking(arrival_date_month="Smarch"))
    with pytest.raises(ValueError):
        engineer_features(make_booking().drop(columns=["adr"]))
