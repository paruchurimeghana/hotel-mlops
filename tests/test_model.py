from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import RAW_FEATURE_COLUMNS, engineer_features

MODEL_PATH = Path("models/model.pkl")
VALID_CLASSES = {0, 1}


def make_booking(**overrides):
    row = {
        "hotel": "City Hotel", "lead_time": 45, "arrival_date_month": "August",
        "stays_in_weekend_nights": 1, "stays_in_week_nights": 3,
        "adults": 2, "children": 0.0, "babies": 0, "meal": "BB", "country": "PRT",
        "market_segment": "Online TA", "distribution_channel": "TA/TO",
        "is_repeated_guest": 0, "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0, "reserved_room_type": "A",
        "booking_changes": 0, "deposit_type": "No Deposit", "agent": 9.0,
        "company": np.nan, "days_in_waiting_list": 0, "customer_type": "Transient",
        "adr": 100.0, "required_car_parking_spaces": 0, "total_of_special_requests": 1,
    }
    row.update(overrides)
    return pd.DataFrame([row], columns=RAW_FEATURE_COLUMNS)


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """The champion is a Pipeline with Preprocessor and Model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "Preprocessor" in step_names, "Pipeline missing 'Preprocessor' stage"
    assert "Model" in step_names, "Pipeline missing 'Model' stage"


def test_single_row_inference(model):
    pred = model.predict(engineer_features(make_booking()))
    assert len(pred) == 1
    assert int(pred[0]) in VALID_CLASSES


def test_batch_inference_and_probabilities(model):
    batch = pd.concat([
        make_booking(),
        make_booking(deposit_type="Non Refund", lead_time=300),
        make_booking(hotel="Resort Hotel", customer_type="Group", adults=4),
    ], ignore_index=True)

    X = engineer_features(batch)
    preds = model.predict(X)
    assert len(preds) == 3
    assert set(int(p) for p in preds) <= VALID_CLASSES

    probas = model.predict_proba(X)
    assert probas.shape == (3, 2)
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)


def test_prediction_determinism(model):
    X = engineer_features(make_booking(lead_time=120))
    assert model.predict(X)[0] == model.predict(X)[0]
    assert np.allclose(model.predict_proba(X), model.predict_proba(X))


def test_unseen_categories_do_not_crash(model):
    """Rare/new country, agent and room codes must be tolerated at serving time."""
    X = engineer_features(make_booking(country="ZZZ", agent=99999.0, reserved_room_type="L"))
    assert model.predict_proba(X).shape == (1, 2)


def test_business_sanity_risky_booking_scores_higher(model):
    """Non-refundable, long-lead, no-request bookings must look riskier than
    short-lead repeat guests with special requests."""
    risky = make_booking(deposit_type="Non Refund", lead_time=300,
                         total_of_special_requests=0, market_segment="Groups")
    safe = make_booking(deposit_type="No Deposit", lead_time=5, is_repeated_guest=1,
                        previous_bookings_not_canceled=3, total_of_special_requests=2,
                        required_car_parking_spaces=1, market_segment="Direct",
                        distribution_channel="Direct")
    p_risky = model.predict_proba(engineer_features(risky))[0, 1]
    p_safe = model.predict_proba(engineer_features(safe))[0, 1]
    assert p_risky > p_safe
