from pathlib import Path

import pandas as pd
import pytest

from src.features import RAW_FEATURE_COLUMNS

RAW_DATA_PATH = Path("data/raw/hotel_bookings.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

TARGET = "is_canceled"
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date", "assigned_room_type"]
EXPECTED_RAW_ROWS = 119390
EXPECTED_DUPLICATES = 31994


def test_raw_dataset_exists_and_valid():
    """Raw dataset exists, has the expected columns, and a binary target."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == EXPECTED_RAW_ROWS, f"Expected {EXPECTED_RAW_ROWS} rows, got {len(df)}"
    for col in RAW_FEATURE_COLUMNS + [TARGET] + LEAKAGE_COLUMNS:
        assert col in df.columns, f"Missing column {col} in raw data"

    assert df[TARGET].isna().sum() == 0
    assert set(df[TARGET].unique()) == {0, 1}
    assert df.duplicated().sum() == EXPECTED_DUPLICATES


def test_leakage_columns_confirmed_in_raw_data():
    """reservation_status restates the target, which is why it must be dropped."""
    df = pd.read_csv(RAW_DATA_PATH)
    canceled_status = df["reservation_status"].isin(["Canceled", "No-Show"]).astype(int)
    assert (canceled_status == df[TARGET]).all()


def test_preprocessed_splits_exist_and_consistent():
    """Splits exist, contain no leakage columns and add up to the cleaned data."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # 119,390 raw - 31,994 exact duplicates = 87,396; cleaning removes a few more.
    total_rows = len(train_df) + len(test_df)
    assert total_rows <= EXPECTED_RAW_ROWS - EXPECTED_DUPLICATES
    assert total_rows > 0.99 * (EXPECTED_RAW_ROWS - EXPECTED_DUPLICATES)

    for df in (train_df, test_df):
        for col in RAW_FEATURE_COLUMNS + [TARGET]:
            assert col in df.columns
        for col in LEAKAGE_COLUMNS:
            assert col not in df.columns, f"Leakage column {col} present in split"

    # Cleaning rules hold in both splits.
    for df in (train_df, test_df):
        assert (df["adr"] >= 0).all() and (df["adr"] <= 1000).all()
        guests = df["adults"].fillna(0) + df["children"].fillna(0) + df["babies"].fillna(0)
        assert (guests > 0).all()


def test_splits_are_stratified():
    """Both splits keep (almost) the same cancellation rate."""
    train_rate = pd.read_csv(TRAIN_DATA_PATH)[TARGET].mean()
    test_rate = pd.read_csv(TEST_DATA_PATH)[TARGET].mean()
    assert abs(train_rate - test_rate) < 0.005
