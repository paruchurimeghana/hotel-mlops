from pathlib import Path

import pandas as pd
import yaml

from src.features import RAW_FEATURE_COLUMNS

RAW_PATH = Path("data/raw/hotel_bookings.csv")
OUTPUT_PATH = Path("data/ingested/hotel_bookings.csv")


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)
    target = params["target"]
    drop_columns = list(params["data"]["drop_columns"])

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. Put hotel_bookings.csv at this location."
        )

    data = pd.read_csv(RAW_PATH)
    if data.empty:
        raise ValueError("The input dataset is empty.")

    required = [target] + RAW_FEATURE_COLUMNS
    missing_columns = sorted(set(required) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Target must be a clean 0/1 label.
    if data[target].isna().any():
        raise ValueError(f"Target '{target}' contains missing values.")
    if not set(data[target].unique()) <= {0, 1}:
        raise ValueError(f"Target '{target}' must be binary (0/1).")

    # Remove exact duplicate bookings. This is measured on ALL original
    # columns (including dates) so only genuinely identical records go.
    before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(data)} exact duplicate rows.")

    # Keep only model-relevant columns; leakage columns are dropped here.
    data = data[required].copy()
    leaked = sorted(set(drop_columns) & set(data.columns))
    if leaked:
        raise ValueError(f"Leakage columns still present after selection: {leaked}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Cancellation rate: {data[target].mean():.3%}")
    print(f"Dropped columns: {drop_columns}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
