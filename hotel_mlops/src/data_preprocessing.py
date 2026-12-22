from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("data/ingested/hotel_bookings.csv")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")


def clean(data: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Drop impossible / extreme rows (rules come from params.yaml)."""
    before = len(data)

    if cfg.get("drop_zero_guest_rows", True):
        guests = (
            data["adults"].fillna(0) + data["children"].fillna(0) + data["babies"].fillna(0)
        )
        data = data[guests > 0]

    adr = data["adr"]
    data = data[(adr >= float(cfg["adr_min"])) & (adr <= float(cfg["adr_max"]))]

    removed = before - len(data)
    print(f"Cleaning removed {removed} rows (zero-guest or adr outside "
          f"[{cfg['adr_min']}, {cfg['adr_max']}]).")
    return data.reset_index(drop=True)


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)
    target = params["target"]

    data = pd.read_csv(INPUT_PATH)
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' is missing.")

    data = clean(data, params["data"]["cleaning"])

    X = data.drop(columns=[target])
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(params["test_size"]),
        random_state=int(params["random_state"]),
        stratify=y,
    )

    train = X_train.copy()
    train[target] = y_train
    test = X_test.copy()
    test[target] = y_test

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print(f"Training data: {train.shape} (cancel rate {y_train.mean():.3%})")
    print(f"Testing data: {test.shape} (cancel rate {y_test.mean():.3%})")
    print(f"Saved: {TRAIN_PATH} and {TEST_PATH}")


if __name__ == "__main__":
    main()
