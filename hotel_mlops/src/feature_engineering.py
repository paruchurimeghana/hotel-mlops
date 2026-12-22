from pathlib import Path

import pandas as pd
import yaml

from src.features import FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, engineer_features

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")


def transform_split(input_path, target):
    data = pd.read_csv(input_path)

    missing = sorted(set(RAW_FEATURE_COLUMNS + [target]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns in {input_path}: {missing}")

    # Stateless, row-wise feature construction (shared with the serving app).
    # Scaling and one-hot encoding are fitted inside the sklearn Pipeline so
    # cross-validation and the train/test split stay leakage-free.
    X = engineer_features(data)
    y = data[target].copy()
    return X, y


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        target = yaml.safe_load(file)["target"]

    X_train, y_train = transform_split(TRAIN_INPUT, target)
    X_test, y_test = transform_split(TEST_INPUT, target)

    X_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_frame(name=target).to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_frame(name=target).to_csv(Y_TEST_PATH, index=False)

    print("Feature engineering and target separation completed.")
    print(f"{len(FEATURE_COLUMNS)} model features")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Saved split files under: {X_TRAIN_PATH.parent}")


if __name__ == "__main__":
    main()
