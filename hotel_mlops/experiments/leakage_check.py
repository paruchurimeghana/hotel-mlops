"""Exploratory check that motivated the column drops in params.yaml.

Run from the project root:  python experiments/leakage_check.py
"""
import pandas as pd

df = pd.read_csv("data/raw/hotel_bookings.csv")

print("reservation_status vs is_canceled (perfect separation = leakage):")
print(pd.crosstab(df["reservation_status"], df["is_canceled"]))

print("\nExact duplicate rows:", df.duplicated().sum(), "of", len(df))
print("Cancellation rate (raw):  ", round(df["is_canceled"].mean(), 4))
print("Cancellation rate (dedup):", round(df.drop_duplicates()["is_canceled"].mean(), 4))
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
