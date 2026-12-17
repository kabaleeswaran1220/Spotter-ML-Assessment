
import pandas as pd
import numpy as np

train = pd.read_csv("data/train-test.csv")
validation = pd.read_csv("data/validation.csv")

# Convert date columns
train["date"] = pd.to_datetime(train["date"])
validation["date"] = pd.to_datetime(validation["date"])

print("\n========== 1. INVALID WEIGHT ANALYSIS ==========")

print("Negative weights:", (train["weight"] < 0).sum())
print("Zero weights:", (train["weight"] == 0).sum())
print("Missing weights:", train["weight"].isnull().sum())

print("\nNegative weight records:")
print(train.loc[train["weight"] < 0,
                ["equipment", "weight", "distance", "posted_rate"]].head(15))

print("\nWeight statistics by equipment:")
print(train.groupby("equipment")["weight"].describe())

print("\n========== 2. MISSING VALUE ANALYSIS ==========")

print("Training missing values:")
print(train.isnull().sum())

print("\nValidation missing values:")
print(validation.isnull().sum())

print("\n========== 3. EQUIPMENT ANALYSIS ==========")

print(train["equipment"].value_counts())

print("\nAverage rate by equipment:")
print(train.groupby("equipment")["posted_rate"].agg(
    ["count", "mean", "median", "min", "max"]
))

print("\n========== 4. FREIGHT RATE ANALYSIS ==========")

train["rate_per_mile"] = train["posted_rate"] / train["distance"]

print(train[["posted_rate", "distance", "rate_per_mile"]].describe())

print("\nHighest 10 freight rates:")
print(train.nlargest(10, "posted_rate")[
    ["pickup", "delivery", "distance", "equipment",
     "weight", "posted_rate", "rate_per_mile"]
].to_string(index=False))

print("\n========== 5. DATE ANALYSIS ==========")

print("First date:", train["date"].min())
print("Last date:", train["date"].max())

print("\nRecords by month:")
print(train.groupby(train["date"].dt.to_period("M")).size())

print("\nAverage rate by month:")
print(train.groupby(train["date"].dt.to_period("M"))[
    "posted_rate"
].mean())

print("\n========== 6. NUMERIC CORRELATION ==========")

print(train.select_dtypes(include=np.number).corr().round(3))

print("\n========== 7. VALIDATION DATA CHECK ==========")

print("Validation shape:", validation.shape)
print("Validation missing values:")
print(validation.isnull().sum())

print("\nValidation equipment distribution:")
print(validation["equipment"].value_counts())

print("\n========== ANALYSIS COMPLETED ==========")
