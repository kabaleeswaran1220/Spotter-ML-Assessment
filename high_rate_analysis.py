
import pandas as pd
import numpy as np

# Load data
df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])

# Chronological split
train = df[df["date"] < "2025-10-01"].copy()
valid = df[df["date"] >= "2025-10-01"].copy()

# Rate per mile
train["rate_per_mile"] = train["posted_rate"] / train["distance"]
valid["rate_per_mile"] = valid["posted_rate"] / valid["distance"]

# Thresholds based only on training data
thresholds = [
    train["posted_rate"].quantile(0.90),
    train["posted_rate"].quantile(0.95),
    train["posted_rate"].quantile(0.99)
]

print("\n========== HIGH RATE INVESTIGATION ==========")

for threshold in thresholds:
    print(f"\nThreshold: ${threshold:.2f}")

    print(
        "Training high-rate loads:",
        (train["posted_rate"] > threshold).sum()
    )

    print(
        "October high-rate loads:",
        (valid["posted_rate"] > threshold).sum()
    )

# Target statistics by month
print("\n========== MONTHLY HIGH RATE ANALYSIS ==========")

print(
    df.groupby(df["date"].dt.month)["posted_rate"]
    .agg(["count", "mean", "median", "max"])
)

# High rate loads by equipment
threshold = train["posted_rate"].quantile(0.95)

print("\n========== HIGH RATE BY EQUIPMENT ==========")

for name, data in [
    ("Training", train),
    ("October", valid)
]:
    print(f"\n{name}")

    high = data[data["posted_rate"] > threshold]

    print(
        high.groupby("equipment")["posted_rate"]
        .agg(["count", "mean", "median", "max"])
    )

# Compare important features
print("\n========== FEATURE COMPARISON ==========")

for name, data in [
    ("Training", train),
    ("October", valid)
]:
    high = data[data["posted_rate"] > threshold]
    normal = data[data["posted_rate"] <= threshold]

    print(f"\n{name}")

    for feature in [
        "distance",
        "weight",
        "market_index",
        "quote_signal",
        "rate_per_mile"
    ]:
        print(f"\n{feature}")

        print("High-rate mean:", round(high[feature].mean(), 3))
        print("Normal mean:", round(normal[feature].mean(), 3))

# Display top expensive loads
print("\n========== TOP 15 TRAINING LOADS ==========")

print(
    train.nlargest(15, "posted_rate")[
        ["load_id", "date", "equipment", "distance",
         "market_index", "quote_signal",
         "posted_rate", "rate_per_mile"]
    ].to_string(index=False)
)

print("\n========== TOP 15 OCTOBER LOADS ==========")

print(
    valid.nlargest(15, "posted_rate")[
        ["load_id", "date", "equipment", "distance",
         "market_index", "quote_signal",
         "posted_rate", "rate_per_mile"]
    ].to_string(index=False)
)

print("\nHIGH RATE ANALYSIS COMPLETED!")
