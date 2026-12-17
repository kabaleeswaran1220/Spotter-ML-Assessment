
import pandas as pd

# Load dataset
train = pd.read_csv("data/train-test.csv")

# Convert date
train["date"] = pd.to_datetime(
    train["date"], errors="raise"
)

# Chronological split
training_data = train[
    train["date"] < "2025-10-01"
].copy()

validation_data = train[
    train["date"] >= "2025-10-01"
].copy()

# Verify split
assert len(training_data) + len(validation_data) == len(train)

assert training_data["date"].max() < validation_data["date"].min()

assert training_data["posted_rate"].notna().all()
assert validation_data["posted_rate"].notna().all()

# Save split datasets
training_data.to_csv(
    "data/training_split.csv", index=False
)

validation_data.to_csv(
    "data/october_validation_split.csv", index=False
)

# Display results
print("\n========== CHRONOLOGICAL SPLIT ==========")

print("\nTraining data:")
print("Shape:", training_data.shape)
print("Start:", training_data["date"].min())
print("End:", training_data["date"].max())

print("\nValidation data:")
print("Shape:", validation_data.shape)
print("Start:", validation_data["date"].min())
print("End:", validation_data["date"].max())

print("\n========== TARGET DISTRIBUTION ==========")

print("\nTraining target:")
print(training_data["posted_rate"].describe())

print("\nValidation target:")
print(validation_data["posted_rate"].describe())

print("\n========== EQUIPMENT DISTRIBUTION ==========")

print("\nTraining:")
print(training_data["equipment"].value_counts(normalize=True))

print("\nValidation:")
print(validation_data["equipment"].value_counts(normalize=True))

print("\n========== MONTHLY VALIDATION ==========")

print(
    validation_data.groupby(
        validation_data["date"].dt.month
    )["posted_rate"].agg(["count", "mean", "median"])
)

print("\nSaved training_split.csv")
print("Saved october_validation_split.csv")

print("\nCHRONOLOGICAL SPLIT COMPLETED!")
