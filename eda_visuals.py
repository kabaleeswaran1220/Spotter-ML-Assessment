
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

train = pd.read_csv("data/train-test.csv")
train["date"] = pd.to_datetime(train["date"])

# Create reports directory if needed
import os
os.makedirs("reports", exist_ok=True)

# ==========================================
# 1. NEGATIVE WEIGHT INVESTIGATION
# ==========================================

print("\n===== NEGATIVE WEIGHT INVESTIGATION =====")

negative = train[train["weight"] < 0].copy()
positive = train[train["weight"] > 0].copy()

print("Negative records:", len(negative))
print("Positive records:", len(positive))

print("\nNegative weight statistics:")
print(negative["weight"].abs().describe())

print("\nPositive weight statistics:")
print(positive["weight"].describe())

print("\nRate comparison by weight sign:")
train["weight_status"] = np.select(
    [train["weight"].isna(), train["weight"] < 0],
    ["Missing", "Negative"],
    default="Positive"
)

print(train.groupby("weight_status")["posted_rate"].agg(
    ["count", "mean", "median"]
))

# ==========================================
# 2. WEIGHT VS FREIGHT RATE
# ==========================================

plt.figure(figsize=(9, 6))

valid = train[train["weight"] > 0]

plt.scatter(
    valid["weight"],
    valid["posted_rate"],
    alpha=0.25,
    s=12
)

plt.xlabel("Shipment Weight")
plt.ylabel("Posted Freight Rate")
plt.title("Shipment Weight vs Freight Rate")
plt.tight_layout()
plt.savefig("reports/weight_vs_rate.png", dpi=150)
plt.close()

# ==========================================
# 3. FREIGHT RATE DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 6))

plt.hist(train["posted_rate"], bins=60)

plt.xlabel("Posted Freight Rate")
plt.ylabel("Number of Loads")
plt.title("Freight Rate Distribution")

plt.tight_layout()
plt.savefig("reports/rate_distribution.png", dpi=150)
plt.close()

# ==========================================
# 4. DISTANCE VS FREIGHT RATE
# ==========================================

sample = train.sample(
    n=min(3000, len(train)),
    random_state=42
)

plt.figure(figsize=(9, 6))

plt.scatter(
    sample["distance"],
    sample["posted_rate"],
    alpha=0.3,
    s=12
)

plt.xlabel("Distance")
plt.ylabel("Posted Freight Rate")
plt.title("Distance vs Freight Rate")

plt.tight_layout()
plt.savefig("reports/distance_vs_rate.png", dpi=150)
plt.close()

# ==========================================
# 5. MONTHLY FREIGHT RATE TREND
# ==========================================

monthly = train.groupby(
    train["date"].dt.to_period("M")
)["posted_rate"].mean()

plt.figure(figsize=(10, 6))

plt.plot(
    monthly.index.astype(str),
    monthly.values,
    marker="o"
)

plt.xlabel("Month")
plt.ylabel("Average Freight Rate")
plt.title("Monthly Freight Rate Trend")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("reports/monthly_rate_trend.png", dpi=150)
plt.close()

# ==========================================
# 6. EQUIPMENT VS FREIGHT RATE
# ==========================================

equipment_order = ["Dry Van", "Reefer", "Flatbed"]

equipment_data = [
    train.loc[
        train["equipment"] == equipment,
        "posted_rate"
    ]
    for equipment in equipment_order
]

plt.figure(figsize=(9, 6))

plt.boxplot(
    equipment_data,
    tick_labels=equipment_order
)

plt.xlabel("Equipment Type")
plt.ylabel("Posted Freight Rate")
plt.title("Freight Rate by Equipment")

plt.tight_layout()
plt.savefig("reports/equipment_rate.png", dpi=150)
plt.close()

print("\n===== VISUAL EDA COMPLETED =====")
print("All charts saved in reports/ folder.")
