
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Load data
df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])

# Feature engineering
def create_features(df):
    df = df.copy()

    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear

    df["latitude_difference"] = (
        df["pickup_lat"] - df["delivery_lat"]
    )

    df["longitude_difference"] = (
        df["pickup_lon"] - df["delivery_lon"]
    )

    lat1 = np.radians(df["pickup_lat"])
    lat2 = np.radians(df["delivery_lat"])
    lon1 = np.radians(df["pickup_lon"])
    lon2 = np.radians(df["delivery_lon"])

    a = (
        np.sin((lat2-lat1)/2)**2
        + np.cos(lat1)*np.cos(lat2)
        * np.sin((lon2-lon1)/2)**2
    )

    df["geographic_distance"] = (
        6371 * 2 * np.arcsin(np.sqrt(a))
    )

    df.loc[df["weight"] < 0, "weight"] = np.nan

    return df


df = create_features(df)

# Chronological split
train = df[df["date"] < "2025-10-01"].copy()
valid = df[df["date"] >= "2025-10-01"].copy()

numeric_features = [
    "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon",
    "distance", "weight",
    "market_index", "quote_signal",
    "month", "day", "dayofweek", "dayofyear",
    "latitude_difference",
    "longitude_difference",
    "geographic_distance"
]

categorical_features = [
    "pickup", "delivery", "equipment"
]

X_train = train[numeric_features + categorical_features]
y_train = train["posted_rate"]

X_valid = valid[numeric_features + categorical_features]
y_valid = valid["posted_rate"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Train Extra Trees
model = ExtraTreesRegressor(
    n_estimators=200,
    max_features=0.8,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

print("Training Extra Trees...")

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_valid)

# Save model
joblib.dump(pipeline, "models/extra_trees_baseline.pkl")

# Evaluation
mae = mean_absolute_error(y_valid, predictions)
rmse = np.sqrt(mean_squared_error(y_valid, predictions))
r2 = r2_score(y_valid, predictions)

print("\n===== VALIDATION PERFORMANCE =====")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2:", round(r2, 4))

# Prediction diagnostics
diagnostics = valid[[
    "load_id", "distance", "equipment",
    "weight", "posted_rate"
]].copy()

diagnostics["predicted_rate"] = predictions

diagnostics["absolute_error"] = abs(
    diagnostics["posted_rate"]
    - diagnostics["predicted_rate"]
)

diagnostics["percentage_error"] = (
    diagnostics["absolute_error"]
    / diagnostics["posted_rate"].clip(lower=1)
) * 100

diagnostics.to_csv(
    "reports/october_validation_diagnostics.csv",
    index=False
)

# Error distribution
print("\n===== ERROR DISTRIBUTION =====")

print(diagnostics["absolute_error"].describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
))

# Worst predictions
print("\n===== TOP 15 LARGEST ERRORS =====")

print(
    diagnostics.nlargest(15, "absolute_error")[
        ["load_id", "distance", "equipment",
         "posted_rate", "predicted_rate", "absolute_error"]
    ].to_string(index=False)
)

# Error by equipment
print("\n===== ERROR BY EQUIPMENT =====")

print(
    diagnostics.groupby("equipment")["absolute_error"]
    .agg(["count", "mean", "median"])
)

# Error by distance
diagnostics["distance_group"] = pd.cut(
    diagnostics["distance"],
    bins=[0, 500, 1000, 1500, 2000, 4000]
)

print("\n===== ERROR BY DISTANCE =====")

print(
    diagnostics.groupby(
        "distance_group", observed=True
    )["absolute_error"].agg(["count", "mean"])
)

print("\nERROR ANALYSIS COMPLETED!")
