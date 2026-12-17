
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. LOAD DATA
# ==========================================

data = pd.read_csv("data/train-test.csv")

data["date"] = pd.to_datetime(data["date"])

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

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
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    df["geographic_distance"] = (
        6371 * 2 * np.arcsin(np.sqrt(a))
    )

    # Treat negative weight as missing in this experiment
    df.loc[df["weight"] < 0, "weight"] = np.nan

    return df


data = create_features(data)

# ==========================================
# 3. CHRONOLOGICAL SPLIT
# ==========================================

train = data[data["date"] < "2025-10-01"].copy()

valid = data[data["date"] >= "2025-10-01"].copy()

# ==========================================
# 4. SELECT FEATURES
# ==========================================

numeric_features = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "month",
    "day",
    "dayofweek",
    "dayofyear",
    "latitude_difference",
    "longitude_difference",
    "geographic_distance"
]

categorical_features = [
    "pickup",
    "delivery",
    "equipment"
]

X_train = train[numeric_features + categorical_features]
y_train = train["posted_rate"]

X_valid = valid[numeric_features + categorical_features]
y_valid = valid["posted_rate"]

# ==========================================
# 5. PREPROCESSING
# ==========================================

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ==========================================
# 6. DEFINE MODELS
# ==========================================

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

# ==========================================
# 7. TRAIN AND EVALUATE
# ==========================================

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_valid)

    mae = mean_absolute_error(y_valid, predictions)

    rmse = np.sqrt(mean_squared_error(y_valid, predictions))

    r2 = r2_score(y_valid, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2:", round(r2, 4))

# ==========================================
# 8. COMPARE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/baseline_results.csv",
    index=False
)

print("\nBaseline experiments completed!")
