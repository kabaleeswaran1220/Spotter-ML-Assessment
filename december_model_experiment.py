
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
df = pd.read_csv("data/train-test.csv")

df["date"] = pd.to_datetime(df["date"])

# Chronological split
train = df[df["date"] < "2025-10-01"].copy()
valid = df[df["date"] >= "2025-10-01"].copy()

# Features available in December
def prepare_features(data):
    X = data[
        ["pickup", "delivery", "distance",
         "equipment", "weight", "date"]
    ].copy()

    X["month"] = X["date"].dt.month
    X["day"] = X["date"].dt.day
    X["dayofweek"] = X["date"].dt.dayofweek
    X["dayofyear"] = X["date"].dt.dayofyear

    X["route"] = (
        X["pickup"].astype(str) + "_" +
        X["delivery"].astype(str)
    )

    X = X.drop(columns=["date"])
    X.loc[X["weight"] <= 0, "weight"] = np.nan

    return X

X_train = prepare_features(train)
X_valid = prepare_features(valid)

y_train = train["posted_rate"]
y_valid = valid["posted_rate"]

categorical = [
    "pickup", "delivery", "equipment", "route"
]

numerical = [
    "distance", "weight",
    "month", "day", "dayofweek", "dayofyear"
]

preprocessor = ColumnTransformer([
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical
    ),
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]),
        numerical
    )
])

# Experiment 1: Normal target
normal_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", ExtraTreesRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        max_features=0.9,
        n_jobs=-1,
        random_state=42
    ))
])

# Experiment 2: Log transformed target
log_model = TransformedTargetRegressor(
    regressor=normal_model,
    func=np.log1p,
    inverse_func=np.expm1
)

models = {
    "Extra Trees": normal_model,
    "Log Extra Trees": log_model
}

print("\n========== DECEMBER COMPATIBLE MODEL EXPERIMENT ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_valid)

    predictions = np.maximum(predictions, 0.01)

    mae = mean_absolute_error(y_valid, predictions)
    rmse = np.sqrt(mean_squared_error(y_valid, predictions))
    r2 = r2_score(y_valid, predictions)

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2:", round(r2, 4))

    high_mask = y_valid > 4945.67

    high_mae = mean_absolute_error(
        y_valid[high_mask],
        predictions[high_mask]
    )

    print("High-rate MAE:", round(high_mae, 2))

print("\nDECEMBER MODEL EXPERIMENT COMPLETED!")
