
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ==================================================
# 1. FILE PATHS
# ==================================================

TRAIN_PATH = "data/train-test.csv"
VALIDATION_PATH = "data/validation.csv"
TEMPLATE_PATH = "data/validation-predictions-template.csv"
DECEMBER_PATH = "data/december-chart-inputs.csv"

VALIDATION_OUTPUT = "validation_predictions.csv"
DECEMBER_OUTPUT = "december_predictions.csv"


# ==================================================
# 2. LOAD DATA
# ==================================================

print("\n========== FINAL PREDICTION GENERATION ==========")

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)
template = pd.read_csv(TEMPLATE_PATH)
december = pd.read_csv(DECEMBER_PATH)

print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Template rows:", len(template))
print("December rows:", len(december))


# ==================================================
# 3. VALIDATE INPUTS
# ==================================================

if len(train) != 48000:
    raise ValueError("Expected 48,000 training rows.")

if len(validation) != 12000:
    raise ValueError("Expected 12,000 validation rows.")

if len(template) != 12000:
    raise ValueError("Expected 12,000 template rows.")

if len(december) != 31:
    raise ValueError("Expected 31 December rows.")

for df, name in [
    (validation, "validation"),
    (template, "template")
]:
    if "load_id" not in df.columns:
        raise ValueError(f"load_id missing from {name}.")

    if df["load_id"].isna().any():
        raise ValueError(f"Missing IDs in {name}.")

    if df["load_id"].duplicated().any():
        raise ValueError(f"Duplicate IDs in {name}.")

if set(validation["load_id"]) != set(template["load_id"]):
    raise ValueError("Validation IDs do not match template IDs.")


# ==================================================
# 4. FEATURE PREPARATION
# ==================================================

def prepare_features(data):

    columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date"
    ]

    missing = [
        col for col in columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    df = data[columns].copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    if df["date"].isna().any():
        raise ValueError("Invalid dates found.")

    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear

    df["route"] = (
        df["pickup"].fillna("Unknown").astype(str)
        + "_"
        + df["delivery"].fillna("Unknown").astype(str)
    )

    df["distance"] = pd.to_numeric(
        df["distance"], errors="coerce"
    )

    df["weight"] = pd.to_numeric(
        df["weight"], errors="coerce"
    )

    df.loc[df["weight"] <= 0, "weight"] = np.nan

    return df.drop(columns=["date"])


X_train = prepare_features(train)
X_validation = prepare_features(validation)
X_december = prepare_features(december)

y_train = pd.to_numeric(
    train["posted_rate"],
    errors="coerce"
)

if y_train.isna().any():
    raise ValueError("Invalid training target values.")

if not np.isfinite(y_train).all():
    raise ValueError("Non-finite training target values.")

if (y_train <= 0).any():
    raise ValueError("Training rates must be positive.")


# ==================================================
# 5. PREPROCESSING
# ==================================================

categorical_features = [
    "pickup",
    "delivery",
    "equipment",
    "route"
]

numerical_features = [
    "distance",
    "weight",
    "month",
    "day",
    "dayofweek",
    "dayofyear"
]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])


# ==================================================
# 6. LOG EXTRA TREES MODEL
# ==================================================

extra_trees = ExtraTreesRegressor(
    n_estimators=500,
    min_samples_leaf=2,
    max_features=0.9,
    n_jobs=-1,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", extra_trees)
])

model = TransformedTargetRegressor(
    regressor=pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)


# ==================================================
# 7. TRAIN FINAL MODEL
# ==================================================

print("\nTraining final Log Extra Trees model...")

model.fit(X_train, y_train)

print("Final model training completed!")


# ==================================================
# 8. VALIDATION PREDICTIONS
# ==================================================

print("\nGenerating validation predictions...")

validation_predictions = model.predict(X_validation)

validation_predictions = np.maximum(
    validation_predictions, 0.01
)

if not np.isfinite(validation_predictions).all():
    raise ValueError("Invalid validation predictions.")

prediction_map = pd.Series(
    validation_predictions,
    index=validation["load_id"]
)

validation_output = pd.DataFrame({
    "load_id": template["load_id"]
})

validation_output["predicted_rate"] = (
    validation_output["load_id"].map(prediction_map)
)

validation_output = validation_output[
    ["load_id", "predicted_rate"]
]

if validation_output["predicted_rate"].isna().any():
    raise ValueError("Some validation predictions are missing.")

validation_output.to_csv(
    VALIDATION_OUTPUT,
    index=False
)

print("Saved:", VALIDATION_OUTPUT)


# ==================================================
# 9. DECEMBER PREDICTIONS
# ==================================================

print("\nGenerating December predictions...")

december_predictions = model.predict(X_december)

december_predictions = np.maximum(
    december_predictions, 0.01
)

if not np.isfinite(december_predictions).all():
    raise ValueError("Invalid December predictions.")

december_output = december.copy()

december_output["predicted_rate"] = december_predictions

expected_columns = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate"
]

if list(december_output.columns) != expected_columns:
    raise ValueError("Incorrect December column order.")

december_dates = pd.to_datetime(
    december_output["date"],
    errors="coerce"
)

expected_dates = pd.date_range(
    "2025-12-01",
    "2025-12-31",
    freq="D"
)

if (
    december_dates.isna().any()
    or december_dates.duplicated().any()
    or set(december_dates) != set(expected_dates)
):
    raise ValueError("December dates are incorrect.")

december_output["date"] = (
    december_dates.dt.strftime("%Y-%m-%d")
)

# Save the December prediction output
december_output.to_csv(
    DECEMBER_OUTPUT,
    index=False
)

# Update original December input for official scorer
december_output.to_csv(
    DECEMBER_PATH,
    index=False
)

print("Saved:", DECEMBER_OUTPUT)
print("Updated:", DECEMBER_PATH)


# ==================================================
# 10. FINAL OUTPUT CHECKS
# ==================================================

check_validation = pd.read_csv(VALIDATION_OUTPUT)
check_december = pd.read_csv(DECEMBER_PATH)

assert len(check_validation) == 12000
assert list(check_validation.columns) == [
    "load_id", "predicted_rate"
]
assert check_validation["load_id"].is_unique
assert check_validation["predicted_rate"].notna().all()
assert np.isfinite(check_validation["predicted_rate"]).all()
assert (check_validation["predicted_rate"] > 0).all()

assert len(check_december) == 31
assert list(check_december.columns) == expected_columns
assert check_december["predicted_rate"].notna().all()
assert np.isfinite(check_december["predicted_rate"]).all()
assert (check_december["predicted_rate"] > 0).all()

print("\n========== FINAL RESULTS ==========")

print("\nValidation preview:")
print(check_validation.head())

print("\nDecember preview:")
print(check_december[["date", "predicted_rate"]].head())

print("\nValidation prediction range:",
      round(check_validation["predicted_rate"].min(), 2),
      "to",
      round(check_validation["predicted_rate"].max(), 2))

print("\nDecember prediction range:",
      round(check_december["predicted_rate"].min(), 2),
      "to",
      round(check_december["predicted_rate"].max(), 2))

print("\nALL PREDICTIONS GENERATED SUCCESSFULLY!")
