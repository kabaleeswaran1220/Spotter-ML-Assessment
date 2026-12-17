
import pandas as pd
import numpy as np

train = pd.read_csv("data/train-test.csv")
validation = pd.read_csv("data/validation.csv")


def create_features(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # Date features
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear

    # Route feature
    df["route"] = (
        df["pickup"].astype(str) + "_" +
        df["delivery"].astype(str)
    )

    # Geographic differences
    df["latitude_difference"] = (
        df["pickup_lat"] - df["delivery_lat"]
    )

    df["longitude_difference"] = (
        df["pickup_lon"] - df["delivery_lon"]
    )

    df["abs_latitude_difference"] = (
        df["latitude_difference"].abs()
    )

    df["abs_longitude_difference"] = (
        df["longitude_difference"].abs()
    )

    # Haversine distance
    lat1 = np.radians(df["pickup_lat"])
    lat2 = np.radians(df["delivery_lat"])
    lon1 = np.radians(df["pickup_lon"])
    lon2 = np.radians(df["delivery_lon"])

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    df["geographic_distance"] = (
        6371 * 2 * np.arcsin(np.sqrt(a))
    )

    # Distance features
    df["distance_squared"] = df["distance"] ** 2
    df["log_distance"] = np.log1p(df["distance"])

    # Clean invalid weights
    df.loc[df["weight"] <= 0, "weight"] = np.nan

    return df


train_features = create_features(train)
validation_features = create_features(validation)

print("Training shape:", train_features.shape)
print("Validation shape:", validation_features.shape)

print("\nFeature engineering completed!")
