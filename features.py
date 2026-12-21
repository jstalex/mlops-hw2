from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/aethergrid-smart-mobility-data-50k.zip"
MODEL = ROOT / "models/model.joblib"
OUTPUTS = ROOT / "outputs"
RANDOM_STATE = 42
SPEED_THRESHOLD = 25

BOUNDS = {
    "start_lat": (-90, 90),
    "start_lon": (-180, 180),
    "end_lat": (-90, 90),
    "end_lon": (-180, 180),
    "distance_km": (0, np.inf),
}
CATEGORIES = {
    "traffic": ("Low", "Medium", "High"),
    "weather": ("Clear", "Fog", "Rain"),
    "vehicle_type": ("Bus", "Car", "Bike"),
}
NUMERICAL = [*BOUNDS, "time_sin", "time_cos"]
CATEGORICAL = [*CATEGORIES, "day_of_week", "is_weekend"]
FEATURES = NUMERICAL + CATEGORICAL


def make_features(trips):
    dates = pd.to_datetime(trips["timestamp"], errors="coerce")
    phase = (dates.dt.hour * 60 + dates.dt.minute) * (2 * np.pi / 1440)
    weekday = dates.dt.dayofweek
    return trips.assign(
        time_sin=np.sin(phase),
        time_cos=np.cos(phase),
        day_of_week=weekday,
        is_weekend=weekday.ge(5).astype(int).where(weekday.notna()),
    )[FEATURES]


def read_trips():
    with ZipFile(DATA) as archive:
        with archive.open("AetherGrid_Mobility_Patterns_v2_Alpha9.csv") as csv:
            return pd.read_csv(csv)


def load_split():
    trips = read_trips()
    comparison_columns = trips.columns.drop(["user_id", "trip_id"])
    trips = trips.drop_duplicates(subset=comparison_columns).copy()
    for column, bounds in {**BOUNDS, "speed_kmh": (0, np.inf)}.items():
        values = pd.to_numeric(trips[column], errors="coerce")
        trips[column] = values.where(np.isfinite(values) & values.between(*bounds))

    for column, categories in CATEGORIES.items():
        values = trips[column].str.strip()
        trips[column] = values.where(values.isin(categories))

    trips = trips.dropna(subset=["speed_kmh"])
    target = trips["speed_kmh"].lt(SPEED_THRESHOLD).astype(int)
    return train_test_split(
        make_features(trips), target, test_size=0.2, stratify=target,
        random_state=RANDOM_STATE,
    )
