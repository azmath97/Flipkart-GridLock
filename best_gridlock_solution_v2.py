from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCAL_PYDEPS = ROOT / "work" / "pydeps"
if LOCAL_PYDEPS.exists():
    sys.path.insert(0, str(LOCAL_PYDEPS))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
CAT_COLS = [
    "RoadType",
    "LargeVehicles",
    "Landmarks",
    "Weather",
    "lane_cat",
    "Temperature_bin",
    "geohash",
    "geo3",
    "geo4",
    "geo5",
    "timestamp",
]
NUM_COLS = [
    "NumberofLanes",
    "Temperature",
    "Temperature_filled",
    "is_temp_missing",
    "hour",
    "minute",
    "slot",
    "minute_sin",
    "minute_cos",
    "lat",
    "lon",
]


def default_path(name: str) -> Path:
    local = Path.cwd() / name
    return local if local.exists() else Path.home() / "Downloads" / name


def decode_geohash(value: str) -> tuple[float, float]:
    lat = [-90.0, 90.0]
    lon = [-180.0, 180.0]
    even = True
    for char in value:
        cd = BASE32.index(char)
        for mask in (16, 8, 4, 2, 1):
            if even:
                mid = (lon[0] + lon[1]) / 2
                lon[0 if cd & mask else 1] = mid
            else:
                mid = (lat[0] + lat[1]) / 2
                lat[0 if cd & mask else 1] = mid
            even = not even
    return (lat[0] + lat[1]) / 2, (lon[0] + lon[1]) / 2


def add_features(df: pd.DataFrame, temperature_median: float) -> pd.DataFrame:
    out = df.copy()
    hhmm = out["timestamp"].str.split(":", expand=True).astype(int)
    out["hour"] = hhmm[0]
    out["minute_of_hour"] = hhmm[1]
    out["minute"] = out["hour"] * 60 + out["minute_of_hour"]
    out["slot"] = out["minute"] // 15
    out["minute_sin"] = np.sin(2 * np.pi * out["minute"] / 1440)
    out["minute_cos"] = np.cos(2 * np.pi * out["minute"] / 1440)
    out["is_temp_missing"] = out["Temperature"].isna().astype(int)
    out["Temperature_filled"] = out["Temperature"].fillna(temperature_median)
    out["Temperature_bin"] = pd.cut(out["Temperature"], [-999, 0, 10, 20, 30, 40, 999], labels=False)
    out["Temperature_bin"] = out["Temperature_bin"].astype("float").fillna(-1).astype(int).astype(str)
    for col in ["RoadType", "LargeVehicles", "Landmarks", "Weather"]:
        out[col] = out[col].fillna("__NA__").astype(str)
    out["lane_cat"] = out["NumberofLanes"].astype(str)
    for width in (3, 4, 5):
        out[f"geo{width}"] = out["geohash"].str[:width]
    decoded = out["geohash"].map(decode_geohash)
    out["lat"] = [item[0] for item in decoded]
    out["lon"] = [item[1] for item in decoded]
    return out


def interval_bounds(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    road = df["RoadType"].astype(str)
    lanes = df["NumberofLanes"].astype(int)
    large = df["LargeVehicles"].astype(str)
    landmarks = df["Landmarks"].astype(str)
    low = np.zeros(len(df), dtype=float)
    high = np.ones(len(df), dtype=float)

    residential = road.eq("Residential")
    street = road.eq("Street")
    highway = road.eq("Highway")
    missing = road.eq("__NA__") | road.eq("nan")

    high[residential] = 0.22
    low[street], high[street] = 0.22, 0.35
    low[highway], high[highway] = 0.35, 1.0

    miss_street = missing & lanes.eq(1) & large.eq("Not Allowed") & landmarks.eq("Yes")
    miss_highway = missing & (lanes.isin([4, 5]) | (lanes.eq(2) & large.eq("Allowed")))
    miss_residential = missing & (
        (lanes.eq(1) & large.eq("Not Allowed") & landmarks.eq("No"))
        | (lanes.eq(2) & large.eq("Not Allowed") & landmarks.eq("Yes"))
    )
    low[miss_street], high[miss_street] = 0.22, 0.35
    low[miss_highway], high[miss_highway] = 0.35, 1.0
    low[miss_residential], high[miss_residential] = 0.0, 0.22
    return low, high


def interval_clip(pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    low, high = interval_bounds(df)
    return np.clip(pred, low, high)


def group_mean_prediction(train: pd.DataFrame, target: pd.DataFrame, keys: list[str], alpha: float = 0.0) -> np.ndarray:
    global_mean = train["demand"].mean()
    stats = train.groupby(keys, dropna=False)["demand"].agg(["mean", "count"])
    stats["pred"] = (stats["mean"] * stats["count"] + global_mean * alpha) / (stats["count"] + alpha)
    pred = target.set_index(keys).index.map(stats["pred"])
    return pd.Series(pred, index=target.index, dtype=float).fillna(global_mean).to_numpy()


def build_normalized_ridge() -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=True), CAT_COLS),
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler(with_mean=False)),
                    ]
                ),
                NUM_COLS,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", Ridge(alpha=1.0, solver="lsqr", max_iter=5000, tol=1e-4, random_state=42)),
        ]
    )


def normalized_ridge_prediction(train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    train_low, train_high = interval_bounds(train)
    y_norm = (train["demand"].to_numpy() - train_low) / np.maximum(train_high - train_low, 1e-9)
    y_norm = np.clip(y_norm, 0, 1)
    model = build_normalized_ridge()
    model.fit(train, y_norm)
    target_low, target_high = interval_bounds(target)
    pred_norm = np.clip(model.predict(target), 0, 1)
    return target_low + pred_norm * (target_high - target_low)


def blended_prediction(train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    geo_road = group_mean_prediction(train, target, ["geohash", "RoadType"], alpha=0)
    group_blend = (
        0.55 * group_mean_prediction(train, target, ["geohash", "RoadType"], alpha=0)
        + 0.25
        * group_mean_prediction(
            train,
            target,
            ["RoadType", "NumberofLanes", "LargeVehicles", "Landmarks"],
            alpha=0,
        )
        + 0.20 * group_mean_prediction(train, target, ["RoadType"], alpha=0)
    )
    ridge = normalized_ridge_prediction(train, target)
    pred = 0.50 * geo_road + 0.15 * group_blend + 0.35 * ridge
    return interval_clip(pred, target)


def long_horizon_validation(train: pd.DataFrame) -> pd.DataFrame:
    day = train["day"].min()
    day48 = train[train["day"] == day].copy()
    if day48.empty:
        return pd.DataFrame()
    validation = day48[day48["minute"].between(135, 825)].copy()
    base_train = day48[~day48["minute"].between(135, 825)].copy()
    if base_train.empty or validation.empty:
        return pd.DataFrame()
    pred = blended_prediction(base_train, validation)
    return pd.DataFrame(
        [
            {
                "validation": "hide_day48_02:15_to_13:45",
                "rows": len(validation),
                "r2": r2_score(validation["demand"], pred),
            }
        ]
    )


def make_submission(train_path: Path, test_path: Path, output_path: Path, validate: bool = True) -> None:
    raw_train = pd.read_csv(train_path)
    raw_test = pd.read_csv(test_path)
    temp_median = float(raw_train["Temperature"].median())
    train = add_features(raw_train, temp_median)
    test = add_features(raw_test, temp_median)

    pred = blended_prediction(train, test)
    submission = pd.DataFrame({"Index": raw_test["Index"].to_numpy(), "demand": pred})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    print(f"Saved submission: {output_path}")
    print(f"Rows: {len(submission)}, demand range: {submission['demand'].min():.6f} to {submission['demand'].max():.6f}")
    print(f"Prediction mean: {submission['demand'].mean():.6f}")
    if validate:
        validation = long_horizon_validation(train)
        if not validation.empty:
            print("\nLong-horizon validation:")
            print(validation.to_string(index=False, formatters={"r2": "{:.6f}".format}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gridlock Hackathon v2 demand submission generator.")
    parser.add_argument("--train", type=Path, default=default_path("train.csv"))
    parser.add_argument("--test", type=Path, default=default_path("test.csv"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().with_name("submission_v2.csv"))
    parser.add_argument("--no-validate", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    make_submission(args.train, args.test, args.output, validate=not args.no_validate)
