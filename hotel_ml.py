"""
Shared code for the Hotel Cancellation Risk Manager.

Used by BOTH the training notebook and the Streamlit app so that the app
applies exactly the same cleaning rules, feature definitions and schema
as the trained pipeline (requirement 08: "confirm the app uses the same
feature schema as the trained pipeline").

Prediction moment = the second the booking is made, so only information
available at that moment may be used as a model input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 1. Schema
# --------------------------------------------------------------------------
TARGET = "is_canceled"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Columns that are the *answer from the future* -> never usable.
LEAKAGE_COLS = ["reservation_status", "reservation_status_date"]

# Columns that only exist / change AFTER the booking is made -> not usable.
POST_BOOKING_COLS = {
    "assigned_room_type": "assigned by the front desk at/near check-in",
    "booking_changes": "counts amendments made AFTER the booking was created",
    "days_in_waiting_list": "known only once the booking is confirmed, not at creation",
    "required_car_parking_spaces": "0 of 7,416 bookings with a parking space were ever cancelled -> recorded only for guests who showed up",
}

# Raw inputs of the final model (what the app form must provide).
RAW_NUMERIC = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
               "adults", "children", "babies", "is_repeated_guest",
               "previous_cancellations", "previous_bookings_not_canceled",
               "adr", "total_of_special_requests"]
RAW_CATEGORICAL = ["hotel", "arrival_date_month", "meal", "market_segment",
                   "distribution_channel", "reserved_room_type", "deposit_type",
                   "customer_type"]
RAW_FEATURES = RAW_CATEGORICAL[:1] + ["lead_time", "arrival_date_month"] + \
    [c for c in RAW_NUMERIC if c != "lead_time"] + RAW_CATEGORICAL[2:]

# Engineered features (created inside the pipeline from the raw inputs).
ENGINEERED_NUMERIC = ["total_nights", "total_guests", "has_kids", "adr_per_guest",
                      "total_price", "log_lead_time", "prev_cancel_ratio"]

# Allowed category values (what the training data contained after cleaning)
CATEGORY_LEVELS = {
    "hotel": ["City Hotel", "Resort Hotel"],
    "arrival_date_month": MONTHS,
    "meal": ["BB", "HB", "FB", "SC"],
    "market_segment": ["Online TA", "Offline TA/TO", "Groups", "Direct",
                       "Corporate", "Complementary", "Aviation", "Undefined"],
    "distribution_channel": ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"],
    "reserved_room_type": ["A", "B", "C", "D", "E", "F", "G", "H", "Other"],
    "deposit_type": ["No Deposit", "Non Refund", "Refundable"],
    "customer_type": ["Transient", "Transient-Party", "Contract", "Group"],
}

RARE_ROOM_TYPES = {"L", "P"}  # < 20 bookings each in the whole dataset

# --------------------------------------------------------------------------
# 2. Cleaning (row-level rules that do not learn anything from the data)
# --------------------------------------------------------------------------

def clean_raw(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply deterministic cleaning rules. Returns (clean_df, removal_log)."""
    df = df.copy()
    # --- label / type fixes (no rows lost) ---------------------------------
    for c in ["hotel", "arrival_date_month", "meal", "market_segment",
              "distribution_channel", "reserved_room_type", "deposit_type",
              "customer_type"]:
        df[c] = df[c].astype(str).str.strip()
    # 'Undefined' meal and 'SC' both mean "no meal package" (dataset paper)
    df["meal"] = df["meal"].replace({"Undefined": "SC"})
    # extremely rare room types are merged
    df["reserved_room_type"] = df["reserved_room_type"].where(
        ~df["reserved_room_type"].isin(RARE_ROOM_TYPES), "Other")
    # children is a count: missing -> 0 (only 4 rows)
    df["children"] = df["children"].fillna(0).astype(int)

    # --- invalid records (rows removed, every rule is logged) --------------
    guests = df["adults"] + df["children"] + df["babies"]
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    rules = {
        "no guests (adults+children+babies = 0)": guests == 0,
        "zero-night stay": nights == 0,
        "negative ADR": df["adr"] < 0,
        "implausible ADR >= 1000": df["adr"] >= 1000,
        "implausible party size (adults>10, babies>3 or children>5)":
            (df["adults"] > 10) | (df["babies"] > 3) | (df["children"] > 5),
    }
    log, drop = [], pd.Series(False, index=df.index)
    for name, mask in rules.items():
        new = mask & ~drop
        log.append({"rule": name, "rows_removed": int(new.sum())})
        drop |= mask
    return df.loc[~drop].reset_index(drop=True), pd.DataFrame(log)


def arrival_date(df: pd.DataFrame) -> pd.Series:
    """Calendar arrival date (used ONLY to build the time-based split)."""
    m = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    return pd.to_datetime(dict(year=df["arrival_date_year"], month=m,
                               day=df["arrival_date_day_of_month"]))


# --------------------------------------------------------------------------
# 3. Feature engineering (runs INSIDE the pipeline; caps learned on train)
# --------------------------------------------------------------------------

def learn_caps(train: pd.DataFrame) -> dict:
    """Winsorising limits learned from the training data only."""
    nights = train["stays_in_weekend_nights"] + train["stays_in_week_nights"]
    return {
        "adr": float(train["adr"].quantile(0.995)),
        "total_nights": float(nights.quantile(0.995)),
        "lead_time": float(train["lead_time"].quantile(0.999)),
    }


def add_features(X: pd.DataFrame, caps: dict, use_engineered: bool = True) -> pd.DataFrame:
    """Validate the schema, cap outliers and create engineered features."""
    missing = [c for c in RAW_FEATURES if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    X = X[RAW_FEATURES].copy()
    X["adr"] = X["adr"].clip(0, caps["adr"])
    X["lead_time"] = X["lead_time"].clip(0, caps["lead_time"])
    if not use_engineered:
        return X
    nights = (X["stays_in_weekend_nights"] + X["stays_in_week_nights"]).clip(upper=caps["total_nights"])
    guests = X["adults"] + X["children"] + X["babies"]
    X["total_nights"] = nights
    X["total_guests"] = guests
    X["has_kids"] = ((X["children"] + X["babies"]) > 0).astype(int)
    X["adr_per_guest"] = X["adr"] / guests.clip(lower=1)
    X["total_price"] = X["adr"] * nights
    X["log_lead_time"] = np.log1p(X["lead_time"])
    prev = X["previous_cancellations"] + X["previous_bookings_not_canceled"]
    X["prev_cancel_ratio"] = X["previous_cancellations"] / prev.clip(lower=1)
    return X


def numeric_columns(use_engineered: bool = True) -> list[str]:
    return RAW_NUMERIC + (ENGINEERED_NUMERIC if use_engineered else [])


# --------------------------------------------------------------------------
# 4. Pipelines
# --------------------------------------------------------------------------

def build_pipeline(estimator, caps: dict, use_engineered: bool = True, scale: bool = True):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    prep = ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_columns(use_engineered)),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         RAW_CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False,
                                         kw_args={"caps": caps, "use_engineered": use_engineered})),
        ("prep", prep),
        ("model", estimator),
    ])


def original_feature_names(pipe) -> list[str]:
    """Map every processed column back to the raw feature it came from."""
    prep = pipe.named_steps["prep"]
    names = []
    for col in prep.get_feature_names_out():
        base = col.split("__", 1)[1]
        owner = next((c for c in RAW_CATEGORICAL if base.startswith(c + "_")), base)
        names.append(owner)
    return names


# --------------------------------------------------------------------------
# 5. Helpers for the app
# --------------------------------------------------------------------------
FRIENDLY = {
    "lead_time": "Lead time", "hotel": "Hotel type",
    "arrival_date_month": "Arrival month", "stays_in_weekend_nights": "Weekend nights",
    "stays_in_week_nights": "Week nights", "adults": "Adults", "children": "Children",
    "babies": "Babies", "meal": "Meal plan", "market_segment": "Market segment",
    "distribution_channel": "Distribution channel", "is_repeated_guest": "Repeated guest",
    "previous_cancellations": "Previous cancellations",
    "previous_bookings_not_canceled": "Previous completed stays",
    "reserved_room_type": "Reserved room type", "deposit_type": "Deposit type",
    "customer_type": "Customer type", "adr": "Price per night (ADR)",
    "required_car_parking_spaces": "Parking spaces", "total_of_special_requests": "Special requests",
    "total_nights": "Total nights", "total_guests": "Total guests", "has_kids": "Travelling with kids",
    "adr_per_guest": "Price per guest per night", "total_price": "Total stay price",
    "log_lead_time": "Lead time (log)", "prev_cancel_ratio": "Past cancellation ratio",
}


# --------------------------------------------------------------------------
# 6. Input validation (single form AND batch CSV use the same rules)
# --------------------------------------------------------------------------

def validate_inputs(df: pd.DataFrame, bounds: dict, levels: dict = CATEGORY_LEVELS):
    """
    Validate raw booking inputs. Returns (clean_df, row_errors, global_errors)
      - clean_df    : numeric columns coerced, categories stripped
      - row_errors  : list[str] (same length as df) - '' when the row is valid
      - global_errors: list[str] problems affecting the whole table (missing columns)
    Never raises: the app shows these messages instead of crashing.
    """
    global_errors = []
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        return df, [""] * len(df), [f"Missing required column(s): {', '.join(missing)}"]
    out = df[RAW_FEATURES].copy()
    row_err = [[] for _ in range(len(out))]
    for c in RAW_NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        lo, hi = bounds[c]
        for i, v in enumerate(out[c].to_numpy()):
            if pd.isna(v) or not np.isfinite(v):
                row_err[i].append(f"{FRIENDLY[c]} is missing or not a number")
            elif v < lo or v > hi:
                row_err[i].append(f"{FRIENDLY[c]}={v:g} outside allowed range {lo:g}-{hi:g}")
    for c in RAW_CATEGORICAL:
        out[c] = out[c].astype(str).str.strip()
        for i, v in enumerate(out[c].to_numpy()):
            if v in ("", "nan", "None"):
                row_err[i].append(f"{FRIENDLY[c]} is missing")
            elif v not in levels[c]:
                row_err[i].append(f"{FRIENDLY[c]}='{v}' is not a known category")
    ok = out[RAW_NUMERIC].notna().all(axis=1)
    guests = (out["adults"] + out["children"] + out["babies"])
    nights = (out["stays_in_weekend_nights"] + out["stays_in_week_nights"])
    for i in range(len(out)):
        if ok.iloc[i] and guests.iloc[i] < 1:
            row_err[i].append("At least one guest is required")
        if ok.iloc[i] and nights.iloc[i] < 1:
            row_err[i].append("The stay must be at least 1 night")
        if ok.iloc[i] and out["is_repeated_guest"].iloc[i] not in (0, 1):
            row_err[i].append("Repeated guest must be 0 or 1")
    return out, ["; ".join(e) for e in row_err], global_errors


def explain_rows(pipe, X_raw: pd.DataFrame, explainer=None):
    """
    SHAP values aggregated back to the model's input features
    (one-hot columns of the same raw feature are summed).
    Returns (contributions DataFrame in log-odds, base_value, feature_values DataFrame).
    """
    import shap
    feats = pipe.named_steps["features"].transform(X_raw)
    Z = pipe.named_steps["prep"].transform(feats)
    model = pipe.named_steps["model"]
    explainer = explainer or shap.TreeExplainer(model)
    sv = explainer.shap_values(Z)
    if isinstance(sv, list):
        sv = sv[-1]
    owners = original_feature_names(pipe)
    contrib = pd.DataFrame(np.asarray(sv), columns=owners)
    contrib = contrib.T.groupby(level=0).sum().T
    base = explainer.expected_value
    base = float(np.ravel(base)[-1])
    return contrib, base, feats.reset_index(drop=True)
