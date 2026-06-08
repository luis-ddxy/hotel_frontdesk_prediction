import numpy as np
import pandas as pd
import holidays
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from statsmodels.tsa.statespace.sarimax import SARIMAX
import lightgbm as lgb

from pathlib import Path
import pickle


def clean_ops_data(
    hothsp: pd.DataFrame,
    cutoff_hour: int,
    random_seed: int,
) -> pd.DataFrame:
    columns = [
        "h_status", "h_res_fec", "h_res_hra",
        "h_fec_lld", "h_hra_lld",
        "h_fec_sda", "h_hra_sda",
        "h_num_per",
    ]

    df_subset = hothsp[columns].copy()

    df_subset["h_status"] = (
        pd.to_numeric(df_subset["h_status"], errors="coerce")
        .fillna(99)
        .astype(int)
    )

    for col in ["h_res_fec", "h_fec_lld", "h_fec_sda"]:
        df_subset[col] = pd.to_datetime(df_subset[col], errors="coerce")

    for col in ["h_res_hra", "h_hra_lld", "h_hra_sda"]:
        df_subset[col] = df_subset[col].apply(
            lambda x: str(x) if pd.notna(x) and any(c.isdigit() for c in str(x)) else np.nan
        )

    df_subset = df_subset[df_subset["h_status"].isin([50, 2])]

    df_subset = df_subset[
        ~(
            (df_subset["h_status"] == 50)
            & (df_subset["h_hra_lld"].isna() | df_subset["h_hra_sda"].isna())
        )
    ]

    df_subset.loc[df_subset["h_status"] == 2, ["h_hra_lld", "h_hra_sda"]] = np.nan

    df_subset = df_subset.rename(
        columns={
            "h_res_fec": "h_fec_res",
            "h_res_hra": "h_hra_res",
        }
    )

    malignant_subset = df_subset[
        (df_subset["h_fec_res"] + pd.Timedelta(days=1)) == df_subset["h_fec_lld"]
    ].copy()

    malignant_subset_nonull = malignant_subset[malignant_subset["h_hra_res"].notna()].copy()
    malignant_subset_nonull["h_hra_res_int"] = (
        malignant_subset_nonull["h_hra_res"].str[:2].astype(int)
    )

    after_cutoff_prop = (
        (malignant_subset_nonull["h_hra_res_int"] >= cutoff_hour).mean()
        if len(malignant_subset_nonull) > 0
        else 0
    )

    malignant_subset_null = malignant_subset[malignant_subset["h_hra_res"].isna()].copy()

    estimated_nulls_after_cutoff = int(len(malignant_subset_null) * after_cutoff_prop)

    if estimated_nulls_after_cutoff > 0:
        rng = np.random.default_rng(seed=random_seed)
        random_indices = rng.choice(
            malignant_subset_null.index,
            size=estimated_nulls_after_cutoff,
            replace=False,
        )
    else:
        random_indices = []

    malignant_subset_null["h_hra_res"] = "000000"
    malignant_subset_null.loc[random_indices, "h_hra_res"] = f"{cutoff_hour:02d}0000"

    malignant_subset_cleaned = pd.concat(
        [malignant_subset_nonull, malignant_subset_null],
        ignore_index=True,
    )

    non_malignant_subset = df_subset[
        (df_subset["h_fec_res"] + pd.Timedelta(days=1)) != df_subset["h_fec_lld"]
    ].copy()

    non_malignant_subset.loc[
        non_malignant_subset["h_hra_res"].isna(), "h_hra_res"
    ] = "000000"

    df_cleaned = pd.concat(
        [malignant_subset_cleaned, non_malignant_subset],
        ignore_index=True,
    )

    df_cleaned = df_cleaned.drop(columns=["h_hra_res_int"], errors="ignore")

    df_cleaned["h_hra_sda"] = df_cleaned["h_hra_sda"].fillna("000000")
    df_cleaned["h_hra_lld"] = df_cleaned["h_hra_lld"].fillna("000000")

    return df_cleaned

def calculate_expected_flow(df, start_date, end_date) -> pd.DataFrame:
    """
    Parameters
    ----------
    df : pandas.DataFrame
        Must contain:
        h_fec_res (datetime64)
        h_hra_res (string HHMMSS)
        h_fec_lld (datetime64)
        h_hra_lld (string HHMMSS)
        h_fec_sda (datetime64)
        h_hra_sda (string HHMMSS)
        h_num_per (int)

    start_date : str
        Format YYYYMMDD

    end_date : str
        Format YYYYMMDD

    Returns
    -------
    pandas.DataFrame
        Columns:
        date
        expected_arrivals
        expected_departures
        expected_load
    """

    df = df.copy()

    # Convert range bounds to timestamps
    start = pd.to_datetime(start_date, format="%Y%m%d")
    end = pd.to_datetime(end_date, format="%Y%m%d")

    # Normalize date columns to midnight
    for col in ["h_fec_res", "h_fec_lld", "h_fec_sda"]:
        df[col] = pd.to_datetime(df[col]).dt.normalize()

    # Extract hour from HHMMSS strings
    df["h_hra_res_hour"] = (
        df["h_hra_res"]
        .astype(str)
        .str.zfill(6)
        .str[:2]
        .astype(int)
    )

    df["h_hra_lld_hour"] = (
        df["h_hra_lld"]
        .astype(str)
        .str.zfill(6)
        .str[:2]
        .astype(int)
    )

    # ------------------------------------------------------------------
    # Expected arrivals:
    # h_fec_lld = t
    # h_fec_res <= t - 1 day
    # hour(h_hra_res) < 20
    # ------------------------------------------------------------------

    arrivals_mask = df["h_hra_res_hour"] < 20

    arrivals_df = df.loc[arrivals_mask].copy()

    arrivals_df["arrival_valid"] = (
        arrivals_df["h_fec_res"]
        <= (arrivals_df["h_fec_lld"] - pd.Timedelta(days=1))
    )

    arrivals_df = arrivals_df[arrivals_df["arrival_valid"]]

    arrivals_counts = (
        arrivals_df.groupby("h_fec_lld")
        .size()
        .rename("expected_arrivals")
    )

    arrivals_load = (
        arrivals_df.groupby("h_fec_lld")["h_num_per"]
        .sum()
        .rename("arrival_load")
    )

    # ------------------------------------------------------------------
    # Expected departures:
    # h_fec_sda = t
    # h_fec_lld = t - 1
    # hour(h_hra_lld) < 20
    # ------------------------------------------------------------------

    departures_mask = (
        (df["h_hra_lld_hour"] < 20)
        &
        (df["h_fec_sda"] == df["h_fec_lld"] + pd.Timedelta(days=1))
    )

    departures_df = df.loc[departures_mask].copy()

    departures_counts = (
        departures_df.groupby("h_fec_sda")
        .size()
        .rename("expected_departures")
    )

    departures_load = (
        departures_df.groupby("h_fec_sda")["h_num_per"]
        .sum()
        .rename("departure_load")
    )

    # ------------------------------------------------------------------
    # Build output date range
    # ------------------------------------------------------------------

    result = pd.DataFrame({
        "date": pd.date_range(start=start, end=end, freq="D")
    })

    result = result.merge(
        arrivals_counts.rename_axis("date"),
        on="date",
        how="left"
    )

    result = result.merge(
        departures_counts.rename_axis("date"),
        on="date",
        how="left"
    )

    result = result.merge(
        arrivals_load.rename_axis("date"),
        on="date",
        how="left"
    )

    result = result.merge(
        departures_load.rename_axis("date"),
        on="date",
        how="left"
    )

    result = result.fillna(0)

    result["expected_arrivals"] = result["expected_arrivals"].astype(int)
    result["expected_departures"] = result["expected_departures"].astype(int)

    result["expected_load"] = (
        result["arrival_load"]
        + result["departure_load"]
    ).astype(int)

    result = result[
        ["date", "expected_arrivals", "expected_departures", "expected_load"]
    ]

    return result


def calculate_actual_flow(df, start_date, end_date) -> pd.DataFrame:
    """
    Parameters
    ----------
    df : pandas.DataFrame
        Must contain:
        h_fec_lld (datetime64)
        h_fec_sda (datetime64)
        h_num_per (numeric)

    start_date : str
        Format YYYYMMDD

    end_date : str
        Format YYYYMMDD

    Returns
    -------
    pandas.DataFrame
        Columns:
        date
        actual_arrivals
        actual_departures
        actual_load
    """

    df = df.loc[df["h_status"] != 2].copy()
    # df = df.copy()

    start = pd.to_datetime(start_date, format="%Y%m%d")
    end = pd.to_datetime(end_date, format="%Y%m%d")

    # Normalize date columns
    df["h_fec_lld"] = pd.to_datetime(df["h_fec_lld"]).dt.normalize()
    df["h_fec_sda"] = pd.to_datetime(df["h_fec_sda"]).dt.normalize()

    # Arrivals
    arrivals_count = (
        df.groupby("h_fec_lld")
        .size()
        .rename("actual_arrivals")
    )

    arrivals_load = (
        df.groupby("h_fec_lld")["h_num_per"]
        .sum()
        .rename("arrival_load")
    )

    # Departures
    departures_count = (
        df.groupby("h_fec_sda")
        .size()
        .rename("actual_departures")
    )

    departures_load = (
        df.groupby("h_fec_sda")["h_num_per"]
        .sum()
        .rename("departure_load")
    )

    # Date range
    result = pd.DataFrame({
        "date": pd.date_range(start=start, end=end, freq="D")
    })

    result = result.merge(
        arrivals_count.rename_axis("date"),
        on="date",
        how="left"
    )

    result = result.merge(
        departures_count.rename_axis("date"),
        on="date",
        how="left"
    )

    result = result.merge(
        arrivals_load.rename_axis("date"),
        on="date",
        how="left"
    )

    result = result.merge(
        departures_load.rename_axis("date"),
        on="date",
        how="left"
    )

    result = result.fillna(0)

    result["actual_arrivals"] = result["actual_arrivals"].astype(int)
    result["actual_departures"] = result["actual_departures"].astype(int)

    result["actual_load"] = (
        result["arrival_load"]
        + result["departure_load"]
    ).astype(int)

    result = result[
        ["date", "actual_arrivals", "actual_departures", "actual_load"]
    ]

    return result


def hourly_flow(df, start_date, end_date) -> pd.DataFrame:
    """
    Actual hourly flow (excluding no-shows).

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain:
            h_fec_lld
            h_hra_lld
            h_fec_sda
            h_hra_sda
            h_num_per
            h_status

    start_date : str
        YYYYMMDD

    end_date : str
        YYYYMMDD

    Returns
    -------
    pandas.DataFrame

    Columns:
        day_hour
        hourly_arrivals
        hourly_departures
        hourly_load
    """

    df = df.copy()

    # Exclude no-shows
    df = df[df["h_status"] != 2]

    # Normalize dates
    df["h_fec_lld"] = pd.to_datetime(df["h_fec_lld"]).dt.normalize()
    df["h_fec_sda"] = pd.to_datetime(df["h_fec_sda"]).dt.normalize()

    # Extract arrival hour
    df["arrival_hour"] = pd.to_numeric(
        df["h_hra_lld"]
        .astype(str)
        .str.zfill(6)
        .str[:2],
        errors="coerce"
    )

    # Extract departure hour
    df["departure_hour"] = pd.to_numeric(
        df["h_hra_sda"]
        .astype(str)
        .str.zfill(6)
        .str[:2],
        errors="coerce"
    )

    # --------------------------------------------------
    # Build arrival timestamps rounded to the hour
    # --------------------------------------------------

    arrivals_df = df[df["arrival_hour"].between(0, 23)].copy()

    arrivals_df["day_hour"] = (
        arrivals_df["h_fec_lld"] +
        pd.to_timedelta(arrivals_df["arrival_hour"], unit="h")
    )

    arrival_counts = (
        arrivals_df
        .groupby("day_hour")
        .size()
        .rename("hourly_arrivals")
    )

    arrival_load = (
        arrivals_df
        .groupby("day_hour")["h_num_per"]
        .sum()
        .rename("arrival_load")
    )

    # --------------------------------------------------
    # Build departure timestamps rounded to the hour
    # --------------------------------------------------

    departures_df = df[df["departure_hour"].between(0, 23)].copy()

    departures_df["day_hour"] = (
        departures_df["h_fec_sda"] +
        pd.to_timedelta(departures_df["departure_hour"], unit="h")
    )

    departure_counts = (
        departures_df
        .groupby("day_hour")
        .size()
        .rename("hourly_departures")
    )

    departure_load = (
        departures_df
        .groupby("day_hour")["h_num_per"]
        .sum()
        .rename("departure_load")
    )

    # --------------------------------------------------
    # Build complete hourly index
    # --------------------------------------------------

    start_ts = pd.to_datetime(start_date, format="%Y%m%d")
    end_ts = pd.to_datetime(end_date, format="%Y%m%d") + pd.Timedelta(hours=23)

    result = pd.DataFrame({
        "day_hour": pd.date_range(
            start=start_ts,
            end=end_ts,
            freq="h"
        )
    })

    result = result.merge(
        arrival_counts.rename_axis("day_hour"),
        on="day_hour",
        how="left"
    )

    result = result.merge(
        departure_counts.rename_axis("day_hour"),
        on="day_hour",
        how="left"
    )

    result = result.merge(
        arrival_load.rename_axis("day_hour"),
        on="day_hour",
        how="left"
    )

    result = result.merge(
        departure_load.rename_axis("day_hour"),
        on="day_hour",
        how="left"
    )

    result = result.fillna(0)

    result["hourly_arrivals"] = result["hourly_arrivals"].astype(int)
    result["hourly_departures"] = result["hourly_departures"].astype(int)

    result["hourly_load"] = (
        result["arrival_load"] +
        result["departure_load"]
    ).astype(int)

    return result[
        [
            "day_hour",
            "hourly_arrivals",
            "hourly_departures",
            "hourly_load"
        ]
    ]


def create_cluster_feature(
    hourly_flow: pd.DataFrame,
    actual_flow: pd.DataFrame,
    cut_height: float,
) -> pd.DataFrame:
    hourly = hourly_flow.copy()
    actual = actual_flow.copy()

    hourly["day_hour"] = pd.to_datetime(hourly["day_hour"])
    hourly["day"] = hourly["day_hour"].dt.floor("D")

    actual["date"] = pd.to_datetime(actual["date"]).dt.floor("D")

    # Add actual daily load to every hourly row by matching date
    hourly = hourly.merge(
        actual[["date", "actual_load"]],
        left_on="day",
        right_on="date",
        how="left",
    )

    # Avoid division by zero
    hourly["relative_load"] = np.where(
        hourly["actual_load"] > 0,
        hourly["hourly_load"] / hourly["actual_load"],
        0,
    )

    # Create daily series id
    unique_days = sorted(hourly["day"].unique())
    day_to_series = {day: i for i, day in enumerate(unique_days)}
    hourly["serie"] = hourly["day"].map(day_to_series)

    # Create intra-day index: 0, 1, ..., 23
    hourly = hourly.sort_values(["serie", "day_hour"])
    hourly["intra_t"] = hourly.groupby("serie").cumcount()

    # Matrix: rows = days, columns = hours
    X = (
        hourly
        .pivot(index="serie", columns="intra_t", values="relative_load")
        .sort_index()
    )

    # Fill possible missing values
    X = X.fillna(0)

    # Correlation distance can fail if some rows are constant.
    # Small noise avoids undefined correlation in zero/constant days.
    X_values = X.values
    X_values = X_values + np.random.default_rng(42).normal(
        loc=0,
        scale=1e-9,
        size=X_values.shape,
    )

    distance_matrix = pdist(X_values, metric="correlation")

    Z = linkage(distance_matrix, method="complete")

    clusters = fcluster(
        Z,
        t=cut_height,
        criterion="distance",
    )

    cluster_df = pd.DataFrame(
        {
            "serie": X.index,
            "cluster": clusters,
        }
    )

    hourly = hourly.merge(
        cluster_df,
        on="serie",
        how="left",
    )

    return hourly[["day_hour", "cluster"]]


def create_model_input_base(
    hourly_flow: pd.DataFrame,
    expected_flow: pd.DataFrame,
    cluster_feature: pd.DataFrame,
) -> pd.DataFrame:
    hourly = hourly_flow.copy()
    expected = expected_flow.copy()
    clusters = cluster_feature.copy()

    hourly["day_hour"] = pd.to_datetime(hourly["day_hour"])
    hourly["date"] = hourly["day_hour"].dt.floor("D")

    expected["date"] = pd.to_datetime(expected["date"]).dt.floor("D")
    clusters["day_hour"] = pd.to_datetime(clusters["day_hour"])

    result = hourly.merge(
        expected,
        on="date",
        how="left",
    )

    result = result.merge(
        clusters,
        on="day_hour",
        how="left",
    )

    result = result.drop(columns=["date"])

    return result

def add_calendar_engineered_features(
    model_input_base: pd.DataFrame,
) -> pd.DataFrame:
    df = model_input_base.copy()

    df["day_hour"] = pd.to_datetime(df["day_hour"])
    df = df.sort_values("day_hour").reset_index(drop=True)

    # Basic calendar features
    df["hour"] = df["day_hour"].dt.hour
    df["day_of_week"] = df["day_hour"].dt.dayofweek
    df["month"] = df["day_hour"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Fortnight/payday-like feature:
    # day 15 or last day of month
    df["is_fortnight"] = (
        (df["day_hour"].dt.day == 15)
        | (df["day_hour"].dt.is_month_end)
    ).astype(int)

    # Day type:
    # 0 = weekday, 1 = Saturday, 2 = Sunday
    df["day_type"] = 0
    df.loc[df["day_of_week"] == 5, "day_type"] = 1
    df.loc[df["day_of_week"] == 6, "day_type"] = 2
    df["day_type"] = df["day_type"].astype("category")

    df["is_sunday"] = (df["day_of_week"] == 6).astype(int)

    # Lunch / midday block
    df["lunch_block"] = df["hour"].isin([12, 13, 14, 15]).astype(int)

    # Mexican holidays
    years = df["day_hour"].dt.year.unique().tolist()
    mx_holidays = holidays.MX(years=years)
    holiday_dates = pd.to_datetime(list(mx_holidays.keys()))

    df["is_holiday"] = (
        df["day_hour"].dt.normalize().isin(holiday_dates)
    ).astype(int)

    # Holiday eve:
    # marks today if tomorrow is a holiday
    df["holiday_eve"] = (
        df["day_hour"].dt.normalize() + pd.Timedelta(days=1)
    ).isin(holiday_dates).astype(int)

    # Day after fortnight
    day = df["day_hour"].dt.normalize()
    previous_day = day - pd.Timedelta(days=1)

    df["post_fortnight_day"] = (
        (previous_day.dt.day == 15)
        | (previous_day.dt.is_month_end)
    ).astype(int)

    # Interaction feature
    df["sunday_lunch"] = df["is_sunday"] * df["lunch_block"]

    # Vacation approximations
    month = df["day_hour"].dt.month
    day_num = df["day_hour"].dt.day

    df["summer_vacation"] = (
        (month == 7) | ((month == 8) & (day_num <= 15))
    ).astype(int)

    df["winter_vacation"] = (
        ((month == 12) & (day_num >= 20))
        | ((month == 1) & (day_num <= 6))
    ).astype(int)

    # Peak hour flags
    df["morning_peak"] = ((df["hour"] >= 7) & (df["hour"] <= 9)).astype(int)
    df["evening_peak"] = ((df["hour"] >= 17) & (df["hour"] <= 19)).astype(int)

    # Mexican lunch hour approximation
    df["lunch_hour"] = ((df["hour"] >= 13) & (df["hour"] <= 15)).astype(int)

    return df

def create_sarima_predictions(
    model_input_features_base: pd.DataFrame,
    train_start_date: str,
    train_end_date: str,
    prediction_end_date: str,
    model_path: str,
    retrain: bool,
) -> pd.DataFrame:
    df = model_input_features_base.copy()

    df["day_hour"] = pd.to_datetime(df["day_hour"])
    df = df.sort_values("day_hour").reset_index(drop=True)

    train_start = pd.to_datetime(train_start_date)
    train_end = pd.to_datetime(train_end_date)
    pred_end = pd.to_datetime(prediction_end_date)

    train_data = df[
        (df["day_hour"] >= train_start)
        & (df["day_hour"] <= train_end)
    ].copy()

    full_prediction_data = df[
        (df["day_hour"] >= train_start)
        & (df["day_hour"] <= pred_end)
    ].copy()

    model_path = Path(model_path)

    if model_path.exists() and not retrain:
        with open(model_path, "rb") as f:
            model_fit = pickle.load(f)
    else:
        model = SARIMAX(
            train_data["hourly_load"],
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 24),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        model_fit = model.fit(disp=False)

        model_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, "wb") as f:
            pickle.dump(model_fit, f)

    # In-sample prediction for training window
    in_sample_pred = model_fit.predict(
        start=0,
        end=len(train_data) - 1,
    )

    # Out-of-sample forecast after training window
    steps_after_train = len(full_prediction_data) - len(train_data)

    if steps_after_train > 0:
        out_sample_pred = model_fit.forecast(steps=steps_after_train)

        sarima_values = pd.concat(
            [
                pd.Series(in_sample_pred),
                pd.Series(out_sample_pred),
            ],
            ignore_index=True,
        )
    else:
        sarima_values = pd.Series(in_sample_pred).reset_index(drop=True)

    sarima_predictions = pd.DataFrame(
        {
            "day_hour": full_prediction_data["day_hour"].values,
            "sarima_prediction": sarima_values.values,
        }
    )

    return sarima_predictions

def calculate_sarima_residuals(
    model_input_features_base: pd.DataFrame,
    sarima_predictions: pd.DataFrame,
) -> pd.DataFrame:
    base = model_input_features_base.copy()
    preds = sarima_predictions.copy()

    base["day_hour"] = pd.to_datetime(base["day_hour"])
    preds["day_hour"] = pd.to_datetime(preds["day_hour"])

    result = base.merge(
        preds,
        on="day_hour",
        how="inner",
    )

    result["sarima_residual"] = (
        result["hourly_load"] - result["sarima_prediction"]
    )

    return result[
        [
            "day_hour",
            "hourly_load",
            "sarima_prediction",
            "sarima_residual",
        ]
    ]


def create_residual_features(
    sarima_residuals: pd.DataFrame,
) -> pd.DataFrame:
    df = sarima_residuals.copy()

    df["day_hour"] = pd.to_datetime(df["day_hour"])
    df = df.sort_values("day_hour").reset_index(drop=True)

    for lag in [1, 2, 3, 4, 5, 6, 24, 48, 72, 168]:
        df[f"residual_lag_{lag}"] = df["sarima_residual"].shift(lag)

    df["residual_mean_3h"] = (
        df["sarima_residual"].shift(1).rolling(window=3).mean()
    )

    df["residual_mean_24h"] = (
        df["sarima_residual"].shift(1).rolling(window=24).mean()
    )

    df["residual_diff_1h_2h"] = (
        df["residual_lag_1"] - df["residual_lag_2"]
    )

    df["residual_avg_hour_day"] = (
        df.groupby(
            [
                df["day_hour"].dt.hour,
                df["day_hour"].dt.dayofweek,
            ]
        )["sarima_residual"]
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    df = df.dropna().reset_index(drop=True)

    return df.drop(
        columns=[
            "hourly_load",
            "sarima_prediction",
            "sarima_residual",
        ],
        errors="ignore",
    )

def create_lightgbm_input_table(
    model_input_features_base: pd.DataFrame,
    sarima_predictions: pd.DataFrame,
    residual_features: pd.DataFrame,
    sarima_residuals: pd.DataFrame,
) -> pd.DataFrame:
    base = model_input_features_base.copy()
    sarima = sarima_predictions.copy()
    residual_feats = residual_features.copy()
    residual_target = sarima_residuals.copy()

    for df in [base, sarima, residual_feats, residual_target]:
        df["day_hour"] = pd.to_datetime(df["day_hour"])

    result = base.merge(sarima, on="day_hour", how="inner")

    result = result.merge(
        residual_feats,
        on="day_hour",
        how="inner",
    )

    result = result.merge(
        residual_target[["day_hour", "sarima_residual"]],
        on="day_hour",
        how="inner",
    )

    return result


def train_predict_lightgbm_residuals(
    lightgbm_input_table: pd.DataFrame,
    train_end_date: str,
    prediction_start_date: str,
    prediction_end_date: str,
    model_path: str,
    retrain: bool,
) -> pd.DataFrame:
    df = lightgbm_input_table.copy()

    df["day_hour"] = pd.to_datetime(df["day_hour"])
    df = df.sort_values("day_hour").reset_index(drop=True)

    train_end = pd.to_datetime(train_end_date)
    pred_start = pd.to_datetime(prediction_start_date)
    pred_end = pd.to_datetime(prediction_end_date)

    target_col = "sarima_residual"

    exclude_cols = [
        "day_hour",
        "hourly_load",
        "sarima_residual",
    ]

    feature_cols = [
        col for col in df.columns
        if col not in exclude_cols
    ]

    train_df = df[df["day_hour"] <= train_end].copy()

    pred_df = df[
        (df["day_hour"] >= pred_start)
        & (df["day_hour"] <= pred_end)
    ].copy()

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    X_pred = pred_df[feature_cols]

    model_path = Path(model_path)

    if model_path.exists() and not retrain:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    
    else:
        # Best parameters from Optuna tuning
        model = lgb.LGBMRegressor(
            n_estimators=2126,
            learning_rate=0.04468539651565422,
            num_leaves=35,
            max_depth=7,
            min_child_samples=18,
            reg_alpha=8.929861121094195,
            reg_lambda=0.1726973965602568,
            feature_fraction=0.9925752185124104,
            objective="regression",
            metric="mae",
            random_state=42,
            verbosity=-1,
        )

        model.fit(X_train, y_train)

        model_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, "wb") as f:
            pickle.dump(model, f)

    pred_df["predicted_residual"] = model.predict(X_pred)

    return pred_df[
        [
            "day_hour",
            "sarima_prediction",
            "predicted_residual",
        ]
    ]

def create_final_predictions(
    lightgbm_predictions: pd.DataFrame,
) -> pd.DataFrame:
    df = lightgbm_predictions.copy()

    df["day_hour"] = pd.to_datetime(df["day_hour"])

    df["final_prediction"] = (
        df["sarima_prediction"] + df["predicted_residual"]
    )

    return df[
        [
            "day_hour",
            "sarima_prediction",
            "predicted_residual",
            "final_prediction",
        ]
    ]