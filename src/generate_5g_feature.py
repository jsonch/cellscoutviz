import os
import gc
import numpy as np
import pandas as pd
from scipy.io import savemat

# =========================
# global config
# =========================
SLOT_LEN_MS = 0.5
window_span_tti = 10000.0          # 10 s = 10000 ms
active_gap_threshold_tti = 200.0   # 200 ms
min_active = 2

CSV_COLS = [
    "system_frame_index",
    "slot_index",
    "rnti",
    "mcs_index",
    "redundancy_version",
    "transport_block_size",
    "nof_re",
]

# =========================
# load CSV as unified DataFrame
# =========================
def load_df_from_sample_csv(csv_path):
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path, usecols=CSV_COLS)

    df = df.rename(columns={
        "mcs_index": "mcs_1",
        "redundancy_version": "rv_1",
        "transport_block_size": "tbs_1",
        "nof_re": "nof_prbs",
    })

    # tti unit: ms
    # adjacent slot interval = 0.5 ms
    df["tti"] = (
        df["system_frame_index"].astype(np.float64) * 10.0
        + df["slot_index"].astype(np.float64) * SLOT_LEN_MS
    )

    df = df[["tti", "rnti", "nof_prbs", "mcs_1", "rv_1", "tbs_1"]].copy()

    df["rnti"] = pd.to_numeric(df["rnti"], errors="coerce")
    df = df.dropna(subset=["tti", "rnti"])

    df["rnti"] = df["rnti"].astype(np.int32)
    df["nof_prbs"] = pd.to_numeric(df["nof_prbs"], errors="coerce").fillna(0).astype(np.int32)
    df["mcs_1"] = pd.to_numeric(df["mcs_1"], errors="coerce").fillna(0).astype(np.int16)
    df["rv_1"] = pd.to_numeric(df["rv_1"], errors="coerce").fillna(0).astype(np.int8)
    df["tbs_1"] = pd.to_numeric(df["tbs_1"], errors="coerce").fillna(0).astype(np.int32)

    df = df.sort_values(["rnti", "tti"], kind="mergesort").reset_index(drop=True)

    print(f"[INFO] Loaded CSV: {csv_path}, rows = {len(df)}")
    return df


# =========================
# save DataFrame
# =========================
def save_dataframe_to_mat(df, mat_path):
    mdict = {col: df[col].to_numpy(copy=False) for col in df.columns}
    mdict["columns"] = np.array(df.columns.tolist(), dtype=object)
    savemat(mat_path, mdict, do_compression=False)
    print(f"[INFO] Saved .mat file to: {mat_path}")


def save_features(df, save_path):
    if save_path.endswith(".csv"):
        df.to_csv(save_path, index=False)
    elif save_path.endswith(".mat"):
        save_dataframe_to_mat(df, save_path)
    else:
        raise ValueError("save_path must end with .csv or .mat")


# =========================
# build RNTI-level stats
# =========================
def build_rnti_stats(df):
    rnti_stats = (
        df.groupby("rnti", sort=False, observed=True)
        .agg(
            first_tti=("tti", "min"),
            last_tti=("tti", "max"),
            n_records=("tti", "size"),
        )
        .reset_index()
    )

    rnti_stats["session_length_tti"] = (
        rnti_stats["last_tti"] - rnti_stats["first_tti"] + SLOT_LEN_MS
    )

    rnti_stats["tti_count"] = rnti_stats["n_records"].astype(np.int32)

    tti_gap = df.groupby("rnti", sort=False, observed=True)["tti"].diff()

    gap_stats = (
        pd.DataFrame({
            "rnti": df["rnti"].to_numpy(copy=False),
            "tti_gap": tti_gap.to_numpy(copy=False),
        })
        .groupby("rnti", sort=False, observed=True)["tti_gap"]
        .max()
        .reset_index()
        .rename(columns={"tti_gap": "max_tti_gap"})
    )

    return rnti_stats.merge(gap_stats, on="rnti", how="left")


# =========================
# build per-window features
# =========================
def build_direction_features_per_window(
    df,
    filtered_rnti_stats,
    suffix="dl",
    window_span_tti=10000.0,
    anchor_tti_map=None,
):
    keep_rnti = filtered_rnti_stats["rnti"].to_numpy(copy=False)
    df_filtered = df.loc[df["rnti"].isin(keep_rnti)].copy()

    if len(df_filtered) == 0:
        return pd.DataFrame()

    if anchor_tti_map is None:
        anchor_tti = df_filtered.groupby("rnti", sort=False, observed=True)["tti"].transform("min")
    else:
        anchor_tti = df_filtered["rnti"].map(anchor_tti_map)
        fallback_anchor = df_filtered.groupby("rnti", sort=False, observed=True)["tti"].transform("min")
        anchor_tti = anchor_tti.fillna(fallback_anchor)

    df_filtered["anchor_tti"] = anchor_tti.astype(np.float64)

    df_filtered["window_id"] = (
        (df_filtered["tti"] - df_filtered["anchor_tti"]) // window_span_tti
    ).astype(np.int32)

    df_filtered = df_filtered.loc[df_filtered["window_id"] >= 0].copy()

    df_filtered["tti_gap"] = df_filtered.groupby(
        ["rnti", "window_id"], sort=False, observed=True
    )["tti"].diff()

    # single TB only
    df_filtered["is_retx"] = (df_filtered["rv_1"] != 0).astype(np.int8)
    df_filtered["mcs_combined"] = df_filtered["mcs_1"].astype(np.float32)
    df_filtered["tbs_combined"] = df_filtered["tbs_1"].astype(np.int32)
    df_filtered["tbs_total_bits"] = df_filtered["tbs_1"].astype(np.int32)

    # active segments
    new_segment = (
        df_filtered["tti_gap"].isna()
        | (df_filtered["tti_gap"] > active_gap_threshold_tti)
    ).astype(np.int8)

    df_filtered["segment_id"] = new_segment.groupby(
        [df_filtered["rnti"], df_filtered["window_id"]]
    ).cumsum().astype(np.int32)

    segment_stats = (
        df_filtered.groupby(["rnti", "window_id", "segment_id"], sort=False, observed=True)
        .agg(
            segment_start_tti=("tti", "min"),
            segment_end_tti=("tti", "max"),
            segment_active_tti_count=("tti", "count"),
        )
        .reset_index()
    )

    segment_stats["active_duration_tti"] = (
        segment_stats["segment_end_tti"]
        - segment_stats["segment_start_tti"]
        + SLOT_LEN_MS
    )

    active_duration_stats = (
        segment_stats.groupby(["rnti", "window_id"], sort=False, observed=True)
        .agg(
            nof_active_segments=("segment_id", "count"),
            avg_active_duration_tti=("active_duration_tti", "mean"),
            max_active_duration_tti=("active_duration_tti", "max"),
            min_active_duration_tti=("active_duration_tti", "min"),
            active_duration_25_tti=("active_duration_tti", lambda x: np.nanpercentile(x, 25)),
            active_duration_75_tti=("active_duration_tti", lambda x: np.nanpercentile(x, 75)),
        )
        .reset_index()
    )

    window_stats = (
        df_filtered.groupby(["rnti", "window_id"], sort=False, observed=True)
        .agg(
            first_tti=("tti", "min"),
            last_tti=("tti", "max"),
            active_tti_count=("tti", "count"),

            mcs_mean=("mcs_combined", "mean"),
            mcs_min=("mcs_combined", lambda x: np.nanpercentile(x, 1)),
            mcs_max=("mcs_combined", lambda x: np.nanpercentile(x, 99)),
            mcs_25=("mcs_combined", lambda x: np.nanpercentile(x, 25)),
            mcs_75=("mcs_combined", lambda x: np.nanpercentile(x, 75)),
            mcs_iqr=("mcs_combined", lambda x: np.nanpercentile(x, 75) - np.nanpercentile(x, 25)),
            mcs_tail=("mcs_combined", lambda x: np.nanpercentile(x, 99) / (np.nanpercentile(x, 1) + 1e-6)),

            prb_mean=("nof_prbs", "mean"),
            prb_min=("nof_prbs", lambda x: np.nanpercentile(x, 1)),
            prb_max=("nof_prbs", lambda x: np.nanpercentile(x, 99)),
            prb_25=("nof_prbs", lambda x: np.nanpercentile(x, 25)),
            prb_75=("nof_prbs", lambda x: np.nanpercentile(x, 75)),
            prb_iqr=("nof_prbs", lambda x: np.nanpercentile(x, 75) - np.nanpercentile(x, 25)),
            prb_tail=("nof_prbs", lambda x: np.nanpercentile(x, 99) / (np.nanpercentile(x, 1) + 1e-6)),

            tbs_mean=("tbs_combined", "mean"),
            tbs_min=("tbs_combined", lambda x: np.nanpercentile(x, 1)),
            tbs_max=("tbs_combined", lambda x: np.nanpercentile(x, 99)),
            tbs_25=("tbs_combined", lambda x: np.nanpercentile(x, 25)),
            tbs_75=("tbs_combined", lambda x: np.nanpercentile(x, 75)),
            tbs_iqr=("tbs_combined", lambda x: np.nanpercentile(x, 75) - np.nanpercentile(x, 25)),
            tbs_tail=("tbs_combined", lambda x: np.nanpercentile(x, 99) / (np.nanpercentile(x, 1) + 1e-6)),

            tti_gap_mean=("tti_gap", "mean"),
            tti_gap_std=("tti_gap", "std"),
            tti_gap_min=("tti_gap", lambda x: np.nanpercentile(x, 1)),
            tti_gap_max=("tti_gap", lambda x: np.nanpercentile(x, 99)),
            tti_gap_25=("tti_gap", lambda x: np.nanpercentile(x, 25)),
            tti_gap_75=("tti_gap", lambda x: np.nanpercentile(x, 75)),
            tti_gap_iqr=("tti_gap", lambda x: np.nanpercentile(x, 75) - np.nanpercentile(x, 25)),
            tti_gap_tail=("tti_gap", lambda x: np.nanpercentile(x, 99) / (np.nanpercentile(x, 1) + 1e-6)),

            retx_tti_count=("is_retx", "sum"),
            total_bits=("tbs_total_bits", "sum"),
        )
        .reset_index()
    )

    window_stats = window_stats.merge(
        active_duration_stats,
        on=["rnti", "window_id"],
        how="left"
    )

    window_stats = window_stats.loc[
        window_stats["active_tti_count"] >= min_active
    ].copy()

    if len(window_stats) == 0:
        return pd.DataFrame()

    window_stats["retx_rate"] = (
        window_stats["retx_tti_count"] / window_stats["active_tti_count"]
    )

    # duration in ms
    window_stats["window_session_length_tti"] = (
        window_stats["last_tti"] - window_stats["first_tti"] + SLOT_LEN_MS
    )

    window_stats["duty_cycle"] = (
        window_stats["active_tti_count"] * SLOT_LEN_MS
        / window_stats["window_session_length_tti"]
    )

    window_stats["active_throughput"] = (
        window_stats["total_bits"]
        / (window_stats["active_tti_count"] * SLOT_LEN_MS / 1000.0)
        / 1e6
    )

    window_stats["session_throughput"] = (
        window_stats["total_bits"]
        / (window_stats["window_session_length_tti"] / 1000.0)
        / 1e6
    )

    # denominator is number of slots in one window
    window_stats["occur_freq"] = (
        window_stats["active_tti_count"] / (window_span_tti / SLOT_LEN_MS)
    )

    window_stats["burstiness"] = (
        window_stats["tti_gap_std"] / (window_stats["tti_gap_mean"] + 1e-6)
    )

    anchor_per_rnti = df_filtered.groupby("rnti", sort=False, observed=True)["anchor_tti"].first()

    window_stats["window_start_tti"] = (
        window_stats["rnti"].map(anchor_per_rnti).to_numpy(copy=False)
        + window_stats["window_id"].to_numpy(copy=False) * window_span_tti
    )

    window_stats["window_end_tti"] = (
        window_stats["window_start_tti"] + window_span_tti - SLOT_LEN_MS
    )

    cols_order = [
        "rnti", "window_id",
        "window_start_tti", "window_end_tti",
        "first_tti", "last_tti",
        "active_tti_count", "window_session_length_tti", "duty_cycle",

        "mcs_mean", "mcs_min", "mcs_max", "mcs_25", "mcs_75", "mcs_iqr", "mcs_tail",
        "prb_mean", "prb_min", "prb_max", "prb_25", "prb_75", "prb_iqr", "prb_tail",
        "tbs_mean", "tbs_min", "tbs_max", "tbs_25", "tbs_75", "tbs_iqr", "tbs_tail",

        "tti_gap_mean", "tti_gap_max", "tti_gap_min", "tti_gap_25",
        "tti_gap_75", "tti_gap_iqr", "tti_gap_tail",

        "nof_active_segments",
        "avg_active_duration_tti",
        "max_active_duration_tti",
        "min_active_duration_tti",
        "active_duration_25_tti",
        "active_duration_75_tti",

        "active_throughput", "session_throughput",
        "retx_rate", "occur_freq", "burstiness",
    ]

    window_stats = window_stats[cols_order]

    if suffix != "":
        rename_dict = {
            col: f"{col}_{suffix}"
            for col in window_stats.columns
            if col not in [
                "rnti", "window_id",
                "window_start_tti", "window_end_tti",
                "first_tti", "last_tti"
            ]
        }
        window_stats = window_stats.rename(columns=rename_dict)

    return window_stats


def extract_features_from_csv(csv_path, suffix="dl"):
    df = load_df_from_sample_csv(csv_path)

    rnti_stats = build_rnti_stats(df)
    filtered_rnti_stats = rnti_stats[["rnti"]]

    features = build_direction_features_per_window(
        df=df,
        filtered_rnti_stats=filtered_rnti_stats,
        suffix=suffix,
        window_span_tti=window_span_tti,
        anchor_tti_map=None,
    )

    if len(features) > 0:
        features["source_file"] = os.path.basename(csv_path)
        sort_col = f"occur_freq_{suffix}"
        if sort_col in features.columns:
            features = features.sort_values(by=sort_col, ascending=False)

    del df, rnti_stats
    gc.collect()

    return features


# =========================
# main
# =========================
if __name__ == "__main__":
    csv_path = "sample.04.14.2026.a.csv"

    features = extract_features_from_csv(
        csv_path=csv_path,
        suffix="dl"
    )

    save_features(features, "features_sample_dl.mat")
    save_features(features, "features_sample_dl.csv")

    print(f"[INFO] feature rows = {len(features)}")