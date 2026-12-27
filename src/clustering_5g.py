import os
import gc
import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances_argmin_min
from sklearn.decomposition import PCA

plt.rcParams["figure.dpi"] = 300
mpl.rcParams["font.family"] = "Times New Roman"


# =========================
# load .mat as DataFrame
# =========================
def load_df_from_mat(mat_path):
    if not os.path.isfile(mat_path):
        raise FileNotFoundError(f"MAT file not found: {mat_path}")

    data = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    ignore_keys = {"__header__", "__version__", "__globals__"}

    if "columns" in data:
        columns = data["columns"]
        if isinstance(columns, np.ndarray):
            columns = columns.tolist()
        if not isinstance(columns, list):
            columns = [columns]
        columns = [str(c) for c in columns]
    else:
        columns = [k for k in data.keys() if k not in ignore_keys]

    df_dict = {}
    for col in columns:
        if col in ignore_keys or col not in data:
            continue
        arr = data[col]
        if np.isscalar(arr):
            arr = np.array([arr])
        df_dict[col] = np.asarray(arr).reshape(-1)

    df = pd.DataFrame(df_dict)
    print(f"[INFO] Loaded: {mat_path}, rows = {len(df)}")
    return df


# =========================
# select final features
# =========================
def select_final_features(all_features):
    if all_features.empty:
        return pd.DataFrame()

    # compatible with your new feature generation code
    if "source_folder" not in all_features.columns:
        if "source_file" in all_features.columns:
            all_features = all_features.rename(columns={"source_file": "source_folder"})
        else:
            all_features["source_folder"] = "features_sample_dl.mat"

    cols = [
        "source_folder", "rnti", "window_start_tti", "window_end_tti",

        "mcs_mean_dl", "mcs_min_dl", "mcs_max_dl", "mcs_25_dl", "mcs_75_dl",
        "prb_mean_dl", "prb_min_dl", "prb_max_dl", "prb_25_dl", "prb_75_dl",
        "tbs_mean_dl", "tbs_min_dl", "tbs_max_dl", "tbs_25_dl", "tbs_75_dl",
        "tti_gap_mean_dl", "tti_gap_max_dl", "tti_gap_min_dl", "tti_gap_25_dl", "tti_gap_75_dl",

        "nof_active_segments_dl",
        "avg_active_duration_tti_dl",
        "max_active_duration_tti_dl",
        "min_active_duration_tti_dl",
        "active_duration_25_tti_dl",
        "active_duration_75_tti_dl",

        "active_throughput_dl",
        "session_throughput_dl",
        "retx_rate_dl",
        "occur_freq_dl",
    ]

    missing_cols = [c for c in cols if c not in all_features.columns]
    if missing_cols:
        raise KeyError(f"Missing columns in features_sample_dl.mat: {missing_cols}")

    return all_features[cols].copy()


# =========================
# group-wise PCA
# =========================
def apply_groupwise_pca_dl(final_features):
    final_features = final_features.copy()

    log_cols = [
        "tti_gap_mean_dl", "tti_gap_max_dl", "tti_gap_min_dl", "tti_gap_25_dl", "tti_gap_75_dl",
        "tbs_mean_dl", "tbs_min_dl", "tbs_max_dl", "tbs_25_dl", "tbs_75_dl",
        "avg_active_duration_tti_dl", "max_active_duration_tti_dl",
        "min_active_duration_tti_dl", "active_duration_25_tti_dl",
        "active_duration_75_tti_dl",
    ]

    for col in log_cols:
        final_features[col] = pd.to_numeric(final_features[col], errors="coerce")
        final_features[col] = np.log1p(final_features[col])

    group_defs = {
        "mcs_1d_dl": [
            "mcs_mean_dl", "mcs_min_dl", "mcs_max_dl", "mcs_25_dl", "mcs_75_dl"
        ],
        "nof_prb_1d_dl": [
            "prb_mean_dl", "prb_min_dl", "prb_max_dl", "prb_25_dl", "prb_75_dl"
        ],
        "tbs_1d_dl": [
            "tbs_mean_dl", "tbs_min_dl", "tbs_max_dl", "tbs_25_dl", "tbs_75_dl",
            "active_throughput_dl"
        ],
        "tx_gap_1d_dl": [
            "tti_gap_mean_dl", "tti_gap_max_dl", "tti_gap_min_dl", "tti_gap_25_dl", "tti_gap_75_dl"
        ],
        "active_duration_1d_dl": [
            "avg_active_duration_tti_dl", "max_active_duration_tti_dl",
            "min_active_duration_tti_dl", "active_duration_25_tti_dl",
            "active_duration_75_tti_dl", "nof_active_segments_dl"
        ],
    }

    pca_info = {}

    for new_col, old_cols in group_defs.items():
        block = final_features[old_cols].copy()

        for c in old_cols:
            block[c] = pd.to_numeric(block[c], errors="coerce")

        if block.isnull().any().any():
            bad_cols = block.columns[block.isnull().any()].tolist()
            raise ValueError(f"NaN detected in {new_col}: {bad_cols}")

        scaler_block = StandardScaler()
        block_scaled = scaler_block.fit_transform(block)

        pca_block = PCA(n_components=1)
        final_features[new_col] = pca_block.fit_transform(block_scaled).ravel()

        pca_info[new_col] = {
            "original_cols": old_cols,
            "explained_variance_ratio": float(pca_block.explained_variance_ratio_[0]),
            "components": pd.Series(pca_block.components_[0], index=old_cols).sort_values(ascending=False),
        }

    cols_to_drop = []
    for old_cols in group_defs.values():
        cols_to_drop += old_cols

    final_features = final_features.drop(columns=cols_to_drop)

    print("\n========== Group-wise PCA summary ==========")
    for new_col, info in pca_info.items():
        print(f"\n[{new_col}] explained variance ratio = {info['explained_variance_ratio']:.6f}")
        print(info["components"].to_string())

    return final_features, pca_info


# =========================
# prepare matrix
# =========================
def prepare_feature_matrix(final_features):
    meta_cols = ["source_folder", "rnti", "window_start_tti", "window_end_tti"]
    feature_cols = [c for c in final_features.columns if c not in meta_cols]

    X = final_features[feature_cols].copy()

    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    print("\n[INFO] Non-finite values removed:")
    for col in feature_cols:
        bad_mask = ~np.isfinite(X[col].to_numpy())
        if bad_mask.sum() > 0:
            print(f"{col}: {bad_mask.sum()}")

    valid_mask = np.isfinite(X.to_numpy()).all(axis=1)

    final_features_clean = final_features.loc[valid_mask].reset_index(drop=True)
    X = X.loc[valid_mask].reset_index(drop=True)

    X = X.astype(np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    return final_features_clean, feature_cols, X, X_scaled, scaler


# =========================
# elbow
# =========================
def run_elbow_method(X_scaled, k_min=2, k_max=15, save_path=None):
    K_range = range(k_min, k_max + 1)
    wcss = []

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=0, n_init=20)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
        print(f"[Elbow] k={k}, WCSS={kmeans.inertia_:.4f}")

    plt.figure(figsize=(4, 4))
    plt.plot(list(K_range), wcss, marker="o")
    plt.xticks(list(K_range))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlabel("Number of clusters K")
    plt.ylabel("WCSS")
    plt.title("Elbow Method")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

    return list(K_range), wcss


# =========================
# silhouette
# =========================
def run_silhouette_analysis(X_scaled, k_min=2, k_max=15, save_path=None):
    K_range = range(k_min, k_max + 1)
    scores = []

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=0, n_init=20)
        labels = kmeans.fit_predict(X_scaled)

        score = silhouette_score(
            X_scaled,
            labels,
            sample_size=min(200000, len(X_scaled)),
            random_state=0,
        )

        scores.append(score)
        print(f"[Silhouette] k={k}, score={score:.6f}")

    plt.figure(figsize=(4, 4))
    plt.plot(list(K_range), scores, marker="o")
    plt.xticks(list(K_range))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlabel("Number of clusters K")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

    return list(K_range), scores


# =========================
# PCA + KMeans visualization
# =========================
def run_pca_and_cluster_visualization(
    final_features,
    feature_cols,
    X_scaled,
    scaler,
    k_values,
    pca_save_path=None,
):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(8 * len(k_values), 8))
    outputs = {}

    for i, k in enumerate(k_values):
        kmeans = KMeans(n_clusters=k, random_state=0, n_init=20)
        labels_raw = kmeans.fit_predict(X_scaled)

        centers_scaled_raw = kmeans.cluster_centers_
        centers_original_raw = scaler.inverse_transform(centers_scaled_raw)
        centers_df_raw = pd.DataFrame(centers_original_raw, columns=feature_cols)

        if "session_throughput_dl" in centers_df_raw.columns:
            old_order = np.argsort(centers_df_raw["session_throughput_dl"].to_numpy())
        else:
            old_order = np.arange(k)

        remap = {old_cid: new_cid for new_cid, old_cid in enumerate(old_order)}
        labels = np.array([remap[x] for x in labels_raw], dtype=np.int32)

        centers_scaled = centers_scaled_raw[old_order]
        centers_original = centers_original_raw[old_order]

        features_with_cluster = final_features.copy()
        features_with_cluster["cluster"] = labels

        plt.subplot(1, len(k_values), i + 1)
        plt.scatter(
            X_pca[:, 0],
            X_pca[:, 1],
            c=labels,
            cmap="tab10",
            s=8,
            rasterized=True,
        )

        centers_pca = pca.transform(centers_scaled)

        plt.scatter(
            centers_pca[:, 0],
            centers_pca[:, 1],
            c="black",
            s=36,
            marker="x",
        )

        for cid in range(k):
            plt.text(
                centers_pca[cid, 0],
                centers_pca[cid, 1],
                f"C{cid}",
                fontsize=16,
                weight="bold",
                color="black",
            )

        plt.title(f"K = {k}", fontsize=24)
        plt.xlabel("PC1", fontsize=24)
        plt.ylabel("PC2", fontsize=24)
        plt.tick_params(axis="both", which="major", labelsize=24)
        plt.grid(True, linestyle="--", alpha=0.4)

        centers_scaled_c = np.ascontiguousarray(centers_scaled)
        X_scaled_c = np.ascontiguousarray(X_scaled)
        closest_indices, distances = pairwise_distances_argmin_min(
            centers_scaled_c,
            X_scaled_c,
        )

        representative_rows = features_with_cluster.iloc[closest_indices].copy()
        representative_rows["distance_to_center"] = distances
        representative_rows = representative_rows.sort_values("cluster").reset_index(drop=True)

        print(f"\n========== Representative sample closest to each cluster center (K={k}) ==========")
        print(representative_rows.to_string(index=False))

        centers_df = pd.DataFrame(centers_original, columns=feature_cols)
        centers_df["cluster"] = range(k)

        print(f"\n========== Cluster centers in original feature space (K={k}) ==========")
        print(centers_df.to_string(index=False))

        cluster_counts = features_with_cluster["cluster"].value_counts().sort_index()
        print(f"\n========== Cluster counts (K={k}) ==========")
        print(cluster_counts.to_string())

        outputs[k] = {
            "labels": labels,
            "features_with_cluster": features_with_cluster,
            "representative_rows": representative_rows,
            "centers_df": centers_df,
            "cluster_counts": cluster_counts,
        }

        cmap = plt.cm.get_cmap("tab10", k)
        legend_elements = [
            Line2D(
                [0], [0],
                marker="o",
                color="w",
                label=f"C{cid}",
                markerfacecolor=cmap(cid),
                markersize=8,
            )
            for cid in range(k)
        ]
        plt.legend(handles=legend_elements, fontsize=16, loc="upper right")

    plt.tight_layout()

    if pca_save_path is not None:
        plt.savefig(pca_save_path, bbox_inches="tight")

    plt.close()

    return pca, X_pca, outputs


# =========================
# PCA loadings
# =========================
def plot_pca_loadings(pca, feature_cols, pc1_save_path=None, pc2_save_path=None):
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=["PC1", "PC2"],
        index=feature_cols,
    )

    plt.figure(figsize=(6, 5))
    loadings["PC1"].sort_values().plot.barh()
    plt.title("Feature contribution to PC1")
    plt.tight_layout()
    if pc1_save_path is not None:
        plt.savefig(pc1_save_path, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 5))
    loadings["PC2"].sort_values().plot.barh()
    plt.title("Feature contribution to PC2")
    plt.tight_layout()
    if pc2_save_path is not None:
        plt.savefig(pc2_save_path, bbox_inches="tight")
    plt.close()

    return loadings


# =========================
# main
# =========================
if __name__ == "__main__":
    mat_path = "features_sample_dl.mat"

    output_dir = "."
    elbow_save_path = os.path.join(output_dir, "sample_elbow_method.pdf")
    silhouette_save_path = os.path.join(output_dir, "sample_silhouette_score.pdf")
    pca_save_path = os.path.join(output_dir, "sample_show_pca.pdf")
    pc1_save_path = os.path.join(output_dir, "sample_pc1_loadings.pdf")
    pc2_save_path = os.path.join(output_dir, "sample_pc2_loadings.pdf")

    all_features = load_df_from_mat(mat_path)

    final_features = select_final_features(all_features)
    print(f"\n[INFO] final_features rows = {len(final_features)}")
    print(f"[INFO] final_features cols = {len(final_features.columns)}")
    print(f"[INFO] final_features columns = {final_features.columns.tolist()}")

    final_features, pca_info = apply_groupwise_pca_dl(final_features)

    print(f"\n[INFO] after group-wise PCA rows = {len(final_features)}")
    print(f"[INFO] after group-wise PCA cols = {len(final_features.columns)}")
    print(f"[INFO] after group-wise PCA columns = {final_features.columns.tolist()}")

    final_features_clean, feature_cols, X, X_scaled, scaler = prepare_feature_matrix(final_features)

    print(f"\n[INFO] Clean samples used for clustering = {len(final_features_clean)}")
    print(f"[INFO] Number of feature columns = {len(feature_cols)}")
    print(f"[INFO] Feature columns = {feature_cols}")

    # optional: choose K
    # run_elbow_method(
    #     X_scaled,
    #     k_min=2,
    #     k_max=15,
    #     save_path=elbow_save_path,
    # )

    # run_silhouette_analysis(
    #     X_scaled,
    #     k_min=2,
    #     k_max=15,
    #     save_path=silhouette_save_path,
    # )

    # final clustering
    k_values = [4]

    pca, X_pca, cluster_outputs = run_pca_and_cluster_visualization(
        final_features=final_features_clean,
        feature_cols=feature_cols,
        X_scaled=X_scaled,
        scaler=scaler,
        k_values=k_values,
        pca_save_path=pca_save_path,
    )

    loadings = plot_pca_loadings(
        pca,
        feature_cols,
        pc1_save_path=pc1_save_path,
        pc2_save_path=pc2_save_path,
    )

    print("\n========== PCA Loadings ==========")
    print(loadings.to_string())

    gc.collect()