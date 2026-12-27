"""
streaming_clustering_5g.py

Streaming version of the (rnti, 10s-window) feature extractor in
`generate_5g_feature.py` and the PCA / KMeans pipeline in `clustering_5g.py`.

Design:
  - A "datum" for clustering is one completed (rnti, 10s-window) feature
    vector, not a CSV row. CSV rows feed into per-RNTI window buffers; a
    feature row is emitted when a window closes.
  - Phase 1 ("training"): collect feature rows until `train_threshold` of
    them are buffered, then fit the frozen pipeline (5 group-wise PCAs,
    StandardScaler, KMeans(k=4), 2D PCA) and switch to inference.
  - Phase 2 ("inference"): each newly-closed window is pushed through the
    frozen pipeline and appended to the plot.

This file is both an importable module (`StreamingClustering` is the
integration surface for viz.py, and `setup_layout` / `render` provide the
plotting glue) and an executable: running it directly performs an offline
clustering pass over a CSV and writes the trained pipeline + plot data to
a pickle that viz.py can load via `--cluster-defs PATH`.
"""

import argparse
import csv
import pickle
from collections import deque

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.collections import LineCollection
from scipy.spatial import ConvexHull, QhullError
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from generate_5g_feature import (
    SLOT_LEN_MS,
    build_direction_features_per_window,
)


CLUSTER_DEFS_VERSION = 1


# =========================
# CSV row → typed tuple
# =========================
def _parse_csv_row(row_dict):
    try:
        sfi = int(float(row_dict["system_frame_index"]))
        si = int(float(row_dict["slot_index"]))
        rnti = int(float(row_dict["rnti"]))
        mcs = int(float(row_dict["mcs_index"]))
        rv = int(float(row_dict["redundancy_version"]))
        tbs = int(float(row_dict["transport_block_size"]))
        nof_re = int(float(row_dict["nof_re"]))
    except (ValueError, KeyError, TypeError):
        return None
    return sfi, si, rnti, nof_re, mcs, rv, tbs


SFN_PERIOD = 1024  # 5G NR system_frame_index wraps every 1024 frames


# =========================
# per-(rnti, window) buffer + extractor
# =========================
class _WindowBuffer:
    __slots__ = ("rnti", "window_id", "window_start_tti", "rows")

    def __init__(self, rnti, window_id, window_start_tti):
        self.rnti = rnti
        self.window_id = window_id
        self.window_start_tti = window_start_tti
        self.rows = []


class StreamingFeatureExtractor:
    """
    Maintains one open buffer per active RNTI. Closes a window when either
    (a) a later-window slot arrives for that RNTI, or (b) the global latest
    TTI advances `idle_grace_tti` past the window's end (handles RNTIs that
    go silent — otherwise their tail window would never be emitted).
    """

    def __init__(self, window_span_tti=10000.0, idle_grace_tti=10000.0,
                 min_active=2):
        self.window_span_tti = window_span_tti
        self.idle_grace_tti = idle_grace_tti
        self.min_active = min_active
        self._anchors = {}
        self._open = {}
        self._latest_tti = -float("inf")

    def feed(self, tti, rnti, nof_prbs, mcs, rv, tbs):
        emitted = []
        if tti > self._latest_tti:
            self._latest_tti = tti

        if rnti not in self._anchors:
            self._anchors[rnti] = tti
        anchor = self._anchors[rnti]

        wid = int((tti - anchor) // self.window_span_tti)
        if wid < 0:
            return emitted

        cur = self._open.get(rnti)
        if cur is not None and cur.window_id != wid:
            feat = self._finalize(cur)
            if feat is not None:
                emitted.append(feat)
            del self._open[rnti]
            cur = None

        if cur is None:
            window_start = anchor + wid * self.window_span_tti
            cur = _WindowBuffer(rnti, wid, window_start)
            self._open[rnti] = cur

        cur.rows.append((tti, nof_prbs, mcs, rv, tbs))
        emitted.extend(self._sweep_idle())
        return emitted

    def flush_all(self):
        emitted = []
        for buf in self._open.values():
            feat = self._finalize(buf)
            if feat is not None:
                emitted.append(feat)
        self._open.clear()
        return emitted

    def _sweep_idle(self):
        emitted = []
        cutoff = self._latest_tti - self.idle_grace_tti
        stale = []
        for rnti, buf in self._open.items():
            if buf.window_start_tti + self.window_span_tti < cutoff:
                feat = self._finalize(buf)
                if feat is not None:
                    emitted.append(feat)
                stale.append(rnti)
        for rnti in stale:
            del self._open[rnti]
        return emitted

    def _finalize(self, buf):
        if len(buf.rows) < self.min_active:
            return None
        df = pd.DataFrame(
            buf.rows,
            columns=["tti", "nof_prbs", "mcs_1", "rv_1", "tbs_1"],
        )
        df["rnti"] = np.int32(buf.rnti)
        df = df[["tti", "rnti", "nof_prbs", "mcs_1", "rv_1", "tbs_1"]]
        df = df.sort_values(["rnti", "tti"], kind="mergesort").reset_index(drop=True)

        keep = pd.DataFrame({"rnti": [buf.rnti]})
        anchor_map = {buf.rnti: self._anchors[buf.rnti]}
        features = build_direction_features_per_window(
            df=df,
            filtered_rnti_stats=keep,
            suffix="dl",
            window_span_tti=self.window_span_tti,
            anchor_tti_map=anchor_map,
        )
        if features is None or len(features) == 0:
            return None
        feat = features.iloc[0].to_dict()
        feat["source_folder"] = "stream"
        # Attach raw slot rows so the orchestrator can keep them for the
        # subset of training windows it later picks as cluster
        # representatives. The orchestrator pops this key on receipt.
        feat["_slot_rows"] = buf.rows
        return feat


# =========================
# frozen training pipeline
# =========================
class _FrozenPipeline:
    """
    Mirror of clustering_5g.py's transforms (log → group-wise PCA →
    StandardScaler → KMeans → 2D PCA), but exposed as fit/transform_one so
    inference points can be projected through the same artifacts that were
    fit on the training batch.
    """

    LOG_COLS = [
        "tti_gap_mean_dl", "tti_gap_max_dl", "tti_gap_min_dl",
        "tti_gap_25_dl", "tti_gap_75_dl",
        "tbs_mean_dl", "tbs_min_dl", "tbs_max_dl", "tbs_25_dl", "tbs_75_dl",
        "avg_active_duration_tti_dl", "max_active_duration_tti_dl",
        "min_active_duration_tti_dl", "active_duration_25_tti_dl",
        "active_duration_75_tti_dl",
    ]

    GROUP_DEFS = {
        "mcs_1d_dl": [
            "mcs_mean_dl", "mcs_min_dl", "mcs_max_dl", "mcs_25_dl", "mcs_75_dl",
        ],
        "nof_prb_1d_dl": [
            "prb_mean_dl", "prb_min_dl", "prb_max_dl", "prb_25_dl", "prb_75_dl",
        ],
        "tbs_1d_dl": [
            "tbs_mean_dl", "tbs_min_dl", "tbs_max_dl", "tbs_25_dl", "tbs_75_dl",
            "active_throughput_dl",
        ],
        "tx_gap_1d_dl": [
            "tti_gap_mean_dl", "tti_gap_max_dl", "tti_gap_min_dl",
            "tti_gap_25_dl", "tti_gap_75_dl",
        ],
        "active_duration_1d_dl": [
            "avg_active_duration_tti_dl", "max_active_duration_tti_dl",
            "min_active_duration_tti_dl", "active_duration_25_tti_dl",
            "active_duration_75_tti_dl", "nof_active_segments_dl",
        ],
    }

    PASSTHROUGH_COLS = ["session_throughput_dl", "retx_rate_dl", "occur_freq_dl"]

    def __init__(self, k=4, random_state=0):
        self.k = k
        self.random_state = random_state
        self.group_scalers = {}
        self.group_pcas = {}
        self.scaler = None
        self.kmeans = None
        self.pca2d = None
        self._cluster_remap = None
        self._inverse_remap = None
        self.centers_pca = None

    @property
    def final_cols(self):
        return list(self.GROUP_DEFS.keys()) + self.PASSTHROUGH_COLS

    @property
    def all_input_cols(self):
        seen = set()
        cols = []
        for c in self.LOG_COLS + sum(self.GROUP_DEFS.values(), []) + self.PASSTHROUGH_COLS:
            if c not in seen:
                seen.add(c)
                cols.append(c)
        return cols

    def fit(self, features_df):
        df = features_df.copy()
        for c in self.LOG_COLS:
            df[c] = np.log1p(pd.to_numeric(df[c], errors="coerce"))

        reduced = {}
        for new_col, old_cols in self.GROUP_DEFS.items():
            block = df[old_cols].astype(np.float64).to_numpy()
            scaler = StandardScaler()
            scaled = scaler.fit_transform(block)
            pca = PCA(n_components=1)
            reduced[new_col] = pca.fit_transform(scaled).ravel()
            self.group_scalers[new_col] = scaler
            self.group_pcas[new_col] = pca

        for c in self.PASSTHROUGH_COLS:
            reduced[c] = pd.to_numeric(df[c], errors="coerce").to_numpy()

        X_df = pd.DataFrame(reduced)[self.final_cols].astype(np.float32)
        valid = np.isfinite(X_df.to_numpy()).all(axis=1)
        X = X_df.loc[valid].reset_index(drop=True).to_numpy()

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        self.kmeans = KMeans(
            n_clusters=self.k, random_state=self.random_state, n_init=20
        )
        labels_raw = self.kmeans.fit_predict(X_scaled)

        # Reorder cluster ids by ascending session_throughput so cluster
        # colors stay stable across runs (matches clustering_5g.py).
        centers_orig = self.scaler.inverse_transform(self.kmeans.cluster_centers_)
        centers_df = pd.DataFrame(centers_orig, columns=self.final_cols)
        order = np.argsort(centers_df["session_throughput_dl"].to_numpy())
        self._cluster_remap = order
        self._inverse_remap = {int(old): new for new, old in enumerate(order)}
        labels = np.array(
            [self._inverse_remap[int(x)] for x in labels_raw], dtype=np.int32
        )

        self.pca2d = PCA(n_components=2)
        X_pca = self.pca2d.fit_transform(X_scaled)
        self.centers_pca = self.pca2d.transform(self.kmeans.cluster_centers_[order])

        return labels, X_pca, valid

    def transform_one(self, feat):
        try:
            row = {c: float(feat[c]) for c in self.all_input_cols}
        except (KeyError, TypeError, ValueError):
            return None
        for c in self.LOG_COLS:
            row[c] = float(np.log1p(row[c]))

        reduced = {}
        for new_col, old_cols in self.GROUP_DEFS.items():
            block = np.array([[row[c] for c in old_cols]], dtype=np.float64)
            scaled = self.group_scalers[new_col].transform(block)
            reduced[new_col] = float(self.group_pcas[new_col].transform(scaled).ravel()[0])
        for c in self.PASSTHROUGH_COLS:
            reduced[c] = row[c]

        x = np.array([[reduced[c] for c in self.final_cols]], dtype=np.float32)
        if not np.isfinite(x).all():
            return None

        x_scaled = self.scaler.transform(x).astype(np.float32)
        cluster_raw = int(self.kmeans.predict(x_scaled)[0])
        cluster = self._inverse_remap[cluster_raw]
        pc = self.pca2d.transform(x_scaled).ravel()
        return cluster, float(pc[0]), float(pc[1])


# =========================
# orchestrator (integration surface for viz.py)
# =========================
class StreamingClustering:
    PHASE_TRAINING = "training"
    PHASE_INFERENCE = "inference"

    def __init__(self, train_threshold=200, k=4,
                 window_span_tti=10000.0, idle_grace_tti=10000.0,
                 min_active=2, max_inference_points=500):
        self.train_threshold = train_threshold
        self.k = k
        self._extractor = StreamingFeatureExtractor(
            window_span_tti=window_span_tti,
            idle_grace_tti=idle_grace_tti,
            min_active=min_active,
        )
        self._pipeline = _FrozenPipeline(k=k)
        self._phase = self.PHASE_TRAINING
        self._train_buffer = []
        self._train_slots = []  # parallel to _train_buffer, freed after fit

        self.training_points = np.zeros((0, 2), dtype=np.float32)
        self.training_labels = np.zeros((0,), dtype=np.int32)
        # One closed-polygon (n_vertices, 2) array per cluster, in PCA
        # space. None entries mean the hull was degenerate (<3 points or
        # collinear) and should be skipped at render time.
        self.cluster_hulls = []
        # Per-cluster representative window (closest-to-centroid in PCA-2D
        # space). Each entry is None or {"rel_tti", "mbps", "rnti"}, used by
        # render() to draw the data-rate inset plots. Shared axis ranges
        # across all reps are cached so all four insets render identical.
        self.cluster_representatives = []
        self.repr_xlim = None
        self.repr_ylim = None
        # Bounded ring buffer of (pc1, pc2, cluster, rnti, window_id). When
        # full, oldest points are evicted — keeps render cost O(N) and
        # memory bounded. Pass max_inference_points=None for unbounded.
        self.inference_points = deque(maxlen=max_inference_points)
        # Axis bounds captured at end of training and held fixed during
        # inference so streaming points can't rescale the view.
        self.xlim = None
        self.ylim = None

        # SFN unwrap state. The 5G system_frame_index wraps every 1024
        # frames (~10.24 s); we synthesize a monotonic TTI by counting
        # wraps globally (SFN is cell-wide, shared across all RNTIs).
        self._sfn_wraps = 0
        self._last_sfi = None

    @property
    def phase(self):
        return self._phase

    @property
    def n_train_collected(self):
        return len(self._train_buffer)

    @property
    def cluster_centers_pca(self):
        return self._pipeline.centers_pca

    def feed_csv_row(self, row_dict):
        parsed = _parse_csv_row(row_dict)
        if parsed is None:
            return
        sfi, si, rnti, nof_re, mcs, rv, tbs = parsed
        if self._last_sfi is not None and sfi < self._last_sfi - SFN_PERIOD // 2:
            self._sfn_wraps += 1
        self._last_sfi = sfi
        tti = ((self._sfn_wraps * SFN_PERIOD) + sfi) * 10.0 + si * SLOT_LEN_MS
        for feat in self._extractor.feed(tti, rnti, nof_re, mcs, rv, tbs):
            self._handle_new_feature(feat)

    def flush(self):
        for feat in self._extractor.flush_all():
            self._handle_new_feature(feat)

    def _handle_new_feature(self, feat):
        slot_rows = feat.pop("_slot_rows", None)
        if self._phase == self.PHASE_TRAINING:
            self._train_buffer.append(feat)
            self._train_slots.append(slot_rows)
            if len(self._train_buffer) >= self.train_threshold:
                self._fit_and_transition()
        else:
            self._project_one(feat)

    def _fit_and_transition(self):
        df = pd.DataFrame(self._train_buffer)
        labels, X_pca, valid_mask = self._pipeline.fit(df)
        self.training_points = X_pca.astype(np.float32)
        self.training_labels = labels.astype(np.int32)

        pad = 0.05
        x_min, x_max = float(X_pca[:, 0].min()), float(X_pca[:, 0].max())
        y_min, y_max = float(X_pca[:, 1].min()), float(X_pca[:, 1].max())
        x_pad = (x_max - x_min) * pad or 1.0
        y_pad = (y_max - y_min) * pad or 1.0
        self.xlim = (x_min - x_pad, x_max + x_pad)
        self.ylim = (y_min - y_pad, y_max + y_pad)

        self.cluster_hulls = []
        for cid in range(self.k):
            pts = X_pca[labels == cid]
            hull_pts = None
            if len(pts) >= 3:
                try:
                    hull = ConvexHull(pts)
                    hull_pts = pts[hull.vertices]
                except QhullError:
                    hull_pts = None
            self.cluster_hulls.append(hull_pts)

        self._compute_cluster_representatives(labels, X_pca, valid_mask)
        self._train_slots = []  # done with raw slots; release references

        self._phase = self.PHASE_INFERENCE
        print(
            f"[INFO] Training complete on {len(self._train_buffer)} feature "
            f"windows; clustered into k={self.k}. Switching to inference."
        )

    def _compute_cluster_representatives(self, labels, X_pca, valid_mask):
        valid_idx = np.where(valid_mask)[0]
        centers = self._pipeline.centers_pca
        self.cluster_representatives = []
        for cid in range(self.k):
            in_cluster = labels == cid
            if not in_cluster.any():
                self.cluster_representatives.append(None)
                continue
            pts = X_pca[in_cluster]
            d2 = ((pts - centers[cid]) ** 2).sum(axis=1)
            best_local = int(np.argmin(d2))
            train_idx = int(valid_idx[in_cluster][best_local])
            slots = self._train_slots[train_idx]
            if not slots:
                self.cluster_representatives.append(None)
                continue
            arr = np.asarray(slots, dtype=np.float64)
            ttis = arr[:, 0]
            tbs = arr[:, 4]
            self.cluster_representatives.append({
                "rel_tti": ttis - ttis.min(),
                # tbs bits per 0.5 ms slot → instantaneous Mbps = tbs * 2e-3
                "mbps": tbs * 2e-3,
                "rnti": int(self._train_buffer[train_idx].get("rnti", -1)),
            })

        nonempty = [r for r in self.cluster_representatives if r is not None]
        if nonempty:
            xmax = max(float(r["rel_tti"].max()) for r in nonempty)
            ymax = max(float(r["mbps"].max()) for r in nonempty)
            self.repr_xlim = (0.0, xmax * 1.05 if xmax > 0 else 1.0)
            self.repr_ylim = (0.0, ymax * 1.05 if ymax > 0 else 1.0)

    def _project_one(self, feat):
        out = self._pipeline.transform_one(feat)
        if out is None:
            return
        cluster, pc1, pc2 = out
        self.inference_points.append((
            pc1, pc2, cluster,
            int(feat.get("rnti", -1)),
            int(feat.get("window_id", -1)),
        ))

    # ------------------------------------------------------------------
    # offline pre-computation: force_fit + save + load
    # ------------------------------------------------------------------
    def force_fit(self):
        """Run the fit on whatever's in the training buffer right now,
        bypassing the train_threshold check. Used by the offline CLI to
        cluster a complete CSV in one shot."""
        if self._phase != self.PHASE_TRAINING:
            return
        if len(self._train_buffer) < self.k:
            raise RuntimeError(
                f"Need at least k={self.k} feature windows to fit; "
                f"only {len(self._train_buffer)} were collected."
            )
        self._fit_and_transition()

    def save(self, path):
        """Pickle the trained pipeline + the data needed to render the
        inference plot (training scatter + cluster centroid representatives
        + axis bounds). Must be called after a fit (i.e., in inference
        phase)."""
        if self._phase != self.PHASE_INFERENCE:
            raise RuntimeError(
                "Cannot save: pipeline has not been fit yet."
            )
        pipe = self._pipeline
        state = {
            "version": CLUSTER_DEFS_VERSION,
            "k": self.k,
            "pipeline": {
                "group_scalers": pipe.group_scalers,
                "group_pcas": pipe.group_pcas,
                "scaler": pipe.scaler,
                "kmeans": pipe.kmeans,
                "pca2d": pipe.pca2d,
                "cluster_remap": pipe._cluster_remap,
                "centers_pca": pipe.centers_pca,
            },
            "training_points": np.asarray(self.training_points),
            "training_labels": np.asarray(self.training_labels),
            "xlim": self.xlim,
            "ylim": self.ylim,
            "cluster_representatives": self.cluster_representatives,
            "repr_xlim": self.repr_xlim,
            "repr_ylim": self.repr_ylim,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path, *, max_inference_points=500,
             window_span_tti=10000.0, idle_grace_tti=10000.0,
             min_active=2):
        """Load a previously-saved cluster defs file and return a new
        StreamingClustering pre-configured for inference. New rows can be
        fed via feed_csv_row() exactly as with a freshly-trained instance."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        version = state.get("version")
        if version != CLUSTER_DEFS_VERSION:
            raise ValueError(
                f"Unsupported cluster defs version: {version!r} "
                f"(expected {CLUSTER_DEFS_VERSION})"
            )

        sc = cls(
            train_threshold=1,  # unused once we set phase to INFERENCE
            k=state["k"],
            window_span_tti=window_span_tti,
            idle_grace_tti=idle_grace_tti,
            min_active=min_active,
            max_inference_points=max_inference_points,
        )

        pipe = sc._pipeline
        pstate = state["pipeline"]
        pipe.group_scalers = pstate["group_scalers"]
        pipe.group_pcas = pstate["group_pcas"]
        pipe.scaler = pstate["scaler"]
        pipe.kmeans = pstate["kmeans"]
        pipe.pca2d = pstate["pca2d"]
        pipe._cluster_remap = pstate["cluster_remap"]
        pipe._inverse_remap = {
            int(old): new for new, old in enumerate(pipe._cluster_remap)
        }
        pipe.centers_pca = pstate["centers_pca"]

        sc.training_points = state["training_points"]
        sc.training_labels = state["training_labels"]
        _xmin, _xmax = state["xlim"]
        sc.xlim = (_xmin * .7, _xmax * 0.4)
        _ymin, _ymax = state["ylim"]
        sc.ylim = (_ymin, _ymax * 0.5)
        sc.cluster_representatives = state["cluster_representatives"]
        sc.repr_xlim = state["repr_xlim"]
        sc.repr_ylim = state["repr_ylim"]
        sc._phase = cls.PHASE_INFERENCE
        return sc


# =========================
# layout + rendering
# =========================
#
# Rendering uses *persistent* artists: setup_layout() creates every
# scatter / vline / text artist once (with empty data and visible=False),
# and render() only mutates them via set_offsets / set_text /
# set_visible. We never call ax.clear() during the live loop. This makes
# the pane safe to embed alongside blit-based panes (the host can mark
# our artists animated=True and draw them each blit tick — no forced
# canvas redraws, no flash on the rest of the figure).


def setup_layout(main_ax, insets, header_ax, k=4, *, animated=True):
    """
    Configure static styling on the given axes and create the persistent
    animated artists the render() function will mutate. `header_ax` is
    expected to be a frame-less axes (we call set_axis_off() on it) used
    only to host the "Cluster centroid data rates (Mbps)" caption — having
    a parent axes lets blit draw it via ax.draw_artist().

    `animated` controls whether the artists are marked animated=True. Use
    True for blit-based hosts (viz.py); False for the standalone interactive
    driver where artists need to be drawn during canvas.draw().
    """
    main_ax.set_xticks([])
    main_ax.set_yticks([])
    main_ax.set_title("Application Traffic Clustering", fontsize=20)

    header_ax.set_axis_off()
    header = header_ax.text(
        0.5, 0.5, "Cluster centroid data rates (Mbps)",
        transform=header_ax.transAxes,
        ha="center", va="center",
        fontsize=10, weight="bold", color="0.2",
        animated=animated,
    )
    header.set_visible(False)

    cmap = mpl.colormaps["tab10"]

    training_overlay = main_ax.text(
        0.5, 0.5, "",
        transform=main_ax.transAxes,
        ha="center", va="center",
        fontsize=28, weight="bold", color="0.3",
        animated=animated,
    )
    training_overlay.set_visible(False)

    training_scatter = main_ax.scatter(
        [], [], s=10, alpha=0.01, rasterized=True, animated=animated,
    )
    training_scatter.set_visible(False)

    inference_scatter = main_ax.scatter(
        [], [], s=22, alpha=0.9, edgecolors="black", linewidths=0.3,
        animated=animated,
    )
    inference_scatter.set_visible(False)

    centers_scatter = main_ax.scatter(
        [], [], c="black", marker="x", s=60, linewidths=2, animated=animated,
    )
    centers_scatter.set_visible(False)

    centers_labels = []
    # centers_annotations = ["Idle", "Poor signal", "Bursty", ""]
    for cid in range(k):
        label = main_ax.text(
            0, 0, f"  C{cid}",
            fontsize=12, weight="bold", color="black",
            animated=animated,
        )
        label.set_visible(False)
        centers_labels.append(label)

    # Axis-meaning hints. PC1/PC2 sign flips between fits in principle, but
    # with random_state pinned the directions are stable; the X-axis labels
    # are static. The Y-axis label's arrow direction is set in render()
    # based on whether c3 (highest throughput) sits above or below c0.
    arrow_color = "0.35"
    arrow_x_retx = main_ax.text(
        0.02, 0.06, "← worse signal quality",
        transform=main_ax.transAxes, ha="left", va="bottom",
        fontsize=9, color=arrow_color, animated=animated,
    )
    arrow_x_retx.set_visible(False)
    arrow_x_cont = main_ax.text(
        0.32, 0.02, "more continuous →",
        transform=main_ax.transAxes, ha="left", va="bottom",
        fontsize=9, color=arrow_color, animated=animated,
    )
    arrow_x_cont.set_visible(False)
    arrow_y_throughput = main_ax.text(
        0.71, 0.77, "↑ higher throughput",
        transform=main_ax.transAxes, ha="left", va="top",
        fontsize=9, color=arrow_color, animated=animated,
    )
    arrow_y_throughput.set_visible(False)

    inset_artists = []
    for cid, sub in enumerate(insets):
        color = cmap(cid)
        sub.set_facecolor((1, 1, 1, 0.85))
        sub.set_title(f"C{cid}", fontsize=9, color=color, pad=1)
        sub.set_xticks([])
        sub.tick_params(axis="x", length=0)
        sub.tick_params(axis="y", labelsize=6, length=2, pad=1)
        sub.grid(True, linestyle=":", alpha=0.4)
        # Pin a non-negative default so the y-axis ticks captured into the
        # blit background are sane even before any reps load (empty axes
        # otherwise default to (-0.05, 0.05), which looked like data could
        # be negative). Real bounds get applied later from sc.repr_ylim.
        sub.set_ylim(0, 1)
        for spine in sub.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(1.0)

        vlines = LineCollection(
            [], colors=[color], linewidth=0.6, alpha=0.7, animated=animated,
        )
        sub.add_collection(vlines)
        vlines.set_visible(False)

        scatter = sub.scatter([], [], s=4, color=color, animated=animated)
        scatter.set_visible(False)

        inset_artists.append({"vlines": vlines, "scatter": scatter})

    artists = {
        "training_overlay": training_overlay,
        "training_scatter": training_scatter,
        "inference_scatter": inference_scatter,
        "centers_scatter": centers_scatter,
        "centers_labels": centers_labels,
        "insets": inset_artists,
        "arrow_x_retx": arrow_x_retx,
        "arrow_x_cont": arrow_x_cont,
        "arrow_y_throughput": arrow_y_throughput,
    }

    flat = [
        training_overlay,
        training_scatter,
        inference_scatter,
        centers_scatter,
        *centers_labels,
        header,
        arrow_x_retx,
        arrow_x_cont,
        arrow_y_throughput,
    ]
    for ia in inset_artists:
        flat.append(ia["vlines"])
        flat.append(ia["scatter"])

    return {
        "main": main_ax,
        "insets": insets,
        "header_ax": header_ax,
        "header": header,
        "artists": artists,
        "all_animated_artists": flat,
        # render() uses this to apply xlim/ylim only once (when sc.xlim
        # first becomes available), avoiding redundant calls that mark the
        # axes stale on every tick.
        "_main_lims_applied": False,
        "_repr_lims_applied": False,
    }


def render(layout, sc):
    arts = layout["artists"]
    main_ax = layout["main"]
    insets = layout["insets"]
    header = layout["header"]

    if sc.phase == StreamingClustering.PHASE_TRAINING:
        arts["training_overlay"].set_text(
            f"Training\n{sc.n_train_collected} / {sc.train_threshold}\n"
            f"feature windows"
        )
        arts["training_overlay"].set_visible(True)
        arts["training_scatter"].set_visible(False)
        arts["inference_scatter"].set_visible(False)
        arts["centers_scatter"].set_visible(False)
        for label in arts["centers_labels"]:
            label.set_visible(False)
        for ia in arts["insets"]:
            ia["vlines"].set_visible(False)
            ia["scatter"].set_visible(False)
        header.set_visible(False)
        arts["arrow_x_retx"].set_visible(False)
        arts["arrow_x_cont"].set_visible(False)
        arts["arrow_y_throughput"].set_visible(False)
        return

    arts["training_overlay"].set_visible(False)
    arts["arrow_x_retx"].set_visible(True)
    arts["arrow_x_cont"].set_visible(True)
    arts["arrow_y_throughput"].set_visible(True)

    if sc.xlim is not None and not layout["_main_lims_applied"]:
        main_ax.set_xlim(sc.xlim)
        main_ax.set_ylim(sc.ylim)
        layout["_main_lims_applied"] = True

    cmap = mpl.colormaps["tab10"]

    if len(sc.training_points) > 0:
        arts["training_scatter"].set_offsets(sc.training_points)
        arts["training_scatter"].set_facecolors(
            [cmap(int(c)) for c in sc.training_labels]
        )
        arts["training_scatter"].set_visible(True)

    if sc.inference_points:
        pts = np.array([(p[0], p[1]) for p in sc.inference_points],
                       dtype=np.float32)
        arts["inference_scatter"].set_offsets(pts)
        arts["inference_scatter"].set_facecolors(
            [cmap(int(p[2])) for p in sc.inference_points]
        )
        arts["inference_scatter"].set_visible(True)
    else:
        arts["inference_scatter"].set_visible(False)

    centers = sc.cluster_centers_pca
    if centers is not None:
        arts["centers_scatter"].set_offsets(centers)
        arts["centers_scatter"].set_visible(True)
        for cid, label in enumerate(arts["centers_labels"]):
            if cid < len(centers):
                label.set_position((centers[cid, 0], centers[cid, 1]))
                label.set_visible(True)
            else:
                label.set_visible(False)
        # Y-axis arrow points toward the higher-throughput end (c3 vs c0).
        if len(centers) >= sc.k:
            up = centers[sc.k - 1, 1] >= centers[0, 1]
            arts["arrow_y_throughput"].set_text(
                "↑ higher throughput" if up else "↓ higher throughput"
            )

    has_reps = bool(sc.cluster_representatives)
    header.set_visible(has_reps)
    if not has_reps:
        for ia in arts["insets"]:
            ia["vlines"].set_visible(False)
            ia["scatter"].set_visible(False)
        return

    if sc.repr_xlim is not None and not layout["_repr_lims_applied"]:
        for sub in insets:
            sub.set_xlim(sc.repr_xlim)
            sub.set_ylim(sc.repr_ylim)
        layout["_repr_lims_applied"] = True

    for cid, ia in enumerate(arts["insets"]):
        rep = (sc.cluster_representatives[cid]
               if cid < len(sc.cluster_representatives) else None)
        if rep is None:
            ia["vlines"].set_visible(False)
            ia["scatter"].set_visible(False)
            continue
        rel_tti = rep["rel_tti"]
        mbps = rep["mbps"]
        n = len(rel_tti)
        segments = np.zeros((n, 2, 2))
        segments[:, 0, 0] = rel_tti
        segments[:, 0, 1] = 0.0
        segments[:, 1, 0] = rel_tti
        segments[:, 1, 1] = mbps
        ia["vlines"].set_segments(segments)
        ia["vlines"].set_visible(True)

        ia["scatter"].set_offsets(np.column_stack([rel_tti, mbps]))
        ia["scatter"].set_visible(True)


# =========================
# offline clustering CLI
# =========================
def main(csv_path, output_path, *, k=4, max_rows=None):
    """Read up to `max_rows` rows from `csv_path` (or the whole file if
    `max_rows` is None), run the streaming pipeline to completion, and
    pickle the trained pipeline + plot data to `output_path` so that
    viz.py can load it via `--cluster-defs`."""
    # Set the threshold large so feed() never auto-fits mid-stream — we
    # want to fit on every available window once we stop reading.
    sc = StreamingClustering(train_threshold=10**9, k=k)

    n_rows = 0
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if max_rows is not None and n_rows >= max_rows:
                break
            sc.feed_csv_row(row)
            n_rows += 1
    sc.flush()

    limit_str = f" (limit {max_rows})" if max_rows is not None else ""
    print(f"[INFO] Read {n_rows} rows{limit_str} from {csv_path}; "
          f"collected {sc.n_train_collected} feature windows")
    sc.force_fit()

    sizes = {cid: int((sc.training_labels == cid).sum()) for cid in range(k)}
    print(f"[INFO] Cluster sizes: {sizes}")
    sc.save(output_path)
    print(f"[INFO] Saved cluster defs to {output_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Pre-compute streaming-clustering definitions from a "
                    "DCI CSV. The output file can be loaded by viz.py "
                    "via --cluster-defs to skip online training.",
    )
    ap.add_argument("input",
                    help="DCI CSV (must contain the columns required by "
                         "generate_5g_feature.CSV_COLS)")
    ap.add_argument("output",
                    help="Output cluster defs file (pickle)")
    ap.add_argument("-n", "--max-rows", type=int, default=None,
                    help="Stop after reading N CSV rows (excluding the "
                         "header). Useful for sampling the head of a "
                         "long log instead of clustering the whole file.")
    args = ap.parse_args()
    main(args.input, args.output, max_rows=args.max_rows)
