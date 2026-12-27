#!/usr/bin/env python3
"""Live NR-Scope visualization.

Usage:
    viz.py <a.tmp.csv> <a_rach.tmp.csv>

Layout (3x3 grid; bottom row spans all columns):
    [Active RNTIs | Count] [Uplink rates] [Downlink rates]
    [App clustering      ] [Uplink quality] [Downlink quality]
    [               Scheduler                               ]

The app clustering pane is disabled by default; set VIZ_CLUSTERING=1 to
enable it. When disabled, the two quality panes split the middle row.

VIZ_THEME=dark switches to a night look: dark plots and window chrome. The
Scan map's basemap and the web page in the browser pane keep their colors.

With a Qt backend, tabs in the top-left corner switch between Monitor mode
(above) and Scan mode: cell-search histograms above a cell map on the left
half, and an embedded browser showing VIZ_SCAN_URL on the right half.
Monitor panes keep ingesting while Scan is shown, but are not drawn. Scan
mode reads the cellscout JSONL given by --cellscout (from the start, then
tail-read as it grows); the map's located cells come from running it through
cellscout_scm_exporter.py and a cached Google geolocation lookup (scm_feed.py).

`Pipeline` only polls the two CSVs and parses rows into `DciRow`/`RachRow`
events. The per-tick `TickContext` exposes those events plus `now` (latest
timestamp seen). Each `Pane` owns whatever derived state it needs (active
set, bucket histograms, MCS deques, …) and ingests events itself. Some
duplication across panes is accepted for now in exchange for self-contained
panes; helpers can be extracted later if it becomes painful.
"""

import argparse
import html
import importlib
import shlex
import json
import math
import re
import signal
import atexit
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Deque, Dict, List, Optional, TextIO, Tuple

import matplotlib
import numpy as np

# Allow backend experiments (for example QtAgg vs TkAgg) without code edits.
if os.environ.get("VIZ_HEADLESS") == "1":
    matplotlib.use("Agg")
else:
    matplotlib.use(os.environ.get("VIZ_MPL_BACKEND", "QtAgg"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox, blended_transform_factory  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

from basemap import (CACHE_DIR, REPO_DIR, Extent, fetch_basemap, merc_scale,  # noqa: E402
                     mute_tiles, obscure_tiles, to_merc)
from scm_feed import DEFAULT_API_KEY_FILE, ScmFeed  # noqa: E402
from replay_control import FAST_FORWARD_SIGNAL  # noqa: E402
import cellscout_scm_exporter as scm_exporter  # noqa: E402

# The clustering pane is off by default; VIZ_CLUSTERING=1 turns it back on.
# Its module (sklearn/scipy/pandas) is only imported when enabled.
ENABLE_CLUSTERING = os.environ.get("VIZ_CLUSTERING") == "1"

if ENABLE_CLUSTERING:
    from streaming_clustering_5g import (  # noqa: E402
        StreamingClustering,
        render as sc_render,
        setup_layout as sc_setup_layout,
    )

ACTIVE_TIMEOUT_S = 5.0
REDRAW_INTERVAL_MS = int(os.environ.get("VIZ_REDRAW_MS", "33"))
RATE_BUCKET_S = 0.2          # 200 ms aggregation buckets (shared bucket grid)
DISPLAY_WINDOW_S = 30.0      # plot time window

# Feature windows the clustering pane collects before fitting. On the sample
# DCI log, 300 takes ~220 s of replay; VIZ_CLUSTER_TRAIN=50 takes ~60 s.
N_CLUSTER_SAMPLES = int(os.environ.get("VIZ_CLUSTER_TRAIN", "300"))
# When opening a CSV that may already contain a long history, back up
# enough bytes from EOF that the clustering pane gets ~N_CLUSTER_SAMPLES
# warm-up windows from the tail of the pre-existing log before live
# tailing kicks in. The "bytes per sample" estimate is rough — a sample
# is one closed (rnti, 10 s window) feature vector, observed at ~5 KB on
# the test CSV; we double it for headroom on sparser traffic. Bump
# BYTES_PER_CLUSTER_SAMPLE if a deployment is more sparse than expected.
# CsvTail clamps the seek to the start of data for short files.
# With clustering disabled there is no warm-up: tailing starts at EOF.
BYTES_PER_CLUSTER_SAMPLE = 30 * 1024
CSV_TAIL_SEEK_BYTES = (N_CLUSTER_SAMPLES * BYTES_PER_CLUSTER_SAMPLE
                       if ENABLE_CLUSTERING else 0)

TITLE_FONT_SIZE = 14       # pane titles, Monitor and Scan
COUNTS_FONT_SIZE = 13      # Scan mode's count line
TAB_FONT_SIZE = 15         # Monitor/Scan tabs

def _load_viz_config() -> dict:
    """Load optional local config (viz.config.json in repo root, or VIZ_CONFIG).
    Missing file is normal on a fresh checkout; unreadable JSON prints a warning."""
    path = os.environ.get("VIZ_CONFIG", os.path.join(REPO_DIR, "viz.config.json"))
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        print(f"viz: ignoring unreadable config {path} ({e})", file=sys.stderr)
        return {}


VIZ_CONFIG = _load_viz_config()
_BRAND_CFG = VIZ_CONFIG.get("branding") if isinstance(VIZ_CONFIG.get("branding"), dict) else {}

# The header above the tabs: "<HEADER_TITLE> — <the mode's HEADER_MODE_NAMES>",
# and HEADER_DESCRIPTION under it. Font sizes in points, like the ones above.
HEADER_TITLE = _BRAND_CFG.get("title") or "NR-Scope Visualizer"
HEADER_MODE_NAMES = ("Cell Monitor", "Cell Scan")   # Monitor, Scan
HEADER_DESCRIPTION = _BRAND_CFG.get(
    "description",
    "NR-Scope is a real-time 5G monitoring tool. It identifies and decodes over-the-air control messages, independently from base stations and UEs, to identify cells and provide fine-grained traffic telemetry.",
)
HEADER_TITLE_FONT_SIZE = 40
HEADER_DESCRIPTION_FONT_SIZE = 12
# Optional branding right after the title: configured via viz.config.json
# ("branding": {"images": [...], "text": "..."}) or VIZ_BRAND_IMAGES / VIZ_BRAND_TEXT.
_env_brand_imgs = os.environ.get("VIZ_BRAND_IMAGES")
if _env_brand_imgs is not None:
    HEADER_BRAND_IMAGES = tuple(p.strip() for p in _env_brand_imgs.split(",") if p.strip())
else:
    HEADER_BRAND_IMAGES = tuple(_BRAND_CFG.get("images") or ())
HEADER_BRAND_IMAGE_PX = 64
HEADER_BRAND_TEXT = os.environ.get("VIZ_BRAND_TEXT", _BRAND_CFG.get("text") or "")
HEADER_BRAND_FONT_SIZE = 14
# The mode label right of the tabs, from the Source shown: {place} is the
# part of its menu label before " (" (e.g. "Princeton" from "Princeton
# (live)"), and a live source adds " (Live)". Without a known source, the
# runner's --cell/--location label.
MODE_LABELS = ("Single-cell monitoring [{place}]", "Cell scanning [{place}]")
MODE_LABEL_FONT_SIZE = 16   # (the button row after it must fit at 65%)
# The header's mode name on the Combined page (both modes at once).
HEADER_COMBINED_NAME = "Cell Monitor & Scan"
# Combined page: the share of its width for Monitor (the rest is Scan's), and
# of Scan's height for its cell-search panes (the rest: map and table).
COMBINED_MONITOR_WIDTH = 0.5
COMBINED_SCAN_TOP = 0.45

# Page shown by the embedded browser in Scan mode.
SCAN_URL = os.environ.get("VIZ_SCAN_URL", "")


# Scan traces the Source menu offers: (label, cellscout cells JSONL, candidates
# JSONL), one per folder in data/scan/ (see scan_traces). Loading one replaces
# the Scan replay (VIZ_SCAN_REPLAY_PID) with replay_jsonl.py on it, into the
# same --cellscout/--candidates files, at VIZ_SCAN_SPEED, looping after holding
# its end for VIZ_SCAN_LOOP_HOLD seconds. The runners set VIZ_SCAN_INPUTS
# ("cells,candidates") to the trace they started with, so the menu can tick it.
SCAN_TRACES_DIR = os.path.join("data", "scan")   # in the repo
SCAN_LABEL_FILE = "label.txt"


def scan_traces() -> Tuple[Tuple[str, str, str], ...]:
    """The Scan traces in SCAN_TRACES_DIR: each folder holding one *.jsonl
    with "candidates" in its name and one other with "cells" in its name.
    Its label is the first line of the folder's label.txt if it has one,
    else the folder's name and the date of its first cell, e.g.
    "umbt (10/11/2026)". Paths are relative to the repo."""
    traces = []
    root = os.path.join(REPO_DIR, SCAN_TRACES_DIR)
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else ():
        folder = os.path.join(root, name)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder) if f.endswith(".jsonl"))
        cands = [f for f in files if "candidates" in f]
        cells = [f for f in files if "cells" in f and "candidates" not in f]
        if len(cands) != 1 or len(cells) != 1:
            if files:
                print(f"viz: skipping Scan trace {folder}: wants one *cells*.jsonl and one "
                      f"*candidates*.jsonl, found {cells} and {cands}", file=sys.stderr)
            continue
        cells_path = os.path.join(SCAN_TRACES_DIR, name, cells[0])
        label = name
        try:
            with open(os.path.join(folder, SCAN_LABEL_FILE)) as f:
                label = f.readline().strip() or name
        except FileNotFoundError:
            try:
                with open(os.path.join(REPO_DIR, cells_path)) as f:
                    ts = json.loads(f.readline())["ts_utc"]
                day = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone()
                label = f"{name} ({day.month}/{day.day}/{day.year})"
            except (OSError, ValueError, KeyError, TypeError):
                pass
        traces.append((label, cells_path, os.path.join(SCAN_TRACES_DIR, name, cands[0])))
    return tuple(traces)


SCAN_TRACES = scan_traces()
SCAN_SPEED = os.environ.get("VIZ_SCAN_SPEED", "1")
SCAN_LOOP_HOLD_S = os.environ.get("VIZ_SCAN_LOOP_HOLD", "60")   # its end held this long before looping
REPLAY_JSONL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_jsonl.py")
# ... and live cellscout scan loops (cmd.sh bg scanloop), one pass at a time,
# followed by follow_scanloop.py: SCAN_LIVE_SOURCES, below LiveHost.
FOLLOW_SCANLOOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "follow_scanloop.py")

# Monitor sources the Monitor Source menu offers: recorded traces discovered
# from data/monitor/<name>/ (each holding monitor.csv, monitor_rach.csv, and
# optionally ssb_track.csv / monitor_ssb.csv and label.txt), plus any live
# NR-Scope hosts configured via viz.config.json or VIZ_LIVE_REMOTE / VIZ_LOCAL_REPO.
MONITOR_TRACES_DIR = os.path.join("data", "monitor")
MONITOR_LABEL_FILE = "label.txt"


def monitor_traces() -> Tuple[Tuple[str, str, str, Optional[str]], ...]:
    """Discover Monitor traces under MONITOR_TRACES_DIR."""
    traces = []
    root = os.path.join(REPO_DIR, MONITOR_TRACES_DIR)
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else ():
        folder = os.path.join(root, name)
        if not os.path.isdir(folder):
            continue
        dci = os.path.join(folder, "monitor.csv")
        rach = os.path.join(folder, "monitor_rach.csv")
        if not (os.path.isfile(dci) and os.path.isfile(rach)):
            continue
        ssb = None
        for cand in ("ssb_track.csv", "monitor_ssb.csv"):
            if os.path.isfile(os.path.join(folder, cand)):
                ssb = os.path.join(MONITOR_TRACES_DIR, name, cand)
                break
        label = name
        try:
            with open(os.path.join(folder, MONITOR_LABEL_FILE)) as f:
                label = f.readline().strip() or name
        except FileNotFoundError:
            pass
        traces.append((
            label,
            os.path.join(MONITOR_TRACES_DIR, name, "monitor.csv"),
            os.path.join(MONITOR_TRACES_DIR, name, "monitor_rach.csv"),
            ssb,
        ))
    return tuple(traces)


MONITOR_TRACES = monitor_traces()
MONITOR_SPEED = os.environ.get("VIZ_MONITOR_SPEED", "1")
REPLAY_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay.py")


@dataclass(frozen=True)
class LiveHost:
    """A machine with a cellscout checkout whose background runs (cmd.sh bg)
    a live source follows: over ssh (remote), or this one (remote None)."""
    name: str                # for messages, e.g. "remote" or "this machine"
    remote: Optional[str]    # ssh destination; None: this machine
    repo: str                # the cellscout checkout (~ expanded on that machine)
    # Picking a live source here while another kind of run is active offers
    # to stop that run and start this one.
    can_replace: bool = False

    def command(self, command: str) -> List[str]:
        """argv running the shell command there, never prompting."""
        if self.remote is None:
            return ["bash", "-c", command]
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.remote, command]


def _load_live_sources() -> Tuple[
    Optional[LiveHost],
    Tuple[Tuple[str, LiveHost, str], ...],
    Tuple[Tuple[str, LiveHost, str], ...],
]:
    """Build (default_remote_host, scan_live_sources, monitor_live_sources)
    from viz.config.json ("live_hosts") and/or VIZ_LIVE_REMOTE / VIZ_LOCAL_REPO."""
    scan_sources: List[Tuple[str, LiveHost, str]] = []
    monitor_sources: List[Tuple[str, LiveHost, str]] = []
    default_remote: Optional[LiveHost] = None

    cfg_hosts = VIZ_CONFIG.get("live_hosts")
    if isinstance(cfg_hosts, list) and cfg_hosts:
        for entry in cfg_hosts:
            if not isinstance(entry, dict):
                continue
            remote = entry.get("remote") or None
            repo = entry.get("repo") or ("~/cellscout" if remote else os.path.join(os.path.dirname(REPO_DIR), "cellscout"))
            if remote is None:
                repo = os.path.abspath(os.path.join(REPO_DIR, os.path.expanduser(repo)))
            name = entry.get("name") or (remote.split("@")[-1] if remote else "this machine")
            label = entry.get("label") or (f"{name} (live)" if remote else "Current location (live)")
            host = LiveHost(name, remote, repo, can_replace=bool(entry.get("can_replace", remote is None)))
            if default_remote is None and remote is not None:
                default_remote = host
            scan_sources.append((label, host, entry.get("scan_config") or ""))
            monitor_sources.append((label, host, entry.get("monitor_config") or ""))
    else:
        env_remote = os.environ.get("VIZ_LIVE_REMOTE", "").strip()
        if env_remote:
            env_repo = os.environ.get("VIZ_LIVE_REPO", "~/cellscout")
            host_name = env_remote.split("@")[-1]
            host = LiveHost(host_name, env_remote, env_repo)
            default_remote = host
            scan_sources.append((f"{host_name} (live)", host, os.environ.get("VIZ_REMOTE_SCAN_CONFIG", "")))
            monitor_sources.append((f"{host_name} (live)", host, os.environ.get("VIZ_REMOTE_MONITOR_CONFIG", "")))
        env_local = os.environ.get("VIZ_LOCAL_REPO", "").strip()
        default_local = os.path.join(os.path.dirname(REPO_DIR), "cellscout")
        local_repo = env_local or (default_local if os.path.isdir(default_local) else "")
        if local_repo:
            local_host = LiveHost("this machine", None, os.path.expanduser(local_repo), can_replace=True)
            scan_sources.append(("Current location (live)", local_host, os.environ.get("VIZ_LOCAL_SCAN_CONFIG", "")))
            monitor_sources.append(("Current location (live)", local_host, os.environ.get("VIZ_LOCAL_MONITOR_CONFIG", "")))

    if default_remote is None and monitor_sources:
        default_remote = monitor_sources[0][1]
    return default_remote, tuple(scan_sources), tuple(monitor_sources)


DEFAULT_LIVE_HOST, SCAN_LIVE_SOURCES, MONITOR_LIVE_SOURCES = _load_live_sources()
MONITOR_LIVE_LABEL = MONITOR_LIVE_SOURCES[0][0] if MONITOR_LIVE_SOURCES else None
# A live run's SSB log: monitor_ssb.csv (newer NR-Scope), else ssb_track.csv.
LIVE_SSB_NAMES = ("monitor_ssb.csv", "ssb_track.csv")

# Upload config (endpoint URL and dedup window) for "Export to ZMS"
# (run_replay.sh/run_live.sh --realscm: scm_config/scm.config). Without one,
# Export to ZMS saves the records to a file instead (it asks where). The upload
# database (the exporter's default, in cache/) is shared with the
# exporter's --upload runs.
SCM_CONFIG_PATH = os.environ.get("VIZ_SCM_CONFIG") or None
SCM_UPLOAD_DB = scm_exporter.DEFAULT_DB

# Carrier names and colors for Scan mode.
CARRIERS = {(310, 260): "T-Mobile", (310, 410): "AT&T", (311, 480): "Verizon"}
OPERATOR_COLORS = {"AT&T": "#2a78d6", "T-Mobile": "#eb6834", "Verizon": "#1baf7a"}
OTHER_OPERATOR_COLOR = "#8c8a85"


class Anonymizer:
    """Anonymize mode for Scan mode's panes. `on` is read when they render;
    they subscribe() to be told when it flips, to redraw. Operators get
    stand-in names A, B, C, ... in the order they're first seen, and colors
    by letter, since the carrier colors would give the names away (so the
    palette shares no color with OPERATOR_COLORS)."""

    PALETTE = ("#7a5cd6", "#14a3a3", "#d4a017", "#d6457a", "#5b8c2a", "#8c5b3a")

    def __init__(self):
        self.on = False
        self._aliases: Dict[str, str] = {}
        self._listeners: List = []

    def subscribe(self, callback) -> None:
        self._listeners.append(callback)

    def unsubscribe(self, owner) -> None:
        """Drop the callbacks bound to owner (a pane being replaced)."""
        self._listeners = [cb for cb in self._listeners if getattr(cb, "__self__", None) is not owner]

    def set(self, on: bool) -> None:
        if on != self.on:
            self.on = on
            for callback in self._listeners:
                callback()

    @staticmethod
    def _letter(n: int) -> str:
        return chr(ord("A") + n % 26) + ("" if n < 26 else str(n // 26))

    def alias(self, operator: str) -> str:
        """The operator's stand-in letter (assigned on first call)."""
        if operator not in self._aliases:
            self._aliases[operator] = self._letter(len(self._aliases))
        return self._aliases[operator]

    def aliases(self) -> Dict[str, str]:
        """The stand-in letters assigned so far, by operator."""
        return dict(self._aliases)

    def letters(self, minimum: int) -> List[str]:
        """Stand-in letters in order: those assigned so far, padded to minimum."""
        return [self._letter(n) for n in range(max(minimum, len(self._aliases)))]

    def letter_color(self, letter: str) -> str:
        n = ord(letter[0]) - ord("A") + 26 * int(letter[1:] or 0)
        return self.PALETTE[n % len(self.PALETTE)]

    def color(self, operator: str) -> str:
        if self.on:
            return self.letter_color(self.alias(operator))
        return OPERATOR_COLORS.get(operator, OTHER_OPERATOR_COLOR)


ANONYMIZER = Anonymizer()

# Colors that change with VIZ_THEME. Everything else (carrier colors, RNTI
# palette, retransmission red, ...) reads on both backgrounds.
THEMES = {
    "light": {
        "bg": "white", "fg": "black", "edge": "black",
        "trace": "lightgray",       # polar-plot trails
        "unknown": "#cfcdc8",       # "Unknown" operator bars
    },
    "dark": {
        "bg": "#16181c", "fg": "#e6e6e3", "edge": "#9a9a96",
        "trace": "#5c5f66",
        "unknown": "#6b6a66",
    },
}
THEME_NAME = os.environ.get("VIZ_THEME", "light")
if THEME_NAME not in THEMES:
    print(f"unknown VIZ_THEME {THEME_NAME!r}; using light", file=sys.stderr)
    THEME_NAME = "light"
THEME = THEMES[THEME_NAME]
if THEME_NAME == "dark":
    plt.style.use("dark_background")
    matplotlib.rcParams.update({
        "figure.facecolor": THEME["bg"], "axes.facecolor": THEME["bg"],
        "savefig.facecolor": THEME["bg"], "axes.edgecolor": THEME["edge"],
        "text.color": THEME["fg"], "axes.labelcolor": THEME["fg"],
        "xtick.color": THEME["fg"], "ytick.color": THEME["fg"],
        "grid.color": THEME["edge"], "legend.facecolor": THEME["bg"],
    })


class RuntimeProfiler:
    """Opt-in lightweight wall-clock profiler for frame/pane timing
    (VIZ_PROFILE=1). Reports mean, p95 and max per key, every
    VIZ_PROFILE_EVERY frames. Keys:
      frame_gap / ctx_gap      wall / data time between frames with new data
      pipeline.tick, pane.*    reading inputs; each pane's ingest/render/artists
      qt.interval              wall time between timer ticks (smoothness: the
                               timer asks for REDRAW_INTERVAL_MS)
      qt.tick                  one whole timer tick (update + draw)
      qt.draw                  restore background + draw artists + blit
      draw.<pane>              drawing one pane's animated artists"""

    def __init__(self, *, report_every_frames: int):
        self.report_every_frames = max(1, report_every_frames)
        self.frame_count = 0
        self.window_started = time.monotonic()
        self.last_frame_started: Optional[float] = None
        self.last_ctx_now: Optional[float] = None
        self.stats: Dict[str, List[float]] = defaultdict(list)
        self.event_totals: Dict[str, int] = defaultdict(int)

    def sample(self, key: str, dt_s: float) -> None:
        self.stats[key].append(dt_s)

    def count(self, key: str, value: int) -> None:
        self.event_totals[key] += value

    def begin_frame(self, ctx: "TickContext") -> None:
        now = time.monotonic()
        if self.last_frame_started is not None:
            self.sample("frame_gap", now - self.last_frame_started)
        if self.last_ctx_now is not None and ctx.now >= self.last_ctx_now:
            self.sample("ctx_gap", ctx.now - self.last_ctx_now)
        self.last_frame_started = now
        self.last_ctx_now = ctx.now
        self.count("new_dci", len(ctx.new_dci))
        self.count("new_rach", len(ctx.new_rach))
        self.frame_count += 1

    def maybe_report(self) -> None:
        if self.frame_count % self.report_every_frames != 0:
            return
        elapsed = max(1e-9, time.monotonic() - self.window_started)
        lines = [
            (
                f"[viz-profile] frames={self.report_every_frames} "
                f"wall_fps={self.report_every_frames / elapsed:.1f} "
                f"new_dci/frame={self.event_totals['new_dci'] / self.report_every_frames:.1f} "
                f"new_rach/frame={self.event_totals['new_rach'] / self.report_every_frames:.1f}"
            )
        ]
        for key, value in sorted(self.event_totals.items()):
            if key.startswith("artists."):
                lines.append(f"[viz-profile] {key}/frame={value / self.report_every_frames:.1f}")
        for key in sorted(self.stats):
            ms = np.array(self.stats[key]) * 1000.0
            lines.append(f"[viz-profile] {key}: mean={ms.mean():.3f}ms "
                         f"p95={np.percentile(ms, 95):.3f}ms max={ms.max():.3f}ms n={len(ms)}")
        print("\n".join(lines), file=sys.stderr)
        self.stats.clear()
        self.event_totals.clear()
        self.window_started = time.monotonic()


# ---------------------------------------------------------------------------
# CSV streaming
# ---------------------------------------------------------------------------


def _file_shrank(path: str, fh: Optional[TextIO]) -> bool:
    """True if the file at path is now shorter than how far fh has read in
    it: a replay restarted and truncated it."""
    if fh is None:
        return False
    try:
        return os.stat(path).st_size < fh.tell()
    except FileNotFoundError:
        return False


class CsvTail:
    """Incrementally yield new rows from a CSV that may grow over time.

    Tolerates: file does not exist yet; header not yet written; a partial
    trailing line at the moment of polling.
    """

    def __init__(self, path: str, want_cols: List[str], optional_cols: List[str] = (),
                 aliases: Optional[Dict[str, str]] = None):
        self.path = path
        self.want_cols = want_cols
        self.optional_cols = optional_cols   # in col_idx only if the file has them
        self.aliases = aliases or {}         # want col -> its other name, for files without it
        self.fh: Optional[TextIO] = None
        self.col_idx: Dict[str, int] = {}
        self._drop_partial = False
        self.header: List[str] = []              # the file's columns
        self.last_row: Optional[List[str]] = None   # the newest row read (Monitor's DCI/RACH buttons)

    def _try_open(self) -> bool:
        try:
            fh = open(self.path, "r")
        except FileNotFoundError:
            return False
        header = fh.readline()
        if not header.endswith("\n"):
            fh.close()
            return False
        cols = header.rstrip("\n").split(",")
        self.header = cols
        for c in self.want_cols:
            name = c if c in cols else self.aliases.get(c)
            if name not in cols:
                raise SystemExit(f"{self.path}: missing column {c!r}")
            self.col_idx[c] = cols.index(name)
        for c in self.optional_cols:
            if c in cols:
                self.col_idx[c] = cols.index(c)

        # Skip past pre-existing history: seek to ~CSV_TAIL_SEEK_BYTES
        # before EOF and align on the next line. For short files we just
        # stay at the start of the data section.
        data_start = fh.tell()
        fh.seek(0, 2)
        eof = fh.tell()
        target = max(data_start, eof - CSV_TAIL_SEEK_BYTES)
        # The seek may have landed mid-row; if so, poll() drops everything up
        # to the next newline. Deferring the drop to poll() handles a row
        # still being written at EOF, which readline() here would split.
        if target > data_start:
            fh.seek(target - 1)
            self._drop_partial = fh.read(1) != "\n"
        fh.seek(target)

        self.fh = fh
        return True

    def poll(self) -> List[List[str]]:
        if self.fh is None and not self._try_open():
            return []
        out: List[List[str]] = []
        assert self.fh is not None
        while True:
            pos = self.fh.tell()
            line = self.fh.readline()
            if not line.endswith("\n"):
                self.fh.seek(pos)
                break
            if self._drop_partial:
                self._drop_partial = False
                continue
            out.append(line.rstrip("\n").split(","))
        if out:
            self.last_row = out[-1]
        return out

    def truncated(self) -> bool:
        return _file_shrank(self.path, self.fh)

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()


class JsonlTail:
    """Incrementally yield new objects from a JSONL file that may grow.

    Unlike CsvTail, reads from the start of the file: for the scan feeds,
    everything found so far is the state. Tolerates a missing file and a
    partial trailing line; skips lines that aren't valid JSON objects."""

    def __init__(self, path: str):
        self.path = path
        self.fh: Optional[TextIO] = None

    def poll(self) -> List[dict]:
        if self.fh is None:
            try:
                self.fh = open(self.path, "r")
            except FileNotFoundError:
                return []
        out: List[dict] = []
        while True:
            pos = self.fh.tell()
            line = self.fh.readline()
            if not line.endswith("\n"):
                self.fh.seek(pos)
                break
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
        return out

    def truncated(self) -> bool:
        return _file_shrank(self.path, self.fh)

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()


# ---------------------------------------------------------------------------
# Parsed event records and per-tick context
# ---------------------------------------------------------------------------


# Modulation order (bits/symbol) for each NR modulation scheme.
_MOD_ORDER: Dict[str, int] = {"BPSK": 1, "QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}


@dataclass(frozen=True)
class DciRow:
    ts: float
    rnti: int
    bits: float
    is_dl: bool       # 1_* PDSCH = True, 0_* PUSCH = False
    mcs: int          # 0..31; -1 if unparseable
    se: float         # spectral efficiency = modulation_order * code_rate; 0.0 for retx
    # Scheduler-grid fields. SFN wraps at 1024; slot_index runs 0..slots/frame-1.
    sfn: int
    slot: int
    time_start: int       # starting symbol within the slot (0..13)
    time_length: int      # number of symbols
    freq_start: int       # first allocated PRB
    freq_length: int      # number of allocated PRBs (not the span)
    # The allocated PRBs as (first PRB, count) runs, from prb_bitmap_hex.
    # Without that column (older logs), one run: (freq_start, freq_length).
    prb_runs: Tuple[Tuple[int, int], ...] = ()


def _prb_runs(bitmap_hex: str) -> Tuple[Tuple[int, int], ...]:
    """NR-Scope's prb_bitmap_hex -> (first PRB, count) runs. The bitmap packs
    PRB i into bit i % 8 of byte i // 8 (LSB first), so read as one
    little-endian integer, bit i is PRB i."""
    n = int.from_bytes(bytes.fromhex(bitmap_hex), "little")
    runs = []
    while n:
        start = (n & -n).bit_length() - 1
        m = n >> start
        length = (m ^ (m + 1)).bit_length() - 1   # the run of ones at the bottom of m
        runs.append((start, length))
        n &= ~(((1 << length) - 1) << start)
    return tuple(runs)


@dataclass(frozen=True)
class RachRow:
    ts: float
    rnti: int


@dataclass(frozen=True)
class SsbRow:
    """One SSB from NR-Scope's SSB track log (ssb_track.csv): it tries to
    decode the cell's SSB every 20 ms (each SSB burst), whether or not the
    cell is on the air, so the log runs on through outages."""
    ts: float
    sfn: int
    crc_ok: bool               # the PBCH decoded: the cell is on the air
    snr_db: Optional[float]    # None on the first rows of a sync
    rsrp_db: Optional[float]


@dataclass(frozen=True)
class TickContext:
    """One frame's worth of input. `now` is the display time: the running max
    timestamp across all polls since startup, smoothed by DisplayClock
    (monotone; up to DisplayClock.DELAY_S behind the newest rows). `new_*` are the events that arrived
    in this poll only; panes accumulate their own state from these."""

    now: float
    new_dci: List[DciRow]
    new_rach: List[RachRow]
    new_ssb: List[SsbRow] = ()


# Monitor's display clock (VIZ_SMOOTH_CLOCK=0 turns it off: panes then jump
# to the newest row's timestamp whenever rows arrive).
SMOOTH_CLOCK = os.environ.get("VIZ_SMOOTH_CLOCK", "1") != "0"


class DisplayClock:
    """A smooth "now" for Monitor's panes. Rows arrive in bursts (NR-Scope
    writes them unevenly), so the newest row's timestamp advances in jumps,
    with frames between where it stands still; panes that scroll or rotate
    with it stutter. This clock advances with the wall clock every frame and
    eases toward DELAY_S behind the newest timestamp (time constant TAU_S),
    so it rides out the gaps. It never passes the newest timestamp, and it
    snaps to the data after a jump of more than SNAP_S (startup, a long gap).
    Rows are still placed by their own timestamps; only `now` is smoothed.
    In quiet stretches rows come a few a second, so DELAY_S is long enough
    to ride out nearly all their gaps (at a gap longer than it, the clock
    stands still until the next row). SchedulerPane keeps one too, in slot
    time."""

    DELAY_S = 0.6
    TAU_S = 1.0
    SNAP_S = 2.0

    def __init__(self, delay_s: float = DELAY_S):
        self.delay_s = delay_s
        self.now: Optional[float] = None
        self._wall: Optional[float] = None

    def advance(self, latest_ts: float) -> float:
        wall = time.monotonic()
        target = latest_ts - self.delay_s
        if self.now is None or abs(target - self.now) > self.SNAP_S:
            self.now = target
        else:
            dt = wall - self._wall
            self.now += dt + (target - self.now) * min(1.0, dt / self.TAU_S)
            self.now = min(self.now, latest_ts)
        self._wall = wall
        return self.now

    def coast(self) -> float:
        """Advance with the wall clock alone (no data to follow)."""
        wall = time.monotonic()
        if self.now is not None and self._wall is not None:
            self.now += wall - self._wall
        self._wall = wall
        return self.now


class Pipeline:
    """Polls and parses the CSVs. Stateless aside from `latest_ts` (and
    the display clock that follows it). The SSB track log is optional; with
    it, time keeps passing when the cell is quiet or off the air (it has a
    row every 20 ms regardless), where the other two logs stop."""

    def __init__(self, dci_tail: CsvTail, rach_tail: CsvTail, ssb_tail: Optional[CsvTail] = None):
        self.dci_tail = dci_tail
        self.rach_tail = rach_tail
        self.ssb_tail = ssb_tail
        self.latest_ts = 0.0
        self.clock = DisplayClock() if SMOOTH_CLOCK else None
        self.now: Optional[float] = None   # the last tick's display time

    def _tails(self) -> List[CsvTail]:
        return [t for t in (self.dci_tail, self.rach_tail, self.ssb_tail) if t is not None]

    def truncated(self) -> bool:
        """An input shrank: the replay feeding it restarted."""
        return any(t.truncated() for t in self._tails())

    def close(self) -> None:
        for t in self._tails():
            t.close()

    def tick(self) -> Optional[TickContext]:
        new_rach = self._parse_rach()
        new_dci = self._parse_dci()
        new_ssb = self._parse_ssb()
        if self.latest_ts == 0.0:
            return None
        now = self.now = self.clock.advance(self.latest_ts) if self.clock else self.latest_ts
        return TickContext(now=now, new_dci=new_dci, new_rach=new_rach, new_ssb=new_ssb)

    def _parse_ssb(self) -> List[SsbRow]:
        if self.ssb_tail is None:
            return []
        col = self.ssb_tail.col_idx
        out: List[SsbRow] = []
        for r in self.ssb_tail.poll():
            try:
                ts = float(r[col["timestamp"]])
                sfn = int(r[col["sfn"]])
                crc_ok = r[col["crc_ok"]].strip() == "1"
                snr = r[col["snr_dB"]]
                rsrp = r[col["rsrp_dB"]]
                row = SsbRow(ts=ts, sfn=sfn, crc_ok=crc_ok,
                             snr_db=float(snr) if snr else None,
                             rsrp_db=float(rsrp) if rsrp else None)
            except (ValueError, IndexError):
                continue
            out.append(row)
            if ts > self.latest_ts:
                self.latest_ts = ts
        return out

    def _parse_rach(self) -> List[RachRow]:
        col = self.rach_tail.col_idx
        out: List[RachRow] = []
        for r in self.rach_tail.poll():
            try:
                ts = float(r[col["timestamp"]])
                rnti = int(r[col["rnti"]])
            except (ValueError, IndexError):
                continue
            out.append(RachRow(ts=ts, rnti=rnti))
            if ts > self.latest_ts:
                self.latest_ts = ts
        return out

    def _parse_dci(self) -> List[DciRow]:
        col = self.dci_tail.col_idx
        out: List[DciRow] = []
        for r in self.dci_tail.poll():
            try:
                ts = float(r[col["timestamp"]])
                rnti = int(r[col["rnti"]])
                bits = float(r[col["transport_block_size"]])
                dci_format = r[col["dci_format"]]
                sfn = int(r[col["system_frame_index"]])
                slot = int(r[col["slot_index"]])
                time_start = int(r[col["time_start"]])
                time_length = int(r[col["time_length"]])
                freq_start = int(r[col["frequency_start"]])
                freq_length = int(r[col["frequency_length"]])
            except (ValueError, IndexError):
                continue
            if dci_format.startswith("1"):
                is_dl = True
            elif dci_format.startswith("0"):
                is_dl = False
            else:
                continue
            try:
                mcs = int(r[col["mcs_index"]])
            except (ValueError, IndexError):
                mcs = -1
            try:
                code_rate = float(r[col["code_rate"]])
                se = _MOD_ORDER.get(r[col["modulation"]].strip(), 0) * code_rate
            except (ValueError, IndexError):
                se = 0.0
            runs: Tuple[Tuple[int, int], ...] = ()
            if "prb_bitmap_hex" in col:
                try:
                    runs = _prb_runs(r[col["prb_bitmap_hex"]])
                except (ValueError, IndexError):
                    pass
            out.append(DciRow(
                ts=ts, rnti=rnti, bits=bits, is_dl=is_dl, mcs=mcs, se=se,
                sfn=sfn, slot=slot,
                time_start=time_start, time_length=time_length,
                freq_start=freq_start, freq_length=freq_length,
                prb_runs=runs or ((freq_start, freq_length),),
            ))
            if ts > self.latest_ts:
                self.latest_ts = ts
        return out


@dataclass(frozen=True)
class CellRow:
    """One cell scout report: a sensor found signal from a cell."""

    ts: float
    cell_key: str         # stable per physical cell, e.g. "NR:b2:pci53:1945.35MHz"
    band: int
    center_freq_mhz: float
    snr_db: float
    mno: str              # from SIB1; "" if SIB1 wasn't decoded
    mno_hint: str         # best guess without SIB1; "" if none
    mib_ok: bool
    sib1_ok: bool         # decoded by cellscout, or left for the exporter to decode
    record: dict          # the cellscout line, for the Cell information table


@dataclass(frozen=True)
class GeoCellRow:
    """One located-cell report: SIB1 identity plus an estimated location."""

    ts: float             # measurement_time_ms in s: when the exporter exported it
    sensor_id: str        # e.g. "bed/srv1-co1/sdr1-s3-lg1"
    nci: int              # NR cell identity; stable per physical cell
    band: Optional[int]   # None if the SIB1 didn't decode one
    carrier: str
    lat: Optional[float]  # None if the cell couldn't be located
    lng: Optional[float]
    accuracy_m: Optional[float]
    record: dict          # the full SCM record, as read from the feed


@dataclass(frozen=True)
class CandidateRow:
    """One cellscout candidate: a frequency it checked for a cell."""

    ts: float
    freq_mhz: float
    scs_khz: Optional[int]   # SSB subcarrier spacing of the pass, inferred (see below)


# SSB sync rasters of the bands cellscout sweeps, as srsRAN's
# nr_band_ss_raster_table has them (TS 38.101-1 Table 5.4.3.3-1):
# (SCS kHz, first GSCN, step, last GSCN). n5, n41 and n66 have one per SCS,
# and cellscout walks each one that shows a PSS, so such a band can be swept
# twice. The candidates feed doesn't say which pass a GSCN is from; see
# ScanPipeline._candidate_scs().
SSB_RASTERS = (
    (15, 1547, 1, 1624),                         # n71
    (15, 1828, 1, 1858),                         # n12
    (15, 2177, 1, 2230), (30, 2183, 1, 2224),    # n5
    (15, 4829, 1, 4969), (15, 4829, 1, 4981),    # n2, n25
    (15, 5279, 1, 5494), (30, 5285, 1, 5488),    # n66
    (15, 6246, 3, 6717), (30, 6252, 3, 6714),    # n41
    (30, 7711, 1, 8329), (30, 7711, 1, 8051),    # n77, n78
)
# A pass walks up its raster, but the feed can skip GSCNs; a step up of at
# most this many raster steps still counts as the same pass.
SSB_PASS_MAX_SKIP = 20


@dataclass(frozen=True)
class ScanTickContext:
    """Scan-mode counterpart of TickContext."""

    now: float
    new_cells: List[CellRow]
    new_geo_cells: List[GeoCellRow]
    new_candidates: List[CandidateRow]


class ScanPipeline:
    """Polls and parses Scan mode's inputs: the cellscout cells JSONL, the
    located SCM records ScmFeed derives from it, and cellscout's candidates
    JSONL (any may be absent)."""

    def __init__(self, cell_tail: Optional[JsonlTail], scm_feed: Optional[ScmFeed],
                 candidate_tail: Optional[JsonlTail] = None):
        self.cell_tail = cell_tail
        self.scm_feed = scm_feed
        self.candidate_tail = candidate_tail
        self.latest_ts = 0.0
        self._last_candidate: Tuple[Optional[int], Optional[int]] = (None, None)   # (GSCN, SCS)

    def truncated(self) -> bool:
        """An input shrank: the replay feeding it restarted."""
        return any(t is not None and t.truncated() for t in (self.cell_tail, self.candidate_tail))

    def close(self) -> None:
        for tail in (self.cell_tail, self.candidate_tail):
            if tail is not None:
                tail.close()
        if self.scm_feed is not None:
            self.scm_feed.exporter.close()

    def tick(self) -> Optional[ScanTickContext]:
        new_cells = self._parse_cells()
        new_geo_cells = self._parse_geo_cells()
        new_candidates = self._parse_candidates()
        if self.latest_ts == 0.0:
            return None
        return ScanTickContext(now=self.latest_ts, new_cells=new_cells,
                               new_geo_cells=new_geo_cells, new_candidates=new_candidates)

    def _parse_candidates(self) -> List[CandidateRow]:
        out: List[CandidateRow] = []
        if self.candidate_tail is None:
            return out
        for r in self.candidate_tail.poll():
            try:
                ts = datetime.fromisoformat(r["ts_utc"].replace("Z", "+00:00")).timestamp()
                gscn = r.get("gscn_or_earfcn")
                row = CandidateRow(ts=ts, freq_mhz=float(r["center_freq_hz"]) / 1e6,
                                   scs_khz=self._candidate_scs(gscn) if isinstance(gscn, int) else None)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            out.append(row)
            if ts > self.latest_ts:
                self.latest_ts = ts
        return out

    def _candidate_scs(self, gscn: int) -> Optional[int]:
        """The SSB SCS (kHz) of the pass this candidate GSCN belongs to.
        Unambiguous when only one raster has the GSCN. Otherwise: a GSCN a
        little above the previous one continues that pass, and one that
        starts a raster begins a pass at that raster's SCS."""
        rasters = [(scs, first, step) for scs, first, step, last in SSB_RASTERS
                   if first <= gscn <= last and (gscn - first) % step == 0]
        options = {scs for scs, _, _ in rasters}
        prev_gscn, prev_scs = self._last_candidate
        if len(options) == 1:
            scs = next(iter(options))
        elif (prev_scs in options and prev_gscn is not None
              and 0 < gscn - prev_gscn <= SSB_PASS_MAX_SKIP * max(step for _, _, step in rasters)):
            scs = prev_scs
        elif len({scs for scs, first, _ in rasters if first == gscn}) == 1:
            scs = next(scs for scs, first, _ in rasters if first == gscn)
        else:
            scs = min(options, default=None)
        self._last_candidate = (gscn, scs)
        return scs

    def _parse_cells(self) -> List[CellRow]:
        out: List[CellRow] = []
        if self.cell_tail is None:
            return out
        for r in self.cell_tail.poll():
            try:
                ts = datetime.fromisoformat(r["ts_utc"].replace("Z", "+00:00")).timestamp()
                freq_mhz = float(r["center_freq_hz"]) / 1e6
                # Consistent cell identity key across raw and cleaned cellscout logs.
                cell_key = f"{r['rat']}:b{r['band']}:pci{r['pci']}:{freq_mhz:.2f}MHz"
                row = CellRow(
                    ts=ts, cell_key=cell_key, band=int(r["band"]),
                    center_freq_mhz=freq_mhz,
                    snr_db=float(r["snr_db"]),
                    mno=r.get("mno") or "", mno_hint=r.get("mno_hint") or "",
                    mib_ok=bool(r.get("mib_ok")),
                    # cellscout leaves SIB1s srsRAN can't parse in
                    # bcch_undecoded_hex; cellscout_scm_exporter.py decodes them.
                    sib1_ok=bool(r.get("sib1_ok") or r.get("bcch_undecoded_hex")),
                    record=r,
                )
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            out.append(row)
            if ts > self.latest_ts:
                self.latest_ts = ts
        return out

    def _parse_geo_cells(self) -> List[GeoCellRow]:
        out: List[GeoCellRow] = []
        if self.scm_feed is None:
            return out
        for r in self.scm_feed.poll():
            try:
                ts = float(r["measurement_time_ms"]) / 1000.0
                located = r.get("lat") is not None and r.get("lng") is not None
                row = GeoCellRow(
                    ts=ts, sensor_id=str(r["sensor_id"]), nci=int(r["nci"]),
                    band=int(r["band"]) if r.get("band") is not None else None,
                    carrier=CARRIERS.get((r["mcc"], r["mnc"]), f"{r['mcc']}-{r['mnc']}"),
                    lat=float(r["lat"]) if located else None,
                    lng=float(r["lng"]) if located else None,
                    accuracy_m=float(r["accuracy"]) if r.get("accuracy") is not None else None,
                    record=r,
                )
            except (KeyError, TypeError, ValueError):
                continue
            # Not used for Scan's clock: measurement_time_ms is the export
            # time, not cellscout's (the cells and candidates set the clock).
            out.append(row)
        return out


# ---------------------------------------------------------------------------
# Panes — each owns its own derived state
# ---------------------------------------------------------------------------


def step_ylim(ax, peak: float, steps: Tuple[float, ...], headroom: float,
               shrink: float) -> bool:
    """Set ax's y range to 0 .. the first of steps (or a multiple of the last)
    with room above peak: straight away when peak * headroom outgrows the
    current top, but back down only when peak * shrink fits a lower step, so
    it doesn't flip back and forth. Returns whether the range changed (its
    tick labels need a full redraw: blitting doesn't redraw them)."""
    def step_for(value: float) -> float:
        for step in steps:
            if step >= value:
                return step
        return steps[-1] * math.ceil(value / steps[-1])
    current = ax.get_ylim()[1]
    up, down = step_for(peak * headroom), step_for(peak * shrink)
    target = up if up > current else (down if down < current else current)
    if target == current:
        return False
    ax.set_ylim(0, target)
    return True


class Pane:
    """Base class. Subclasses do their one-time setup in __init__, accumulate
    state in ingest(ctx) (called every animation tick — must be cheap), and
    update artists in render(ctx) (gated to RENDER_INTERVAL_MS wallclock).

    For blitting: each pane marks its mutating artists as animated=True and
    returns them from artists(). update() returns that list every tick — blit
    needs every animated artist on every frame, even when render() didn't fire
    (otherwise the artist disappears for that frame)."""

    RENDER_INTERVAL_MS: float = float(REDRAW_INTERVAL_MS)

    def __init__(self, ax):
        self.ax = ax
        self._last_render_at: Optional[float] = None
        self.profiler: Optional[RuntimeProfiler] = None
        # Set by a pane whose static parts changed (e.g. its axis range, so
        # its tick labels): the frame loop then does one full redraw, which
        # also refreshes the blit background.
        self.needs_full_draw = False

    def update(self, ctx: TickContext) -> List:
        ingest_started = time.monotonic()
        self.ingest(ctx)
        if self.profiler is not None:
            self.profiler.sample(f"pane.{self.__class__.__name__}.ingest", time.monotonic() - ingest_started)
        # print ("pane ingest completed at: ", time.time()) # unix timestamp, seconds with decimal
        now_mono = time.monotonic()
        if (self._last_render_at is None
                or (now_mono - self._last_render_at) * 1000.0 >= self.RENDER_INTERVAL_MS):
            render_started = time.monotonic()
            self.render(ctx)
            if self.profiler is not None:
                self.profiler.sample(f"pane.{self.__class__.__name__}.render", time.monotonic() - render_started)
            # print ("pane render completed at: ", time.time()) # unix timestamp, seconds with decimal
            self._last_render_at = now_mono
        artists_started = time.monotonic()
        artists = self.artists()
        if self.profiler is not None:
            self.profiler.sample(f"pane.{self.__class__.__name__}.artists", time.monotonic() - artists_started)
        return artists

    def ingest(self, ctx: TickContext) -> None:  # pragma: no cover (default no-op)
        pass

    def render(self, ctx: TickContext) -> None:  # pragma: no cover (default no-op)
        pass

    def artists(self) -> List:  # pragma: no cover (default no-op)
        return []


class ActiveListPane(Pane):
    """Left-top: monospace text table of active RNTIs."""

    RENDER_INTERVAL_MS: float = float(REDRAW_INTERVAL_MS)
    FONT_SIZE_PT = 10            # used for both rendering and line-height calc
    LEFT_MARGIN_FRAC = 0.008     # table's left edge, as a fraction of the figure width

    start_wall_time = 0.0
    first_timestamp = 0.0

    def __init__(self, ax):
        super().__init__(ax)
        ax.axis("off")
        # x≈0.83 centers the title over the full top-left cell (which is split
        # 3:2 between this table and the count plot to the right).
        ax.set_title("Active Users", fontsize=TITLE_FONT_SIZE, x=0.83)
        # Left edge pinned just inside the figure's (the window's), not this
        # axes': the figure margin left of the axes would otherwise be empty
        # while, in a narrow window, the table runs into the count plot.
        self.text = ax.text(
            self.LEFT_MARGIN_FRAC, 0.98, "(waiting for data)",
            transform=blended_transform_factory(ax.figure.transFigure, ax.transAxes), va="top",
            family="monospace", fontsize=self.FONT_SIZE_PT,
            animated=True, in_layout=False,   # it's placed by the figure edge, not the layout
        )
        self.total_w = max(len("DL MB"), len("(total)"))

        self.rach_seen: Dict[int, float] = {}
        self.last_dci: Dict[int, float] = {}
        self.rnti_total_bits_dl: Dict[int, float] = defaultdict(float)
        self.rnti_total_bits_ul: Dict[int, float] = defaultdict(float)
        self._last_text: str = ""

    def ingest(self, ctx: TickContext) -> None:
        for rach in ctx.new_rach:
            self.rach_seen.setdefault(rach.rnti, rach.ts)
        for dci in ctx.new_dci:
            self.last_dci[dci.rnti] = dci.ts
            totals = self.rnti_total_bits_dl if dci.is_dl else self.rnti_total_bits_ul
            totals[dci.rnti] += dci.bits

    def render(self, ctx: TickContext) -> None:
        if (self.first_timestamp == 0.0):
            self.first_timestamp = ctx.now
        if (self.start_wall_time == 0.0):
            self.start_wall_time = time.time()
        time_elapsed = time.time() - self.start_wall_time
        timestamp_elapsed = ctx.now - self.first_timestamp
        drift = timestamp_elapsed - time_elapsed

        active = []
        for rnti, rt in self.rach_seen.items():
            last = max(rt, self.last_dci.get(rnti, rt))
            since = ctx.now - last
            if since >= ACTIVE_TIMEOUT_S:
                continue
            dl_mb = self.rnti_total_bits_dl.get(rnti, 0.0) / 8e6
            ul_mb = self.rnti_total_bits_ul.get(rnti, 0.0) / 8e6
            active.append((rnti, since, dl_mb, ul_mb))
        active.sort(key=lambda x: (-(x[2] + x[3]), x[0]))

        title = f"{len(active)} active"
        tw = self.total_w
        hdr1 = f"{'C-RNTI':>6}  {'DL MB':>{tw}}  {'UL MB':>{tw}}"
        hdr2 = f"{'':>6}  {'(total)':>{tw}}  {'(total)':>{tw}}"
        n_visible = self._n_rows_that_fit()
        if len(active) <= n_visible:
            visible = active
            overflow = None
        else:
            visible = active[:max(0, n_visible - 1)]
            overflow = f"... +{len(active) - len(visible)} more"
        rows = [
            f"{r:>6d}  {dl_mb:>{tw}.2f}  {ul_mb:>{tw}.2f}"
            for r, _s, dl_mb, ul_mb in visible
        ]
        if overflow:
            rows.append(overflow)
        new_text = "\n".join([title, "", hdr1, hdr2] + rows)   # (the time is in Cell Status)
        if new_text != self._last_text:
            self._last_text = new_text
            self.text.set_text(new_text)

    def artists(self) -> List:
        return [self.text]

    def _n_rows_that_fit(self) -> int:
        """Estimate how many table rows fit inside the pane's current bbox.

        Uses fontsize × dpi/72 × 1.2 line-spacing as the per-line height. The
        text artist is anchored 2% below the top of the axes; subtracts the 4
        fixed lines for title + blank + 2 column headers."""
        bbox_h = self.ax.bbox.height
        if bbox_h <= 0:
            return 20  # fallback before the figure is laid out
        dpi = self.ax.figure.dpi
        line_h = self.FONT_SIZE_PT * dpi / 72.0 * 1.2
        usable = int(bbox_h * 0.98 / line_h) - 4
        return max(1, usable)


class RntiColorMap:
    """Pins a color to each RNTI on first sight, drawn from a 20-color tab20
    palette and cycled if more than 20 RNTIs appear. Shared across panes that
    need consistent per-RNTI coloring (currently the DL bit-rate stack and
    the scheduler grid)."""

    PALETTE = [
        "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c",
        "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5",
        "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f",
        "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5",
    ]

    def __init__(self):
        self._colors: Dict[int, str] = {}
        self._next = 0

    def get(self, rnti: int) -> str:
        c = self._colors.get(rnti)
        if c is None:
            c = self.PALETTE[self._next % len(self.PALETTE)]
            self._colors[rnti] = c
            self._next += 1
        return c


class StackedRatePane(Pane):
    """Per-RNTI throughput as stacked area layers for a single direction (DL or UL).
    Every RNTI with any DCI in the last DISPLAY_WINDOW_S is stacked (layers
    with no traffic in this direction are left out, as they'd have no area);
    each layer's color comes from the shared RntiColorMap (pinned on first
    sight). All layers are one PolyCollection, drawn in one call: with a
    hundred or more RNTIs active, a collection per RNTI was most of the frame.
    Each layer's row of rates is kept between frames: only the rows of RNTIs
    with new DCIs are recomputed, and the rest are shifted along when a new
    bucket starts.
    The y axis steps between Y_STEPS_MBPS (step_ylim), never below the first:
    up as soon as the window's peak needs it, down only with plenty of room."""

    Y_STEPS_MBPS = (5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000)
    Y_HEADROOM = 1.2   # room above the peak when stepping up ...
    Y_SHRINK = 1.6     # ... and when stepping back down

    def __init__(self, ax, *, color_map: RntiColorMap, direction: str = "DL"):
        super().__init__(ax)
        if direction not in ("DL", "UL"):
            raise ValueError(f"direction must be 'DL' or 'UL', got {direction!r}")
        self.want_dl = direction == "DL"
        dir_title = "Downlink" if direction == "DL" else "Uplink"
        ax.set_title(f"{dir_title} Data Rate", fontsize=TITLE_FONT_SIZE)
        ax.set_xlabel("seconds ago")
        ax.set_ylabel("Mbps")
        ax.set_xlim(-DISPLAY_WINDOW_S, 0)
        ax.set_ylim(0, self.Y_STEPS_MBPS[0])
        ax.grid(True, alpha=0.3)

        self.color_map = color_map
        self.rach_seen: Dict[int, float] = {}
        self.last_dci: Dict[int, float] = {}
        self.rnti_bucket_bits: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        self.n_buckets = int(DISPLAY_WINDOW_S / RATE_BUCKET_S)
        self.xs = np.array([-(k - 1) * RATE_BUCKET_S for k in range(self.n_buckets, 0, -1)])
        # Polygons are drawn in list order, so the stack keeps its layering.
        self.stack = PolyCollection([], edgecolors="none", zorder=2, animated=True)
        ax.add_collection(self.stack)
        self.visible_rntis: List[int] = []
        self.rows: Dict[int, np.ndarray] = {}   # RNTI -> bits per bucket, as of rows_first_bucket
        self.rows_first_bucket: Optional[int] = None
        self.touched: set = set()                # RNTIs with new DCIs since the last render
        self.pruned_bucket: Optional[int] = None

    def _layer_polygons(self, lower: np.ndarray, upper: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        """The stacked layers (rows of lower and upper edges) as polygons,
        each tagged with its layer's index: just the stretches where a layer
        has thickness, each widened by a point on either side so its slopes
        down to zero are kept. (A layer that's zero elsewhere has no area
        there, and drawing its zero-thickness stretches costs as much as the
        rest.)"""
        on = upper > lower
        on[:, :-1] |= on[:, 1:].copy()
        on[:, 1:] |= on[:, :-1].copy()
        edges = np.diff(np.pad(on, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        starts, ends = np.nonzero(edges == 1), np.nonzero(edges == -1)[1]
        polys = []
        for layer, start, end in zip(starts[0].tolist(), starts[1].tolist(), ends.tolist()):
            x = self.xs[start:end]
            polys.append((layer, np.column_stack([np.concatenate([x, x[::-1]]),
                                                  np.concatenate([lower[layer, start:end],
                                                                  upper[layer, start:end][::-1]])])))
        return polys

    def ingest(self, ctx: TickContext) -> None:
        for rach in ctx.new_rach:
            self.rach_seen.setdefault(rach.rnti, rach.ts)
        for dci in ctx.new_dci:
            self.last_dci[dci.rnti] = dci.ts  # track activity in either direction
            if dci.is_dl == self.want_dl:
                self.rnti_bucket_bits[dci.rnti][int(dci.ts / RATE_BUCKET_S)] += dci.bits
                self.touched.add(dci.rnti)

    def _row(self, rnti: int, first_bucket: int) -> np.ndarray:
        """The RNTI's bits per bucket over the window starting at first_bucket:
        its kept row, shifted along if the window has moved since, unless it
        has new DCIs (then it's rebuilt)."""
        row = self.rows.get(rnti)
        if row is not None and rnti not in self.touched:
            shift = first_bucket - self.rows_first_bucket
            if shift == 0:
                return row
            if 0 < shift < self.n_buckets:
                buckets = self.rnti_bucket_bits.get(rnti, {})
                new = [buckets.get(b, 0.0) for b in range(first_bucket + self.n_buckets - shift,
                                                         first_bucket + self.n_buckets)]
                return np.concatenate([row[shift:], new])
        row = np.zeros(self.n_buckets)
        for bucket, bits in self.rnti_bucket_bits.get(rnti, {}).items():
            j = bucket - first_bucket
            if 0 <= j < self.n_buckets:
                row[j] = bits
        return row

    def render(self, ctx: TickContext) -> None:
        cur_bucket = int(ctx.now / RATE_BUCKET_S)
        if cur_bucket != self.pruned_bucket:   # once per bucket
            self.pruned_bucket = cur_bucket
            cutoff = cur_bucket - self.n_buckets * 2
            for rnti, bs in list(self.rnti_bucket_bits.items()):
                for k in list(bs):
                    if k < cutoff:
                        del bs[k]
                if not bs:
                    del self.rnti_bucket_bits[rnti]

        # All RNTIs whose last DCI is within the display window. Stable order
        # by RNTI value so the stack-layer ordering doesn't visually permute.
        visible: List[int] = []
        for rnti, rt in self.rach_seen.items():
            last = max(rt, self.last_dci.get(rnti, rt))
            if ctx.now - last < DISPLAY_WINDOW_S:
                visible.append(rnti)
        visible.sort()
        self.visible_rntis = visible

        # Mbps per bucket, one row per layer: the window's buckets are
        # first_bucket .. cur_bucket, oldest first (x = self.xs).
        first_bucket = cur_bucket - self.n_buckets + 1
        rows: Dict[int, np.ndarray] = {}
        layer_rntis: List[int] = []
        for rnti in visible:
            if rnti not in self.rnti_bucket_bits:
                continue   # no traffic in this direction: a layer with no area
            row = rows[rnti] = self._row(rnti, first_bucket)
            if row.any():   # else its traffic is older than the window
                layer_rntis.append(rnti)
        self.rows, self.rows_first_bucket, self.touched = rows, first_bucket, set()
        totals_per_t = np.zeros(self.n_buckets)
        if layer_rntis:
            ys = np.array([rows[rnti] for rnti in layer_rntis]) / RATE_BUCKET_S / 1e6
            upper = np.cumsum(ys, axis=0)
            lower = upper - ys
            totals_per_t = upper[-1]
            polys = self._layer_polygons(lower, upper)
        else:
            polys = []
        layer_colors = [self.color_map.get(rnti) for rnti in layer_rntis]
        self.stack.set_verts([poly for _, poly in polys])
        self.stack.set_facecolor([layer_colors[layer] for layer, _ in polys])

        if step_ylim(self.ax, float(totals_per_t.max()), self.Y_STEPS_MBPS,
                     self.Y_HEADROOM, self.Y_SHRINK):
            self.needs_full_draw = True

    def artists(self) -> List:
        return [self.stack]


class CRntiCountPane(Pane):
    """Top-middle: count of connected RNTIs (RACH-based) over the last
    DISPLAY_WINDOW_S. An RNTI is connected if it has a decoded RACH AND any
    event in the last ACTIVE_TIMEOUT_S.

    The y axis steps between Y_STEPS (step_ylim), never below Y_MAX: up as
    soon as the count needs it, down only with plenty of room. Each change
    asks for a full redraw, which redraws the tick labels (blitting doesn't)."""

    Y_MAX = 60   # the axis's lowest ceiling
    Y_STEPS = (60, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000)
    Y_HEADROOM = 1.1   # room above the count when stepping up ...
    Y_SHRINK = 1.4     # ... and when stepping back down

    def __init__(self, ax):
        super().__init__(ax)
        ax.set_xlabel("seconds ago")
        ax.set_ylabel("Active C-RNTIs")
        ax.set_xlim(-DISPLAY_WINDOW_S, 0)
        ax.set_ylim(0, self.Y_MAX)
        ax.grid(True, alpha=0.3)
        self.connected_line, = ax.plot([], [], color="tab:blue", linestyle="-",
                                        linewidth=1.2, animated=True)

        # All events (RACH or DCI) as (ts, rnti), kept sorted ascending.
        self.events: List[Tuple[float, int]] = []
        # First-RACH timestamp per RNTI; gates the connected count.
        self.rnti_first_rach: Dict[int, float] = {}
        self.n_buckets = int(DISPLAY_WINDOW_S / RATE_BUCKET_S)
        self._sweep_add_idx = 0
        self._sweep_drop_idx = 0
        self._in_active: Dict[int, int] = {}
        self._bucket_connected: Dict[int, int] = {}
        self._last_bucket_done: Optional[int] = None

    @staticmethod
    def _merge_events(existing: List[Tuple[float, int]],
                      new_events: List[Tuple[float, int]]) -> List[Tuple[float, int]]:
        merged: List[Tuple[float, int]] = []
        i = j = 0
        while i < len(existing) and j < len(new_events):
            if existing[i][0] <= new_events[j][0]:
                merged.append(existing[i])
                i += 1
            else:
                merged.append(new_events[j])
                j += 1
        if i < len(existing):
            merged.extend(existing[i:])
        if j < len(new_events):
            merged.extend(new_events[j:])
        return merged

    def ingest(self, ctx: TickContext) -> None:
        batch: List[Tuple[float, int]] = []
        for rach in ctx.new_rach:
            self.rnti_first_rach.setdefault(rach.rnti, rach.ts)
            batch.append((rach.ts, rach.rnti))
        for dci in ctx.new_dci:
            batch.append((dci.ts, dci.rnti))
        if not batch:
            return
        batch.sort(key=lambda e: e[0])
        if not self.events or batch[0][0] >= self.events[-1][0]:
            self.events.extend(batch)
        else:
            self.events = self._merge_events(self.events, batch)

    def render(self, ctx: TickContext) -> None:
        cur_bucket = int(ctx.now / RATE_BUCKET_S)
        oldest_bucket = cur_bucket - self.n_buckets * 2

        # Incremental sweep: compute connected counts only for new buckets
        # since the previous render instead of rescanning full history.
        start_bucket = (cur_bucket - self.n_buckets + 1 if self._last_bucket_done is None
                        else self._last_bucket_done + 1)
        for b in range(start_bucket, cur_bucket + 1):
            t_b = b * RATE_BUCKET_S
            while self._sweep_add_idx < len(self.events) and self.events[self._sweep_add_idx][0] <= t_b:
                _ts, rnti = self.events[self._sweep_add_idx]
                self._in_active[rnti] = self._in_active.get(rnti, 0) + 1
                self._sweep_add_idx += 1
            while (self._sweep_drop_idx < self._sweep_add_idx
                   and self.events[self._sweep_drop_idx][0] < t_b - ACTIVE_TIMEOUT_S):
                _ts, rnti = self.events[self._sweep_drop_idx]
                next_count = self._in_active.get(rnti, 0) - 1
                if next_count <= 0:
                    self._in_active.pop(rnti, None)
                else:
                    self._in_active[rnti] = next_count
                self._sweep_drop_idx += 1
            connected = sum(1 for rnti in self._in_active
                            if self.rnti_first_rach.get(rnti, math.inf) <= t_b)
            self._bucket_connected[b] = connected
        self._last_bucket_done = cur_bucket

        # Keep bucket counts bounded.
        for b in list(self._bucket_connected):
            if b < oldest_bucket:
                del self._bucket_connected[b]

        # Compact events list periodically by dropping events that have already
        # fallen out of the active window for all future buckets we will draw.
        if self._sweep_drop_idx > 0:
            del self.events[:self._sweep_drop_idx]
            self._sweep_add_idx -= self._sweep_drop_idx
            self._sweep_drop_idx = 0

        bucket_indexes = [cur_bucket - k + 1 for k in range(self.n_buckets, 0, -1)]
        xs = [-(cur_bucket - b) * RATE_BUCKET_S for b in bucket_indexes]
        connected_y = [self._bucket_connected.get(b, 0) for b in bucket_indexes]
        self.connected_line.set_data(xs, connected_y)
        if step_ylim(self.ax, max(connected_y, default=0), self.Y_STEPS,
                     self.Y_HEADROOM, self.Y_SHRINK):
            self.needs_full_draw = True

    def artists(self) -> List:
        return [self.connected_line]


class CellStatusPane(Pane):
    """Top-left, above Active Users: whether the cell is on the air, from
    NR-Scope's SSB track log (an SSB decode attempt every 20 ms, made whether
    or not the cell is transmitting). A status line (ON AIR, or OFF AIR when
    no SSB has decoded for OFF_AIR_S), then Monitor's time, the SFN, the SNR
    and how long ago an SSB last decoded; under it, a plot over DISPLAY_WINDOW_S of the share of SSBs
    that decoded (CRC OK) and their SNR, per BUCKET_S, on twin y axes (fixed
    ranges: under blit the tick labels can't change)."""

    BUCKET_S = 1.0
    OFF_AIR_S = 1.0       # no SSB decoded for this long: off the air
    STALE_S = 3.0         # no SSB row for this long: the log has stopped
    SNR_RANGE_DB = (-30.0, 20.0)   # decoded SSBs run ~0..14 dB; off the air, -30..-15
    ON_AIR_COLOR = "#2ca02c"
    OFF_AIR_COLOR = "#d62728"
    CRC_COLOR = "#2ca02c"
    SNR_COLOR = "#1f77b4"

    def __init__(self, text_ax, ax, *, has_log: bool = True):
        super().__init__(ax)
        self.text_ax = text_ax
        text_ax.axis("off")
        text_ax.set_title("Cell Status", fontsize=TITLE_FONT_SIZE)
        self.status = text_ax.text(0.0, 1.0, "" if has_log
                                   else "no SSB log (viz.py --ssb)", va="top", fontsize=12,
                                   fontweight="bold", color="gray", animated=True)
        self.details = text_ax.text(0.0, 0.0, "", va="bottom", fontsize=9, family="monospace",
                                    animated=True)

        # No x label: the same "seconds ago" as the panes beside it, and room is short.
        ax.set_xlim(-DISPLAY_WINDOW_S, 0)
        ax.set_ylim(0, 105)
        ax.set_ylabel("SSB CRC OK (%)", color=self.CRC_COLOR, fontsize=9)
        ax.tick_params(axis="y", colors=self.CRC_COLOR)
        ax.grid(True, alpha=0.3)
        self.snr_ax = ax.twinx()
        self.snr_ax.set_ylim(*self.SNR_RANGE_DB)
        self.snr_ax.set_ylabel("SNR (dB)", color=self.SNR_COLOR, fontsize=9)
        self.snr_ax.tick_params(axis="y", colors=self.SNR_COLOR)
        self.crc_line, = ax.plot([], [], color=self.CRC_COLOR, linewidth=1.5, animated=True)
        self.snr_line, = self.snr_ax.plot([], [], color=self.SNR_COLOR, linewidth=1.2, animated=True)

        # Per bucket: [SSBs, decoded, SNR sum, SNRs].
        self.buckets: Dict[int, List[float]] = {}
        self.last: Optional[SsbRow] = None
        self.last_ok_ts: Optional[float] = None
        self.last_snr: Optional[float] = None

    def ingest(self, ctx: TickContext) -> None:
        for row in ctx.new_ssb:
            b = self.buckets.setdefault(int(row.ts // self.BUCKET_S), [0, 0, 0.0, 0])
            b[0] += 1
            if row.crc_ok:
                b[1] += 1
                self.last_ok_ts = row.ts
            if row.snr_db is not None:
                b[2] += row.snr_db
                b[3] += 1
                self.last_snr = row.snr_db
            self.last = row

    @staticmethod
    def _ago(seconds: float) -> str:
        """m:ss, or h:mm:ss."""
        m, sec = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"

    def render(self, ctx: TickContext) -> None:
        now = ctx.now
        oldest = int((now - DISPLAY_WINDOW_S) // self.BUCKET_S) - 1
        for k in [k for k in self.buckets if k < oldest]:
            del self.buckets[k]
        shown = sorted(k for k in self.buckets if k * self.BUCKET_S <= now)
        xs = [(k + 0.5) * self.BUCKET_S - now for k in shown]
        self.crc_line.set_data(xs, [100.0 * self.buckets[k][1] / self.buckets[k][0] for k in shown])
        snr = [(x, self.buckets[k][2] / self.buckets[k][3]) for x, k in zip(xs, shown) if self.buckets[k][3]]
        self.snr_line.set_data([x for x, _ in snr], [y for _, y in snr])

        clock = datetime.fromtimestamp(now).strftime("%H:%M:%S.%f")[:-3]
        if self.last is None:   # still "waiting for the SSB log" (or there's none)
            self.details.set_text(clock)
            return
        since_ok = None if self.last_ok_ts is None else max(0.0, now - self.last_ok_ts)
        if now - self.last.ts > self.STALE_S:
            self.status.set_text(f"SSB log stopped {self._ago(now - self.last.ts)} ago")
            self.status.set_color("gray")
        # elif since_ok is not None and since_ok <= self.OFF_AIR_S:
        #     self.status.set_text("Synchronized with cell")
        #     self.status.set_color(self.ON_AIR_COLOR)
        # else:
        #     self.status.set_text("Cell synchronization lost")
        #     self.status.set_color(self.OFF_AIR_COLOR)
        last_ok = "none" if since_ok is None else self._ago(since_ok)
        snr_text = "" if self.last_snr is None else f"  SNR {self.last_snr:+5.1f} dB"
        self.details.set_text(f"{clock}  SFN {self.last.sfn:4d}{snr_text}  last SSB {last_ok}")

    def artists(self) -> List:
        return [self.crc_line, self.snr_line, self.status, self.details]


class QualityPolarPane(Pane):
    """Polar plot of signal quality for a single direction (DL or UL).

    theta = rnti / 65535 * 2*pi + slow rotation;
    r = 1 - mean(SE)/SE_MAX  where SE = modulation_order * code_rate.
    (closer to centre = better quality / higher throughput efficiency)
    Retransmissions (code_rate == 0) fall back to last known SE per RNTI.
    Active dots black, inactive gray, trails always gray.
    Inactive RNTIs are GC'd after SE_GC_S of no activity.
    """

    SE_WINDOW_S = 5.0            # window for averaging SE per RNTI
    SE_MAX = 5.555               # 64QAM * max_code_rate (6 * 0.926); cap for radius normalisation
    SE_GC_S = 5.0               # drop dots/traces inactive for this long
    TRACE_LEN = 150              # cap stored trace points per RNTI
    ROTATION_RAD_PER_S = (math.pi / 180.0) # ~1 deg/s clockwise drift on active RNTIs
    # Dot size scaling based on transport_block_size (log scale).
    DOT_SIZE_MIN = 0.5          # min scatter marker area (points²)
    DOT_SIZE_MAX = 1600.0         # max scatter marker area
    TBS_LOG_MAX = math.log1p(557416)  # log(1 + max observed TBS) for normalisation
    TBS_GAMMA = 2.0              # >1 squishes small dots, stretches large ones for more contrast
    # Ring labels: the MCS (64QAM table) whose spectral efficiency is about
    # at each grid ring, r = 1 - SE/SE_MAX: SE 1.39 ~ MCS 10, 2.78 ~ 18, 4.17 ~ 22-23.
    RING_LABELS = ((0.75, "MCS 10"), (0.5, "MCS 18"), (0.25, "MCS 22"))
    RING_LABEL_THETA = math.radians(14)   # just clockwise of north
    RING_LABEL_COLOR = "#8c8a85"

    def __init__(self, ax, *, direction: str):
        super().__init__(ax)
        if direction not in ("DL", "UL"):
            raise ValueError(f"direction must be 'DL' or 'UL', got {direction!r}")
        self.direction = direction
        self.want_dl = direction == "DL"
        dir_title = "Downlink" if direction == "DL" else "Uplink"
        ax.set_title(f"{dir_title} Signal Quality", fontsize=TITLE_FONT_SIZE) # Signal quality
        # (modulation order * code rate)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_rlim(0, 1)
        ax.set_rticks([0.25, 0.5, 0.75])
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.grid(True, alpha=0.3)
        for r, label in self.RING_LABELS:
            ax.text(self.RING_LABEL_THETA, r, label, fontsize=8, color=self.RING_LABEL_COLOR,
                    ha="left", va="bottom", zorder=1)
        self.active_dots = ax.scatter([], [], s=[], c=THEME["fg"], zorder=3,
                                        animated=True)
        self.inactive_dots, = ax.plot([], [], marker="o", color="lightgray",
                                      markersize=5, linestyle="", zorder=2,
                                      animated=True)
        self.last_pos: Dict[int, Tuple[float, float]] = {}
        self.trace: Dict[int, List[Tuple[float, float, bool]]] = defaultdict(list)
        # Every RNTI's trail is one line (and its retransmission stretches
        # another), broken between RNTIs by NaNs: a line per RNTI, each drawn
        # through the polar transform on its own, was most of a busy frame.
        self.trace_line, = ax.plot([], [], color=THEME["trace"], linewidth=0.6, alpha=0.6,
                                   zorder=1, animated=True)
        self.trace_retx_line, = ax.plot([], [], color="red", linewidth=0.8, alpha=0.7,
                                        zorder=1, animated=True)
        self.t0: Optional[float] = None

        self.rach_seen: Dict[int, float] = {}
        self.last_dci: Dict[int, float] = {}       # any direction — used for activity indicator
        self.last_dir_dci: Dict[int, float] = {}   # this direction only — used for GC
        self.last_retx: Dict[int, bool] = {}        # True if last dir DCI was a retransmission
        self.rnti_se: Dict[int, Deque[Tuple[float, float]]] = defaultdict(deque)
        self.last_data_se: Dict[int, float] = {}
        self.last_tbs: Dict[int, float] = {}

    def ingest(self, ctx: TickContext) -> None:
        for rach in ctx.new_rach:
            self.rach_seen.setdefault(rach.rnti, rach.ts)
        for dci in ctx.new_dci:
            self.last_dci[dci.rnti] = dci.ts
            if dci.is_dl != self.want_dl:
                continue
            self.last_dir_dci[dci.rnti] = dci.ts
            self.last_retx[dci.rnti] = (dci.se == 0.0)
            if dci.se > 0.0:
                self.last_data_se[dci.rnti] = dci.se
                self.last_tbs[dci.rnti] = dci.bits
                self.rnti_se[dci.rnti].append((dci.ts, dci.se))
            else:
                # Retransmission (code_rate == 0): reuse last known SE so the
                # dot doesn't vanish or jump to the edge during HARQ rounds.
                prev = self.last_data_se.get(dci.rnti)
                if prev is not None:
                    self.rnti_se[dci.rnti].append((dci.ts, prev))

    def render(self, ctx: TickContext) -> None:
        # Prune SE deques older than the averaging window.
        se_cutoff = ctx.now - self.SE_WINDOW_S
        for rnti in list(self.rnti_se):
            dq = self.rnti_se[rnti]
            while dq and dq[0][0] < se_cutoff:
                dq.popleft()
            if not dq:
                del self.rnti_se[rnti]

        # Activity check.
        active_rntis = set()
        for rnti, rt in self.rach_seen.items():
            last = max(rt, self.last_dci.get(rnti, rt))
            if ctx.now - last < ACTIVE_TIMEOUT_S:
                active_rntis.add(rnti)

        if self.t0 is None:
            self.t0 = ctx.now
        rot = self.ROTATION_RAD_PER_S * (ctx.now - self.t0)
        for rnti, dq in self.rnti_se.items():
            mean_se = sum(s for _, s in dq) / len(dq)
            theta = (rnti / 65535.0) * 8.0 * math.pi + rot
            r = max(0.0, min(1.0, 1.0 - mean_se / self.SE_MAX))
            self.last_pos[rnti] = (theta, r)
            tr = self.trace[rnti]
            is_retx = self.last_retx.get(rnti, False)
            if not tr or tr[-1][:2] != (theta, r):
                tr.append((theta, r, is_retx))
                if len(tr) > self.TRACE_LEN:
                    del tr[:len(tr) - self.TRACE_LEN]

        gc_cutoff = ctx.now - self.SE_GC_S
        for rnti in list(self.last_pos):
            last_seen = max(self.rach_seen.get(rnti, 0.0), self.last_dir_dci.get(rnti, 0.0))
            if last_seen < gc_cutoff:
                self.last_pos.pop(rnti, None)
                self.trace.pop(rnti, None)

        nan = float("nan")
        trace_t: List[float] = []
        trace_r: List[float] = []
        retx_t: List[float] = []
        retx_r: List[float] = []
        for tr in self.trace.values():
            trace_t += [p[0] for p in tr]
            trace_r += [p[1] for p in tr]
            trace_t.append(nan); trace_r.append(nan)
            # Retx-only segments; NaN breaks the line between non-consecutive retx runs.
            prev_retx = False
            for theta_p, r_p, retx_p in tr:
                if retx_p:
                    retx_t.append(theta_p); retx_r.append(r_p)
                    prev_retx = True
                elif prev_retx:
                    retx_t.append(nan); retx_r.append(nan)
                    prev_retx = False
            if prev_retx:
                retx_t.append(nan); retx_r.append(nan)
        self.trace_line.set_data(trace_t, trace_r)
        self.trace_retx_line.set_data(retx_t, retx_r)

        active_t, active_r, active_s, active_c, inactive_t, inactive_r = [], [], [], [], [], []
        for rnti, (theta, r) in self.last_pos.items():
            if rnti in active_rntis:
                active_t.append(theta)
                active_r.append(r)
                tbs = self.last_tbs.get(rnti, 0.0)
                norm = (math.log1p(tbs) / self.TBS_LOG_MAX) ** self.TBS_GAMMA
                size = .1 * (self.DOT_SIZE_MIN + norm * (self.DOT_SIZE_MAX - self.DOT_SIZE_MIN))
                active_s.append(size)
                active_c.append("red" if self.last_retx.get(rnti, False) else THEME["fg"])
            else:
                inactive_t.append(theta); inactive_r.append(r)
        # set_offsets needs an (N, 2) array; an empty list converts to 1-D
        # via np.asanyarray and then fails matplotlib's offsets[:, 0] index.
        if active_t:
            self.active_dots.set_offsets(list(zip(active_t, active_r)))
        else:
            self.active_dots.set_offsets(np.empty((0, 2)))
        self.active_dots.set_sizes(active_s)
        if active_c:
            self.active_dots.set_facecolors(active_c)
        # disabled for now.
        # self.inactive_dots.set_data(inactive_t, inactive_r)

    def artists(self) -> List:
        # Under manual blit, draw order follows this list rather than zorder,
        # so render active dots last to keep them visually on top.
        return [self.trace_line, self.trace_retx_line, self.inactive_dots, self.active_dots]


class SchedulerPane(Pane):
    """Bottom row: PRB allocations across time and frequency.

    X axis (time): derived from system_frame_index, slot_index, and the
    in-slot time_start/time_length symbols — NOT from the DCI timestamp
    (the time a row was written, which under load trails its slot by a
    varying amount). Each frame is 10 ms, each slot is 10/slots_per_frame ms
    (auto-detected from the largest slot_index seen), each symbol is
    slot_ms/14.

    The SFN wraps every 1024 frames, so it's unwrapped into an absolute frame
    count that only moves forward (see _place()): a row a few frames behind
    the newest is just out of order (NR-Scope's decode workers finish out of
    order), but any bigger drop is a forward skip. When NR-Scope's decoding
    falls behind real time, its slot ring buffer overflows and it skips
    ahead by a whole ring (16384 slots, 819.2 frames at 20 slots/frame),
    which shows up as the SFN dropping by ~205. Read as forward, the pane
    jumps ahead with the data instead of freezing until the SFN catches up.

    Y axis (frequency): PRB index. A DCI's PRBs needn't be contiguous (DL
    grants are mostly a bitmap of 16-PRB groups), so each DCI is one box per
    run of consecutive PRBs (DciRow.prb_runs, from prb_bitmap_hex; older logs
    without it get one box, frequency_start + frequency_length PRBs).

    Boxes are in the RNTI's color, outlined in black. Boxes are stored
    in absolute ms coordinates and shifted each frame so the most-recent
    box's right edge sits at x=0; boxes that fall fully off-window are pruned.
    All boxes are one PolyCollection, rebuilt and drawn in one call each
    frame: a patch per box (adding, moving and drawing each) was most of a
    busy frame.

    "Now" (x=0) follows the newest box's right edge through a DisplayClock,
    in slot time: it moves with the wall clock between rows instead of
    jumping with each one, so in quiet stretches (a few rows a second) the
    boxes scroll smoothly; new boxes come in from the right. (Not the
    display clock itself: under load, rows trail their slots by a varying
    amount, up to a second or so.) With no grants for COAST_AFTER_S of
    display time (the cell is idle, or off the air), it coasts on the wall
    clock, so the last boxes scroll away instead of freezing in place.
    """

    DISPLAY_WINDOW_MS = 200.0
    SFN_WRAP = 1024
    NEAR_FRAMES = 50          # within this of the newest row (either way): no jump
    TIME_TOL_FRAMES = 150     # or within this of where its timestamp puts it: no jump
    LONG_GAP_S = 5.0          # after a gap this long, a row's SFN can't be checked: taken as is
    JUMP_CONFIRM_ROWS = 3     # rows that must agree before a jump is taken
    SYMBOLS_PER_SLOT = 14
    BOX_EDGECOLOR = "black"
    BOX_LINEWIDTH = 0.5
    # RENDER_INTERVAL_MS = 50   # render every animation tick for smooth box motion
    Y_MAX = 280                 # fixed ylim ceiling (100 MHz @ 30 kHz ~ 273 PRBs)
    COAST_AFTER_S = 3.0         # no grants for this long: "now" coasts on the wall clock

    def __init__(self, ax, *, color_map: RntiColorMap, downlink_only: bool = False):
        super().__init__(ax)
        self.color_map = color_map
        self.downlink_only = downlink_only   # draw DL grants (DCI 1_x) only
        ax.set_title("MAC Scheduling", fontsize=TITLE_FONT_SIZE)
        ax.set_xlabel("milliseconds ago")
        # Tight against the tick labels: at the figure's left edge, the
        # default pad pushes the label's top out of the window.
        ax.set_ylabel("frequency (PRB index)", labelpad=0)
        ax.set_xlim(-self.DISPLAY_WINDOW_MS, 0)
        ax.set_ylim(0, self.Y_MAX)
        ax.grid(True, alpha=0.3)

        # SFN unwrapping (see _place()): the newest row's SFN and absolute
        # frame, and rows held back until a jump is confirmed.
        self.ref_sfn: Optional[int] = None
        self.ref_frame = 0
        self.ref_ts = 0.0     # the newest row's timestamp
        self.pending: List[DciRow] = []
        # Detected from observed slot_index. 5G allows 10 / 20 / 40 slots/frame.
        self.slots_per_frame = 10

        # Each box: (abs_left_ms, abs_right_ms, freq_start, freq_length, color).
        self.boxes: List[Tuple[float, float, int, int, object]] = []
        self.max_prb = 100
        self.now_ms = 0.0
        self.newest_ms: Optional[float] = None   # the newest box's right edge
        self.newest_ts: Optional[float] = None   # the newest grant's row timestamp
        self.clock = DisplayClock() if SMOOTH_CLOCK else None
        self.collection = PolyCollection([], edgecolors=self.BOX_EDGECOLOR,
                                         linewidths=self.BOX_LINEWIDTH, animated=True)
        ax.add_collection(self.collection, autolim=False)

    def _frame_offset(self, sfn: int, ref: int) -> int:
        """sfn - ref in frames, the nearest way round the 1024-frame wrap."""
        half = self.SFN_WRAP // 2
        return (sfn - ref + half) % self.SFN_WRAP - half

    def _advance_ref(self, dci: DciRow, frame: int) -> None:
        if frame > self.ref_frame:
            self.ref_sfn, self.ref_frame, self.ref_ts = dci.sfn, frame, max(self.ref_ts, dci.ts)

    def _place(self, dci: DciRow) -> List[Tuple[DciRow, int]]:
        """Unwrap dci's SFN: returns the rows now ready to draw, each with its
        absolute frame number. Normally that's just dci: a row near (within
        NEAR_FRAMES of) the newest one, or near (TIME_TOL_FRAMES) where its
        timestamp says the SFN has got to since the newest one (in quiet
        stretches rows are often more than NEAR_FRAMES apart), or after a gap
        of more than LONG_GAP_S (the cell went quiet or off the air, and may
        have restarted its SFN), when there's nothing to check it against.
        Any other row starts a possible jump (NR-Scope skipping ahead a slot
        ring, which moves the SFN ~8 s more than the time), taken forward by
        however far the SFN moved mod 1024, but held until JUMP_CONFIRM_ROWS
        rows agree on it. That way a stray row from before a skip, written
        after it, doesn't move the pane (it's dropped, like rows that turn up
        near the newest again while a jump is pending)."""
        if self.ref_sfn is None:
            self.ref_sfn, self.ref_frame, self.ref_ts = dci.sfn, dci.sfn, dci.ts
            return [(dci, dci.sfn)]
        offset = self._frame_offset(dci.sfn, self.ref_sfn)
        if abs(offset) <= self.NEAR_FRAMES:
            self.pending = []   # the far rows were strays
            frame = self.ref_frame + offset
            self._advance_ref(dci, frame)
            return [(dci, frame)]
        elapsed = dci.ts - self.ref_ts
        predicted = self.ref_frame + round(elapsed * 100)   # 10 ms frames
        frame = predicted + self._frame_offset(dci.sfn, predicted % self.SFN_WRAP)
        if elapsed > self.LONG_GAP_S or abs(frame - predicted) <= self.TIME_TOL_FRAMES:
            self.pending = []
            self._advance_ref(dci, frame)
            return [(dci, frame)]
        if self.pending and abs(self._frame_offset(dci.sfn, self.pending[0].sfn)) <= self.NEAR_FRAMES:
            self.pending.append(dci)
        else:
            self.pending = [dci]
        if len(self.pending) < self.JUMP_CONFIRM_ROWS:
            return []
        # Jump forward (never back) to where the pending rows are.
        first = self.pending[0]
        self.ref_frame += (first.sfn - self.ref_sfn) % self.SFN_WRAP
        self.ref_sfn, self.ref_ts = first.sfn, first.ts
        rows, self.pending = self.pending, []
        placed = []
        for row in rows:
            frame = self.ref_frame + self._frame_offset(row.sfn, self.ref_sfn)
            self._advance_ref(row, frame)
            placed.append((row, frame))
        return placed

    def ingest(self, ctx: TickContext) -> None:
        for new in ctx.new_dci:
            if self.downlink_only and not new.is_dl:
                continue
            for dci, abs_frame in self._place(new):
                self._add_box(dci, abs_frame)

    def _add_box(self, dci: DciRow, abs_frame: int) -> None:
        # Auto-detect SCS: slot_index <= 9 → 10 spf, ≤ 19 → 20, ≤ 39 → 40.
        if dci.slot >= self.slots_per_frame:
            if dci.slot < 10:
                self.slots_per_frame = 10
            elif dci.slot < 20:
                self.slots_per_frame = 20
            else:
                self.slots_per_frame = 40

        ms_per_slot = 10.0 / self.slots_per_frame
        ms_per_symbol = ms_per_slot / self.SYMBOLS_PER_SLOT
        left_ms = (abs_frame * 10.0
                   + dci.slot * ms_per_slot
                   + dci.time_start * ms_per_symbol)
        width_ms = max(0.001, dci.time_length * ms_per_symbol)
        right_ms = left_ms + width_ms

        color = self.color_map.get(dci.rnti)
        for prb_start, prb_count in dci.prb_runs:
            self.boxes.append((left_ms, right_ms, prb_start, prb_count, color))
            self.max_prb = max(self.max_prb, prb_start + prb_count)
        if self.newest_ms is None or right_ms > self.newest_ms:
            self.newest_ms = right_ms
        if self.newest_ts is None or dci.ts > self.newest_ts:
            self.newest_ts = dci.ts

    def render(self, ctx: TickContext) -> None:
        if self.newest_ms is not None:
            if self.clock is None:
                self.now_ms = self.newest_ms
            elif ctx.now - self.newest_ts > self.COAST_AFTER_S:
                self.now_ms = self.clock.coast() * 1000.0
            else:
                self.now_ms = self.clock.advance(self.newest_ms / 1000.0) * 1000.0

        # Prune fully off-window boxes.
        cutoff = self.now_ms - self.DISPLAY_WINDOW_MS
        self.boxes = [box for box in self.boxes if box[1] >= cutoff]

        # Shift the boxes so the latest box's right edge sits at x=0.
        if self.boxes:
            left, right, start, count = (np.array(col, dtype=float)
                                         for col in zip(*(box[:4] for box in self.boxes)))
            x0, x1, y0, y1 = left - self.now_ms, right - self.now_ms, start, start + count
            verts = np.stack([np.column_stack(corner) for corner in
                              ((x0, y0), (x0, y1), (x1, y1), (x1, y0))], axis=1)
        else:
            verts = np.empty((0, 4, 2))
        self.collection.set_verts(verts)
        self.collection.set_facecolor([box[4] for box in self.boxes])

    def artists(self) -> List:
        return [self.collection]


class ClusteringPane(Pane):
    """gs[1, 0]: streaming PCA + KMeans visualization. Uses the
    persistent-artists path in streaming_clustering_5g — render() mutates
    pre-built scatters/lines/texts in place; the artists are animated and
    returned from artists() so blit can draw them every tick. No forced
    canvas redraws, so the rest of the figure no longer flashes."""

    def __init__(self, fig, gs_cell, *, train_threshold=200, k=4,
                 cluster_defs=None):
        # If cluster defs are provided, the file dictates k (so our layout
        # column count matches the saved centroids); otherwise k is taken
        # from the kwarg.
        if cluster_defs is not None:
            sc = StreamingClustering.load(cluster_defs,
                                          max_inference_points=500)
            k = sc.k
        else:
            sc = StreamingClustering(
                train_threshold=train_threshold, k=k,
                max_inference_points=500,
            )

        # 5 subgrid rows: PCA, gap (inset C-titles), insets, gap, header
        # band. The header band is itself an axes (frame off) so the
        # caption is owned by an axes — required for blit, which routes
        # draws through ax.draw_artist().
        #   height_ratios[1] = PCA → centroid-plot gap.
        #   height_ratios[3] = centroid-plot → caption gap.
        sub_gs = gs_cell.subgridspec(
            5, k, height_ratios=[22, 2, 10, .1, 3], hspace=0, wspace=0.30,
        )
        main_ax = fig.add_subplot(sub_gs[0, :])
        insets = [fig.add_subplot(sub_gs[2, i]) for i in range(k)]
        header_ax = fig.add_subplot(sub_gs[4, :])
        super().__init__(main_ax)

        self.layout = sc_setup_layout(main_ax, insets, header_ax, k=k,
                                      animated=True)
        main_ax.title.set_fontsize(TITLE_FONT_SIZE)   # match the other panes
        if THEME_NAME == "dark":
            self._restyle_dark()
        self.sc = sc

        # If we loaded pre-computed defs, apply axis bounds before the
        # initial canvas.draw so the blit background captures the correct
        # tick labels. (Otherwise the cache freezes at the empty-axes
        # default and the data appears under wrong-looking ticks.)
        if sc.xlim is not None:
            main_ax.set_xlim(sc.xlim)
            main_ax.set_ylim(sc.ylim)
            self.layout["_main_lims_applied"] = True
        if sc.repr_xlim is not None:
            for sub in insets:
                sub.set_xlim(sc.repr_xlim)
                sub.set_ylim(sc.repr_ylim)
            self.layout["_repr_lims_applied"] = True

        # When sc is in the training phase at startup (online-training
        # path), the lims are still unknown. Once fit completes the lims
        # change and the cached tick labels go stale, so we trigger one
        # canvas redraw at the transition to refresh the blit background.
        self._needs_bg_refresh_on_inference = (
            sc.phase == StreamingClustering.PHASE_TRAINING
        )

    def _restyle_dark(self) -> None:
        """streaming_clustering_5g styles its artists for a white background:
        recolor its dark text and centroid markers, and drop the insets'
        white fill."""
        layout = self.layout
        for ax in (layout["main"], layout["header_ax"], *layout["insets"]):
            for text in ax.texts:
                if sum(matplotlib.colors.to_rgb(text.get_color())) < 1.5:
                    text.set_color(THEME["fg"])
            ax.set_facecolor(THEME["bg"])
        layout["artists"]["centers_scatter"].set_color(THEME["fg"])

    def ingest(self, ctx: TickContext) -> None:
        for dci in ctx.new_dci:
            if not dci.is_dl:
                continue
            self.sc.feed_csv_row({
                "system_frame_index": str(dci.sfn),
                "slot_index": str(dci.slot),
                "rnti": str(dci.rnti),
                "mcs_index": str(dci.mcs),
                # DciRow flags retx via se==0 (code_rate==0); rebuild rv from that.
                "redundancy_version": "0" if dci.se > 0.0 else "1",
                "transport_block_size": str(int(dci.bits)),
                # streaming_clustering_5g treats CSV column "nof_re" as a
                # PRB-count proxy (see load_df_from_sample_csv's rename). We
                # don't carry nof_re in DciRow, so synthesize: PRBs × symbols
                # × 12 REs/RB/symbol.
                "nof_re": str(dci.freq_length * dci.time_length * 12),
            })

    def render(self, ctx: TickContext) -> None:
        sc_render(self.layout, self.sc)
        if (self._needs_bg_refresh_on_inference
                and self.sc.phase == StreamingClustering.PHASE_INFERENCE):
            self.ax.figure.canvas.draw_idle()
            self._needs_bg_refresh_on_inference = False

    def artists(self) -> List:
        return self.layout["all_animated_artists"]


class CellScoutPane(Pane):
    """Scan mode, top-left: what the cell search has found so far.

    A count line (cells detected / MIBs decoded / SIB1s decoded), a full-width
    row left for ScanProgressPane (progress_cell), and two panels of the
    detected cells: an SNR density curve (one curve for all cells, with a rug
    of the individual values) and an operator histogram. A cell is one
    cell_key; when several sensors
    report the same cell it is counted once, with its best SNR and whatever
    MIB/SIB1/operator any report decoded. The figure is small and changes
    rarely, so render() rebuilds the panels and asks for a full redraw (no blit)."""

    RENDER_INTERVAL_MS: float = 250.0
    UNKNOWN = "Unknown"
    UNKNOWN_COLOR = THEME["unknown"]
    SNR_GRID_DB = np.linspace(-30.0, 20.0, 301)   # where the SNR density is evaluated
    SNR_MIN_BANDWIDTH_DB = 1.0
    PDF_COLOR = "#2a78d6"
    SMALL_TITLE_FONT_SIZE = 12

    def __init__(self, fig, gs_cell):
        sub_gs = gs_cell.subgridspec(3, 2, height_ratios=[0.2, 0.8, 1])
        header_ax = fig.add_subplot(sub_gs[0, :])
        super().__init__(header_ax)
        self.progress_cell = sub_gs[1, :]
        self.snr_ax = fig.add_subplot(sub_gs[2, 0])
        self.op_ax = fig.add_subplot(sub_gs[2, 1])

        header_ax.axis("off")
        self.counts_text = header_ax.text(
            0.5, 0.5, "", transform=header_ax.transAxes,
            ha="center", va="center", fontsize=COUNTS_FONT_SIZE)

        # cell_key -> merged state: best snr, mno, mno_hint, mib, sib1
        self.cells: Dict[str, dict] = {}
        self._dirty = True        # draw the empty state on first render
        ANONYMIZER.subscribe(self._on_anonymize)

    def _on_anonymize(self) -> None:
        # Redraw now: render() otherwise only runs when new data arrives.
        self._dirty = True
        self.render(None)

    def ingest(self, ctx: ScanTickContext) -> None:
        for row in ctx.new_cells:
            cell = self.cells.get(row.cell_key)
            if cell is None:
                cell = self.cells[row.cell_key] = {
                    "snr": row.snr_db,
                    "mno": "", "mno_hint": "", "mib": False, "sib1": False,
                }
            cell["snr"] = max(cell["snr"], row.snr_db)
            cell["mno"] = cell["mno"] or row.mno
            cell["mno_hint"] = cell["mno_hint"] or row.mno_hint
            cell["mib"] = cell["mib"] or row.mib_ok
            cell["sib1"] = cell["sib1"] or row.sib1_ok
            if self._operator(cell) != self.UNKNOWN:
                ANONYMIZER.alias(self._operator(cell))   # stand-ins follow first-seen order
            self._dirty = True

    def _operator(self, cell: dict) -> str:
        for name in (cell["mno"], cell["mno_hint"]):
            if name and name.lower() != "unknown":   # cellscout writes "unknown"
                return name
        return self.UNKNOWN

    def render(self, ctx: Optional[ScanTickContext]) -> None:
        if not self._dirty:
            return
        self._dirty = False
        cells = list(self.cells.values())

        n_mib = sum(c["mib"] for c in cells)
        n_sib1 = sum(c["sib1"] for c in cells)
        self.counts_text.set_text(
            f"Cells detected: {len(cells)}     MIBs decoded: {n_mib}     "
            f"SIB1s decoded: {n_sib1}")

        # Operator bars: the poster's three carriers, any others, then
        # Unknown. Anonymized, stand-in letters instead (at least A, B, C, so
        # the chart's shape is there before any cell is seen).
        ops = [self._operator(c) for c in cells]
        if ANONYMIZER.on:
            labels = ANONYMIZER.letters(minimum=len(OPERATOR_COLORS))
            label_of = {op: ANONYMIZER.alias(op) for op in set(ops) - {self.UNKNOWN}}
            colors = {label: ANONYMIZER.letter_color(label) for label in labels}
        else:
            seen = set(ops) - {self.UNKNOWN}
            labels = list(OPERATOR_COLORS) + sorted(seen - set(OPERATOR_COLORS))
            label_of = {op: op for op in seen}
            colors = {label: ANONYMIZER.color(label) for label in labels}
        label_of[self.UNKNOWN] = self.UNKNOWN
        labels.append(self.UNKNOWN)
        colors[self.UNKNOWN] = self.UNKNOWN_COLOR

        self._density(self.snr_ax, "SNR PDF of detected cells", np.array([c["snr"] for c in cells]),
                      xlabel="SNR (dB)")
        op_totals = {label: np.zeros(len(labels)) for label in labels}
        for op in ops:
            label = label_of[op]
            op_totals[label][labels.index(label)] += 1
        self._stacked(self.op_ax, "Operator", np.arange(len(labels)), 0.8,
                      op_totals, colors)
        self.op_ax.set_xticks(np.arange(len(labels)), labels)

        self.ax.figure.canvas.draw_idle()

    def _stacked(self, ax, title: str, xs, width, heights_by_op: Dict[str, np.ndarray],
                 colors: Dict[str, str]) -> None:
        ax.cla()
        ax.set_title(title, fontsize=self.SMALL_TITLE_FONT_SIZE)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.yaxis.get_major_locator().set_params(integer=True)
        bottom = np.zeros(len(xs))
        for op, heights in heights_by_op.items():
            if heights.any():
                ax.bar(xs, heights, width=width, bottom=bottom, color=colors[op],
                       edgecolor=THEME["bg"], linewidth=0.5)
                bottom = bottom + heights
        ax.set_ylim(0, max(1.0, bottom.max() if len(bottom) else 0.0) * 1.15)
        # Fixed x range, so the category labels sit in place before any bars exist.
        ax.set_xlim(min(xs) - width * 0.75, max(xs) + width * 0.75)

    def _density(self, ax, title: str, values: np.ndarray, xlabel: Optional[str] = None) -> None:
        """Gaussian kernel density estimate of values over SNR_GRID_DB, with a
        rug of the values themselves. Bandwidth by Silverman's rule."""
        ax.cla()
        ax.set_title(title, fontsize=self.SMALL_TITLE_FONT_SIZE)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        grid = self.SNR_GRID_DB
        ax.set_xlim(grid[0], grid[-1])
        if len(values) == 0:
            ax.set_ylim(0, 1)
            return
        sigma = values.std() if len(values) > 1 else 0.0
        bw = max(self.SNR_MIN_BANDWIDTH_DB, 1.06 * sigma * len(values) ** -0.2)
        z = (grid[:, None] - values[None, :]) / bw
        pdf = np.exp(-0.5 * z * z).sum(axis=1) / (len(values) * bw * math.sqrt(2 * math.pi))
        ax.fill_between(grid, pdf, color=self.PDF_COLOR, alpha=0.15, linewidth=0)
        ax.plot(grid, pdf, color=self.PDF_COLOR, linewidth=1.5)
        top = pdf.max() * 1.15
        ax.set_ylim(0, top)
        ax.vlines(values, 0, 0.06 * top, color=self.PDF_COLOR, linewidth=0.8, alpha=0.6)

    def artists(self) -> List:
        return []


class ScanProgressPane(Pane):
    """Scan mode: cellscout's progress through the bands, drawn like a radio dial.

    Each NR band cellscout sweeps is a line segment with its edge frequencies
    at the ends, side by side with only small gaps between them, so spectrum
    between the bands takes no room.
    Decoded cells light red "reception" lights sitting on the segments, at
    their center frequencies; cells on the exact same frequency share one
    bigger light, labeled with the count. A cursor (a triangle under the
    dial and one above the lights, joined by a needle) marks the frequency
    cellscout is checking (from the candidates feed) and glides across the
    gaps between bands. A new decode flashes its light and
    the cursor.

    Everything is drawn in one axes in "strip" coordinates (0..1 each way).
    The dial is static; the cursor and lights are animated every frame by
    blitting just this axes."""

    RENDER_INTERVAL_MS: float = float(REDRAW_INTERVAL_MS)
    # NR downlink bands cellscout sweeps (US plan): (label, low MHz, high MHz).
    BANDS = (("n71", 617, 652), ("n12", 729, 746), ("n5", 869, 894),
             ("n2/25", 1930, 1995), ("n66", 2110, 2200), ("n41", 2496, 2690),
             ("n77/78", 3300, 4200))
    # Segment length ~ max(span, MIN_SPAN_MHZ) ** WIDTH_POWER: keeps the
    # 900 MHz-wide n77 from squeezing the 17 MHz-wide n12 to nothing, and
    # leaves room for a narrow band's two edge labels.
    WIDTH_POWER = 0.5
    MIN_SPAN_MHZ = 45
    GAP = 0.02                  # between segments, fraction of the strip
    EDGE_MARGIN = 0.03          # at each end of the strip
    # Blit this far past the axes: a light's glow near the edge reaches outside it.
    BLIT_PAD_PX = 32
    LIGHT_Y = 0.53
    DIAL_Y = LIGHT_Y + 0.01 # - 0.07     # the band segments, just under the lights so they sit on them
    FREQ_LABEL_Y = DIAL_Y - 0.06
    BAND_LABEL_Y = 0.13         # low enough to clear the cursor's SCS label
    CAP_HALF = 0.05             # half-height of a segment's end caps
    # The cursor: an upward triangle under the dial and a downward one just
    # above the lights, joined by a needle that runs only between their tips.
    # Both markers have their tip at the origin.
    CURSOR_UP = [(-0.5, -0.866), (0.5, -0.866), (0.0, 0.0), (-0.5, -0.866)]
    CURSOR_DOWN = [(-0.5, 0.866), (0.5, 0.866), (0.0, 0.0), (-0.5, 0.866)]
    CURSOR_SIZE = 13            # marker size, points
    CURSOR_BOTTOM_GAP_PT = 13    # lower triangle's tip, below the dial
    CURSOR_TOP_GAP_PT = 11      # upper triangle's tip, above a light's center
    SCS_LABEL_GAP_PT = 2        # SCS label's top, below the lower triangle
    LIGHT_COLOR = "#ff2d20"
    LIGHT_EDGE = "#ff9c94"
    LIGHT_SIZE = 70.0           # core marker area (points^2) for one cell
    CURSOR_TAU_S = 0.25         # cursor easing time constant
    FLASH_S = 1.2               # how long a decode flash lasts
    FRESH_S = 3.0               # only decodes this recent (data time) flash

    def __init__(self, ax):
        super().__init__(ax)
        ax.set_title("Band Scan", fontsize=CellScoutPane.SMALL_TITLE_FONT_SIZE)
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        # (low MHz, high MHz, left x, right x) per band, in strip coordinates.
        weights = [max(hi - lo, self.MIN_SPAN_MHZ) ** self.WIDTH_POWER for _, lo, hi in self.BANDS]
        avail = 1 - 2 * self.EDGE_MARGIN - self.GAP * (len(self.BANDS) - 1)
        self.segments: List[Tuple[float, float, float, float]] = []
        self.freq_labels: List = []     # hidden in anonymize mode
        x = self.EDGE_MARGIN
        for (label, lo, hi), w in zip(self.BANDS, weights):
            x1 = x + avail * w / sum(weights)
            self.segments.append((lo, hi, x, x1))
            style = dict(color=THEME["edge"], lw=1.2, solid_capstyle="butt")
            ax.plot([x, x1], [self.DIAL_Y, self.DIAL_Y], **style)
            for xe in (x, x1):
                ax.plot([xe, xe], [self.DIAL_Y - self.CAP_HALF, self.DIAL_Y + self.CAP_HALF], **style)
            ax.text((x + x1) / 2, self.BAND_LABEL_Y, label, ha="center", va="top",
                    fontsize=8, color=THEME["fg"], alpha=0.75)
            for xe, freq, ha in ((x, lo, "left"), (x1, hi, "right")):
                self.freq_labels.append(ax.text(
                    xe, self.FREQ_LABEL_Y, f"{freq:g}", ha=ha, va="top", fontsize=7,
                    color=THEME["fg"], alpha=0.8, visible=not ANONYMIZER.on))
            x = x1 + self.GAP

        self.needle, = ax.plot([], [], color=THEME["fg"], alpha=0.9, lw=1, animated=True)
        self.cursor_up, = ax.plot([], [], marker=self.CURSOR_UP, linestyle="",
                                  markersize=self.CURSOR_SIZE, color=THEME["fg"], animated=True)
        self.cursor_down, = ax.plot([], [], marker=self.CURSOR_DOWN, linestyle="",
                                    markersize=self.CURSOR_SIZE, color=THEME["fg"],
                                    animated=True, clip_on=False)
        # The SSB SCS of the pass the cursor is on, under the lower triangle.
        self.scs_label = ax.annotate("", (0, 0), xytext=(0, 0), textcoords="offset points",
                                     ha="center", va="top", fontsize=7, fontstyle="italic",
                                     color=THEME["fg"], animated=True, annotation_clip=False)
        self.halo = ax.scatter([], [], s=[], linewidths=0, animated=True, zorder=3,
                               clip_on=False)
        self.glow = ax.scatter([], [], s=[], linewidths=0, animated=True, zorder=4,
                               clip_on=False)
        self.core = ax.scatter([], [], s=[], c=self.LIGHT_COLOR, edgecolors=self.LIGHT_EDGE,
                               linewidths=1, animated=True, zorder=5, clip_on=False)
        self.count_texts: Dict[float, object] = {}
        # The animated pieces can reach outside the axes (clip_on=False) and
        # don't belong in its layout; while still empty they'd also report a
        # bogus extent at the figure's corner and collapse the layout.
        for art in self.artists():
            art.set_in_layout(False)

        # freq (MHz, 2 decimals) -> {"cells": set of cell_keys, "flash_at": monotonic s}
        self.lights: Dict[float, dict] = {}
        self._target: Optional[float] = None     # latest candidate frequency (MHz)
        self._target_scs: Optional[int] = None   # its pass's SSB SCS (kHz)
        self._have_candidates = False
        self._x: Optional[float] = None          # eased cursor position (strip coords)
        self._cursor_flash_at = -math.inf
        self._last_frame = time.monotonic()
        self._background = None
        ax.figure.canvas.mpl_connect("draw_event", self._grab_background)
        ANONYMIZER.subscribe(self._on_anonymize)

    def _on_anonymize(self) -> None:
        for label in self.freq_labels:
            label.set_visible(not ANONYMIZER.on)
        self.ax.figure.canvas.draw_idle()

    def ingest(self, ctx: ScanTickContext) -> None:
        if ctx.new_candidates:
            self._have_candidates = True
            self._target = ctx.new_candidates[-1].freq_mhz
            self._target_scs = ctx.new_candidates[-1].scs_khz
        now = time.monotonic()
        for row in ctx.new_cells:
            if not row.mib_ok:
                continue
            light = self.lights.setdefault(round(row.center_freq_mhz, 2),
                                           {"cells": set(), "flash_at": -math.inf})
            if row.cell_key in light["cells"]:
                continue
            light["cells"].add(row.cell_key)
            if not self._have_candidates:      # no candidates feed: follow the decodes
                self._target = row.center_freq_mhz
            if row.ts >= ctx.now - self.FRESH_S:
                light["flash_at"] = self._cursor_flash_at = now

    def _strip_x(self, freq: float) -> float:
        """Frequency -> strip x. Frequencies between two bands map into the gap
        between their segments, so the cursor glides across."""
        segs = self.segments
        if freq <= segs[0][0]:
            return segs[0][2]
        for k, (lo, hi, left, right) in enumerate(segs):
            if freq <= hi:
                return left + (freq - lo) / (hi - lo) * (right - left)
            if k + 1 < len(segs) and freq < segs[k + 1][0]:
                nlo, _, nleft, _ = segs[k + 1]
                return right + (freq - hi) / (nlo - hi) * (nleft - right)
        return segs[-1][3]

    def render(self, ctx: Optional[ScanTickContext]) -> None:
        now = time.monotonic()
        dt, self._last_frame = now - self._last_frame, now
        if self._target is not None:
            target = self._strip_x(self._target)
            if self._x is None:
                self._x = target
            else:
                self._x += (target - self._x) * (1 - math.exp(-dt / self.CURSOR_TAU_S))
            flash = self._flash(self._cursor_flash_at, now)
            bottom = self.DIAL_Y - self._pts_to_y(self.CURSOR_BOTTOM_GAP_PT)
            top = self.LIGHT_Y + self._pts_to_y(self.CURSOR_TOP_GAP_PT)
            color = self._blend(THEME["fg"], self.LIGHT_COLOR, flash)
            for marker, y in ((self.cursor_up, bottom), (self.cursor_down, top)):
                marker.set_data([self._x], [y])
                marker.set_color(color)
                marker.set_markersize(self.CURSOR_SIZE + 6 * flash)
            self.needle.set_data([self._x, self._x], [bottom, top])
            # The marker's path is scaled so its 0.866-tall triangle spans half the size.
            self.scs_label.xy = (self._x, bottom)
            self.scs_label.xyann = (0, -(0.5 * (self.CURSOR_SIZE + 6 * flash) + self.SCS_LABEL_GAP_PT))
            self.scs_label.set_text(f"{self._target_scs} kHz SCS" if self._target_scs else "")

        freqs = sorted(self.lights)
        if freqs:
            xs = [self._strip_x(f) for f in freqs]
            n = np.array([len(self.lights[f]["cells"]) for f in freqs], dtype=float)
            fl = np.array([self._flash(self.lights[f]["flash_at"], now) for f in freqs])
            offsets = np.column_stack([xs, np.full(len(freqs), self.LIGHT_Y)])
            core = self.LIGHT_SIZE * (1 + 0.7 * (n - 1))
            red = matplotlib.colors.to_rgb(self.LIGHT_COLOR)
            for art, size, alpha in ((self.halo, core * 7 * (1 + 1.5 * fl), 0.10 + 0.35 * fl),
                                     (self.glow, core * 2.6 * (1 + 0.8 * fl), 0.28 + 0.35 * fl)):
                art.set_offsets(offsets)
                art.set_sizes(size)
                art.set_facecolors([(*red, a) for a in alpha])
            self.core.set_offsets(offsets)
            self.core.set_sizes(core * (1 + 0.4 * fl))
            for f, x, count in zip(freqs, xs, n):
                text = self.count_texts.get(f)
                if count > 1:
                    if text is None:
                        text = self.count_texts[f] = self.ax.annotate(
                            "", (x, self.LIGHT_Y), xytext=(0, 0), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9, fontweight="bold",
                            color=THEME["fg"], animated=True, zorder=6, in_layout=False)
                    text.set_text(str(int(count)))
                    # Above where the cursor's upper triangle sits.
                    text.xyann = (0, self.CURSOR_TOP_GAP_PT + 0.866 * self.CURSOR_SIZE + 2)
        self._blit()

    def _pts_to_y(self, pts: float) -> float:
        """A height in points, in this axes' y units."""
        return pts * self.ax.figure.dpi / 72 / max(self.ax.bbox.height, 1)

    @classmethod
    def _flash(cls, flashed_at: float, now: float) -> float:
        """1 right after a decode, fading to 0 over FLASH_S."""
        return max(0.0, 1.0 - (now - flashed_at) / cls.FLASH_S)

    @staticmethod
    def _blend(a: str, b: str, t: float):
        ca, cb = matplotlib.colors.to_rgb(a), matplotlib.colors.to_rgb(b)
        return tuple(x + (y - x) * t for x, y in zip(ca, cb))

    def _grab_background(self, _event=None) -> None:
        """After every full redraw of the Scan figure (which skips animated
        artists): save the background for blitting, then paint the cursor and
        lights back in before the frame is shown, so they don't drop out for
        a frame whenever another pane redraws."""
        self._background = self.ax.figure.canvas.copy_from_bbox(self._blit_bbox())
        for art in self.artists():
            self.ax.draw_artist(art)

    def _blit_bbox(self):
        """The axes' area plus a margin, within the figure, in display pixels."""
        pad = self.BLIT_PAD_PX * self.ax.figure.canvas.device_pixel_ratio
        return Bbox.intersection(self.ax.bbox.padded(pad), self.ax.figure.bbox)

    def _blit(self) -> None:
        if self._background is None:
            return   # not drawn yet; the first full draw grabs the background
        canvas = self.ax.figure.canvas
        canvas.restore_region(self._background)
        for art in self.artists():
            self.ax.draw_artist(art)
        canvas.blit(self._blit_bbox())

    def artists(self) -> List:
        return [self.needle, self.halo, self.glow, self.core, self.cursor_up, self.cursor_down,
                self.scs_label, *self.count_texts.values()]


class CellMapPane(Pane):
    """Scan mode, bottom-left: located cells on a street map.

    Each cell (one NCI) is a dot in its carrier's color, sized by how many
    sensors reported it, with a faint circle for the reported location
    accuracy. In anonymize mode the basemap is blurred and noised, and only
    the circles are drawn, in the operators' stand-in colors. The view zooms to fit every located cell. Nothing is tied to a
    place: when the view runs past the area of the last basemap, a new one is
    fetched for the current area in a background thread (basemap.py; tiles
    are cached on disk) and swapped in when ready."""

    RENDER_INTERVAL_MS: float = 250.0
    INK = "#0b0b0b"
    INK_MUTED = "#52514e"
    BASEMAP_MUTE = 0.55         # desaturate/lighten tiles so markers pop
    BASEMAP_MARGIN = 0.25       # fetch this fraction of the view extra on each side
    MIN_SPAN_M = 500.0          # tightest view, in metres
    PAD = 0.12                  # view padding, as a fraction of the data extent
    SCALE_BAR_STEPS_M = (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)
    DOT_PICK_PX = 8             # a click this close to a cell's dot picks it

    def __init__(self, ax):
        super().__init__(ax)
        ax.set_title("Cell Map", fontsize=TITLE_FONT_SIZE)
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="datalim")   # fill the pane, don't letterbox
        ax.set_autoscale_on(False)   # limits are set by render(); keep imshow from moving them
        self.empty_text = ax.text(0.5, 0.5, "no located cells yet", transform=ax.transAxes,
                                  ha="center", va="center", color="gray", in_layout=False)
        self.basemap = None          # AxesImage, once the first fetch lands
        self._basemap_img: Optional[Tuple[np.ndarray, Extent]] = None   # muted, full detail
        self._basemap_area: Optional[Extent] = None   # area of the last fetch attempt
        self._fetch: Optional[Future] = None

        # nci -> merged state: lat, lng, accuracy, carrier, sensors
        self.cells: Dict[int, dict] = {}
        # (sensor_id, nci) -> latest SCM record, for every cell with a decoded
        # SIB1, located or not (what "Export to ZMS" sends)
        self.records: Dict[Tuple[str, int], dict] = {}
        self._dynamic: List = []     # artists rebuilt by each render()
        self._dirty = False
        self._k = 1.0                # metres -> map units, as of the last render
        # Called with the NCIs of the cells under a click (nearest first;
        # empty for a click on no cell). Set by ModeSwitcher.
        self.on_pick: Optional[Callable[[List[int]], None]] = None
        ax.figure.canvas.mpl_connect("button_press_event", self._on_click)
        ANONYMIZER.subscribe(self._on_anonymize)

    def _on_anonymize(self) -> None:
        # Redraw now: render() otherwise only runs when new data arrives.
        self._show_basemap()
        self._dirty = True
        self.render(None)

    def ingest(self, ctx: ScanTickContext) -> None:
        for row in ctx.new_geo_cells:
            self.records[(row.sensor_id, row.nci)] = row.record
            if row.lat is None or row.lng is None:
                continue   # not on the map, but still imported
            cell = self.cells.setdefault(row.nci, {
                "lat": row.lat, "lng": row.lng, "accuracy": row.accuracy_m,
                "carrier": row.carrier, "sensors": set(),
            })
            cell["sensors"].add(row.sensor_id)
            self._dirty = True

    def render(self, ctx: Optional[ScanTickContext]) -> None:
        self._collect_basemap()
        if not self._dirty:
            return
        self._dirty = False
        ax = self.ax
        for art in self._dynamic:
            art.remove()
        self._dynamic = []
        cells = list(self.cells.values())
        self.empty_text.set_visible(not cells)
        if not cells:
            ax.figure.canvas.draw_idle()
            return

        # Fit the view to every located cell.
        lats, lngs = [c["lat"] for c in cells], [c["lng"] for c in cells]
        k = self._k = merc_scale((min(lats) + max(lats)) / 2)
        x0, y0 = to_merc(min(lngs), min(lats))
        x1, y1 = to_merc(max(lngs), max(lats))
        span = max(x1 - x0, y1 - y0, self.MIN_SPAN_M * k) * (1 + 2 * self.PAD)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ax.set_xlim(cx - span / 2, cx + span / 2)
        ax.set_ylim(cy - span / 2, cy + span / 2)
        ax.apply_aspect()   # settle the datalim adjustment before using the limits
        vx0, vx1 = ax.get_xlim()
        vy0, vy1 = ax.get_ylim()
        self._request_basemap((vx0, vx1, vy0, vy1))

        for c in cells:
            if c["accuracy"]:
                color = ANONYMIZER.color(c["carrier"])
                x, y = to_merc(c["lng"], c["lat"])
                r = c["accuracy"] * k
                self._dynamic.append(ax.add_patch(Circle(
                    (x, y), r, facecolor=color, alpha=0.07, lw=0, zorder=2)))
                self._dynamic.append(ax.add_patch(Circle(
                    (x, y), r, facecolor="none", edgecolor=color, alpha=0.5, lw=0.6, zorder=2)))
        if not ANONYMIZER.on:   # anonymized: only the (coarse) accuracy circles
            xy = [to_merc(c["lng"], c["lat"]) for c in cells]
            self._dynamic.append(ax.scatter(
                [p[0] for p in xy], [p[1] for p in xy],
                s=[40 + 30 * (len(c["sensors"]) - 1) for c in cells],
                c=[ANONYMIZER.color(c["carrier"]) for c in cells],
                edgecolor="white", linewidth=1.2, zorder=5))

        # Scale bar, bottom-left: the largest step under ~1/5 of the view.
        view_m = (vx1 - vx0) / k
        bar_m = max([m for m in self.SCALE_BAR_STEPS_M if m <= view_m / 5]
                    or [self.SCALE_BAR_STEPS_M[0]])
        bx, by = vx0 + 0.04 * (vx1 - vx0), vy0 + 0.05 * (vy1 - vy0)
        halo = [pe.withStroke(linewidth=2.5, foreground="white")]
        self._dynamic += ax.plot([bx, bx + bar_m * k], [by, by], color=self.INK, lw=2,
                                 solid_capstyle="butt", zorder=7)
        label = f"{bar_m // 1000} km" if bar_m >= 1000 else f"{bar_m} m"
        self._dynamic.append(ax.text(
            bx + bar_m * k / 2, by + 0.012 * (vy1 - vy0), label, ha="center", va="bottom",
            fontsize=7, color=self.INK, path_effects=halo, zorder=7, in_layout=False))

        ax.figure.canvas.draw_idle()

    def _on_click(self, event) -> None:
        """Pick the cells whose accuracy circle contains the click (or, when
        dots are shown, whose dot is within DOT_PICK_PX of it)."""
        if self.on_pick is None or event.inaxes is not self.ax or event.xdata is None:
            return
        x0, x1 = self.ax.get_xlim()
        dot_r = self.DOT_PICK_PX * (x1 - x0) / max(self.ax.bbox.width, 1)
        hits = []
        for nci, c in self.cells.items():
            cx, cy = to_merc(c["lng"], c["lat"])
            d = math.hypot(event.xdata - cx, event.ydata - cy)
            r = (c["accuracy"] or 0) * self._k
            if d <= r or (not ANONYMIZER.on and d <= dot_r):
                hits.append((d, nci))
        self.on_pick([nci for _, nci in sorted(hits)])

    def scm_records(self) -> List[dict]:
        """The latest SCM record from each sensor for every cell with a
        decoded SIB1 (located or not), oldest first."""
        return sorted(self.records.values(), key=lambda r: r.get("measurement_time_ms") or 0)

    def _request_basemap(self, view: Extent) -> None:
        """Start a background fetch if the view runs past the last fetched
        (or attempted) area. One fetch at a time; when it lands, render()
        runs again and re-checks."""
        if self._fetch is not None:
            return
        area = self._basemap_area
        vx0, vx1, vy0, vy1 = view
        if area is not None and area[0] <= vx0 and vx1 <= area[1] and area[2] <= vy0 and vy1 <= area[3]:
            return
        mx, my = self.BASEMAP_MARGIN * (vx1 - vx0), self.BASEMAP_MARGIN * (vy1 - vy0)
        self._basemap_area = (vx0 - mx, vx1 + mx, vy0 - my, vy1 + my)
        self._fetch = self._fetch_in_background(self._basemap_area)

    @staticmethod
    def _fetch_in_background(area: Extent) -> Future:
        """fetch_basemap on a daemon thread, so closing the window never waits
        on a download. One connection: with more, contextily downloads in
        worker processes, which don't shut down cleanly from a GUI thread."""
        future: Future = Future()

        def run():
            try:
                future.set_result(fetch_basemap(area, n_connections=1))
            except BaseException as e:   # surfaced by _collect_basemap
                future.set_exception(e)
        threading.Thread(target=run, daemon=True).start()
        return future

    def _collect_basemap(self) -> None:
        if self._fetch is None or not self._fetch.done():
            return
        fetch, self._fetch = self._fetch, None
        try:
            img, extent, attribution = fetch.result()
        except Exception as e:  # network errors surface as several exception types
            print(f"cell map: basemap fetch failed ({e})", file=sys.stderr)
            return
        self._basemap_img = (mute_tiles(img, self.BASEMAP_MUTE), extent)
        if self.basemap is None:
            self.basemap = self.ax.imshow(np.zeros((1, 1, 4), np.uint8), zorder=0)
            self.ax.set_aspect("equal", adjustable="datalim")   # imshow resets it
            # Out of the layout, and clipped to the map: the one-line credit
            # is wider than a narrow map, and making room for it would
            # squeeze the map to a sliver.
            self.ax.text(0.995, 0.005, attribution, transform=self.ax.transAxes,
                         ha="right", va="bottom", fontsize=4.5, color=self.INK_MUTED,
                         path_effects=[pe.withStroke(linewidth=2, foreground="white")], zorder=8,
                         in_layout=False, clip_on=True)
        self._show_basemap()
        self._dirty = True   # redraw, and re-check coverage in case the view grew

    def _show_basemap(self) -> None:
        """Show the basemap at full detail, or obscured in anonymize mode."""
        if self.basemap is None or self._basemap_img is None:
            return
        img, extent = self._basemap_img
        if ANONYMIZER.on:
            img, extent = obscure_tiles(img, extent)
            self.basemap.set_interpolation("bicubic")   # smooth upscaling = the blur
        else:
            # "antialiased", not "lanczos": the image is ~2500 px and resampled on
            # every full redraw of the Scan figure; lanczos takes ~0.8 s there
            # (on HiDPI), stalling the animations, antialiased ~0.1 s.
            self.basemap.set_interpolation("antialiased")
        self.basemap.set_data(img)
        self.basemap.set_extent(extent)

    def artists(self) -> List:
        return []


class PlaceholderPane(Pane):
    """Cartesian TODO pane — title plus a centred 'TODO' label."""

    def __init__(self, ax, title: str):
        super().__init__(ax)
        ax.set_title(title, fontsize=TITLE_FONT_SIZE)
        ax.text(0.5, 0.5, "TODO", ha="center", va="center",
                transform=ax.transAxes, fontsize=14, color="gray")
        ax.set_xticks([])
        ax.set_yticks([])


class PlaceholderPolarPane(Pane):
    """Polar TODO pane — same polar styling as the live polar plots so the
    layout feels balanced, with a centred 'TODO'."""

    def __init__(self, ax, title: str):
        super().__init__(ax)
        ax.set_title(title)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_rlim(0, 1)
        ax.set_rticks([0.25, 0.5, 0.75])
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.grid(True, alpha=0.3)
        ax.text(0, 0, "TODO", ha="center", va="center",
                fontsize=14, color="gray")


class CellTable:
    """Scan mode's Cell information table, shown by the browser's page
    (mock_scm/scm.html): one row per detected cell that sent a SIB1 (decoded
    by cellscout or left for pycrate, complete or not), built here straight
    from cellscout's reports. Fields a cell's reports don't give are None
    (dashes on the page).

    Not the Export to ZMS path: that goes through cellscout_scm_exporter.py
    (ScmFeed) and only has cells with a decoded SIB1. SIB1 fields here are
    read with the exporter's parsing functions, in this process, so both
    agree. Locations come from ScmFeed's cache, the same as the map's."""

    # The MIB fields of a cellscout report (cellscout logs them decoded, not
    # the MIB itself).
    MIB_FIELDS = ("sfn", "scs_common", "coreset0_idx", "ss0_idx", "cell_barred", "intra_freq_resel")

    def __init__(self):
        self.cells: Dict[str, dict] = {}   # cell_key -> {"row": ..., "has_sib1": ...}
        self.dirty = True
        # cell_key -> the raw records the row is based on ({"mib": ..., "sib1":
        # ..., "sib1_hex": ...}), for the page's expandable rows; and the keys
        # whose raw records the page hasn't been sent yet.
        self.raw: Dict[str, dict] = {}
        self.raw_dirty: set = set()

    def ingest(self, new_cells: List[CellRow]) -> None:
        for c in new_cells:
            cell = self.cells.get(c.cell_key)
            if cell is None:
                cell = self.cells[c.cell_key] = {"row": {
                    "key": c.cell_key, "first_seen": c.ts, "carrier": None,
                    "snr_db": c.snr_db, "lat": None, "lng": None, "accuracy": None,
                }, "has_sib1": False, "sib1_seen": False}
                cell["row"].update(self._fields(c.record))
                self._set_raw(c.cell_key, c.record)
            row = cell["row"]
            cell["sib1_seen"] = cell["sib1_seen"] or c.sib1_ok
            row["snr_db"] = max(row["snr_db"], c.snr_db)
            row["carrier"] = row["carrier"] or self._operator(c)
            # A later report with a SIB1 fills in what the first one lacked.
            if not cell["has_sib1"] and c.sib1_ok:
                fields = self._fields(c.record)
                if fields["nci"] is not None:
                    row.update(fields)
                    cell["has_sib1"] = True
                    self._set_raw(c.cell_key, c.record)
            if row["carrier"] is None and row["mcc"] is not None:
                # cellscout left it unknown, but the SIB1 names the PLMN.
                row["carrier"] = CARRIERS.get((row["mcc"], row["mnc"]))
            self.dirty = True

    def _set_raw(self, key: str, rec: dict) -> None:
        """The raw records behind the row: the report's MIB fields and its
        SIB1, as cellscout dumped it (parsed, with its known quirk
        repaired), or the undecoded BCCH payloads (hex) it left for pycrate."""
        raw = {"mib": ({k: rec[k] for k in self.MIB_FIELDS if k in rec}
                       if rec.get("mib_ok") else None),
               "sib1": None, "sib1_hex": None}
        if rec.get("sib1_ok") and rec.get("sib1_json"):
            raw["sib1"] = scm_exporter.parse_sib1_json(rec["sib1_json"])
        elif rec.get("bcch_undecoded_hex"):
            raw["sib1_hex"] = rec["bcch_undecoded_hex"]
        self.raw[key] = raw
        self.raw_dirty.add(key)

    def raw_updates(self, everything: bool = False) -> Dict[str, dict]:
        """Raw records the page hasn't been sent (or all of them)."""
        keys = self.raw if everything else self.raw_dirty
        updates = {k: self.raw[k] for k in keys if k in self.raw}
        self.raw_dirty = set()
        return updates

    @staticmethod
    def _operator(c: CellRow) -> Optional[str]:
        """As the Operator chart names it (and anonymizes it)."""
        for name in (c.mno, c.mno_hint):
            if name and name.lower() != "unknown":
                return name
        return None

    @staticmethod
    def _fields(rec: dict) -> dict:
        sib1 = None
        if rec.get("sib1_ok") and rec.get("sib1_json"):
            sib1 = scm_exporter.parse_sib1_json(rec["sib1_json"])
        elif rec.get("bcch_undecoded_hex"):
            sib1 = scm_exporter.sib1_from_undecoded_hex(rec["bcch_undecoded_hex"])
        scm = scm_exporter.scm_record(rec, sib1) if sib1 else {}
        band = rec.get("band")
        freq = rec.get("center_freq_hz")
        # Carrier SCS from the SIB1, else the MIB's common SCS (0: 15 kHz, 1: 30 kHz).
        scs = scm.get("scs_khz")
        if scs is None and rec.get("mib_ok") and rec.get("scs_common") in (0, 1):
            scs = 15 << rec["scs_common"]
        return {
            "band": band,
            "duplex": rec.get("duplex") or scm_exporter.BAND_DUPLEX.get(band),
            "freq_mhz": freq / 1e6 if isinstance(freq, (int, float)) else None,
            "bw_mhz": scm.get("bandwidth_mhz"),   # cellscout's own bw_mhz is a guess without a SIB1
            "pci": rec.get("pci"),
            "scs_khz": scs,
            "mcc": scm.get("mcc"), "mnc": scm.get("mnc"), "nci": scm.get("nci"),
            # -60 is a placeholder some cells broadcast, not a real power.
            "ssb_dbm": (None if scm.get("ss_pbch_block_power_dbm")
                        == scm_exporter.SS_PBCH_POWER_PLACEHOLDER_DBM
                        else scm.get("ss_pbch_block_power_dbm")),
        }

    def locate(self, locator) -> None:
        """Fill in locations the cache has by now (ScmFeed's lookups land there)."""
        for cell in self.cells.values():
            row = cell["row"]
            if row["lat"] is not None or None in (row["mcc"], row["mnc"], row["nci"]):
                continue
            loc = locator.locate((row["mcc"], row["mnc"], row["nci"]))
            if isinstance(loc, dict):
                row.update(loc)
                self.dirty = True

    def rows(self) -> List[dict]:
        """The cells with a SIB1, in the order they were first seen."""
        return sorted((c["row"] for c in self.cells.values() if c["sib1_seen"]),
                      key=lambda r: r["first_seen"])


SCM_PROBE_TIMEOUT_S = 3   # a ZMS endpoint that doesn't take a connection this soon isn't there


class ScmUnreachable(Exception):
    """The ZMS endpoint didn't take a connection: nothing was uploaded."""


def submit_to_scm(records: List[dict]) -> "scm_exporter.Uploader":
    """Upload SCM records to the endpoint in SCM_CONFIG_PATH, one POST each,
    through the exporter's uploader (so the same rules apply: records without
    a location or with null fields are skipped, and so are cells inside the
    config's dedup window). Blocks; returns the uploader, with its counts.
    Raises OSError / ValueError if the config or upload database is bad, and
    ScmUnreachable (before uploading any) if the endpoint can't be connected to."""
    import socket
    from urllib.parse import urlsplit

    cfg = scm_exporter.load_config(SCM_CONFIG_PATH)
    url = urlsplit(cfg["url"])
    try:
        port = url.port or (443 if url.scheme == "https" else 80)
        socket.create_connection((url.hostname, port), timeout=SCM_PROBE_TIMEOUT_S).close()
    except (OSError, ValueError) as e:
        raise ScmUnreachable(type(e).__name__) from None   # (not the private URL)
    uploader = scm_exporter.Uploader(
        cfg["url"], cfg.get("dedup_minutes", scm_exporter.DEFAULT_DEDUP_MINUTES),
        scm_exporter.UploadDb(SCM_UPLOAD_DB), cfg.get("extra_fields", []))
    for r in records:
        uploader.offer(r)
    return uploader


# ---------------------------------------------------------------------------
# Monitor / Scan mode tabs (Qt only)
# ---------------------------------------------------------------------------


def _import_web_view():
    """Return the Qt binding's QWebEngineView class, or None if unavailable.

    Must run before the QApplication exists (i.e. before the first pyplot
    figure): QtWebEngine refuses to load into an already-running app. The
    import itself is cheap; the browser only starts when Scan is first shown."""
    # QtWebEngine 5.15's GPU thread segfaults on Apple Silicon / macOS 14 as
    # soon as a page renders. Software rendering is plenty for one page; set
    # QTWEBENGINE_CHROMIUM_FLAGS (even to "") to override.
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")
    try:
        from matplotlib.backends.qt_compat import QT_API
        return importlib.import_module(f"{QT_API}.QtWebEngineWidgets").QWebEngineView
    except ImportError as e:
        print(f"Qt WebEngine unavailable ({e}); Scan mode will have no browser",
              file=sys.stderr)
        return None


def _web_page_class():
    """The Qt binding's QWebEnginePage class (QtWebEngineWidgets on Qt5,
    QtWebEngineCore on Qt6), or None."""
    from matplotlib.backends.qt_compat import QT_API
    for module in ("QtWebEngineWidgets", "QtWebEngineCore"):
        try:
            return getattr(importlib.import_module(f"{QT_API}.{module}"), "QWebEnginePage")
        except (ImportError, AttributeError):
            continue
    return None


def _stop_pid(pid: int) -> None:
    """SIGTERM a process (a runner's feeder) and wait up to 2 s for it to exit."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)


def live_run(marker: str, what: str, host: LiveHost) -> Tuple[Optional[str], str]:
    """The run dir of the active background run on host (from its
    scripts/cmd.sh bg status) if its name has marker ("_nrscope" for
    NR-Scope, "_scanloop_" for a cellscout scan loop), or None; and the
    status line, or why not. Only one background run is active at a time.
    Blocks on ssh; raises OSError / subprocess.TimeoutExpired if it fails."""
    proc = subprocess.run(host.command(f"cd {host.repo} && ./scripts/cmd.sh bg status"),
                          capture_output=True, text=True, timeout=30)
    lines = (proc.stdout or proc.stderr).strip().splitlines()
    status = lines[0] if lines else f"cmd.sh bg status printed nothing (exit {proc.returncode})."
    # "running (pgid N, since ...): <run dir>" while a background run is active.
    if not status.startswith("running (") or "): " not in status:
        return None, status
    run_dir = status.split("): ", 1)[1].strip()
    if marker not in os.path.basename(run_dir):
        return None, f"The active run is something else: {status}"
    return run_dir, status


def stop_background_run(host: LiveHost, wait_s: int = 60) -> Tuple[bool, str]:
    """Stop the background run on host (cmd.sh bg stop, through sudo without
    a password, like start_background_run), waiting up to wait_s for it to exit.
    Returns (stopped, what cmd.sh said)."""
    command = f'cd {host.repo} && sudo -n "$PWD/scripts/cmd.sh" bg stop --wait {wait_s}'
    proc = subprocess.run(host.command(command), capture_output=True, text=True,
                          timeout=wait_s + 30, stdin=subprocess.DEVNULL)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def start_background_run(host: LiveHost, args: str) -> Tuple[bool, str]:
    """Start a background run on host: cmd.sh bg args (e.g. "scanloop
    CONFIG" for a cellscout scan loop, "start CONFIG" for NR-Scope),
    through sudo without a password (cmd.sh's NOPASSWD sudoers rule).
    Returns (started, what cmd.sh said). Blocks for the few seconds cmd.sh
    takes to see the run come up."""
    command = (f'cd {host.repo} && sudo -n "$PWD/scripts/cmd.sh" bg {args}').strip()
    proc = subprocess.run(host.command(command), capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL)
    said = (proc.stdout + proc.stderr).strip()
    if "a password is required" in said:
        said += ("\n\n(sudo needs a password for scripts/cmd.sh there: add a NOPASSWD "
                 "sudoers rule for it, or start the run by hand.)")
    return proc.returncode == 0, said


def run_kind(status: str) -> str:
    """What the background run in a cmd.sh bg status line is."""
    if "_scanloop_" in status:
        return "a cellscout scan loop"
    if "_nrscope" in status:
        return "an NR-Scope run"
    return "another run"


RELAY_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "relay_csv.py")


def follow_remote_csv(paths: List[str], out: str,
                      host: LiveHost) -> Tuple[subprocess.Popen, subprocess.Popen]:
    """Stream a CSV that NR-Scope is writing on host into out: the first of
    paths to exist (waiting for one to appear), its header, then the rows
    written from now on, through relay_csv.py so Pause can hold it. Like
    run_live.sh's follow(). Returns (ssh, relay); the relay is the one to
    pause."""
    names = " ".join(shlex.quote(p) for p in paths)
    command = (f'f=; while [ -z "$f" ]; do for c in {names}; do '
               f'if [ -f "$c" ]; then f=$c; break; fi; done; [ -n "$f" ] || sleep 1; done; '
               f'head -n 1 "$f" && tail -n 0 -F "$f" 2>/dev/null')
    ssh = subprocess.Popen(host.command(command), stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    relay = subprocess.Popen([sys.executable, RELAY_CSV, out], stdin=ssh.stdout,
                             stderr=subprocess.DEVNULL)
    ssh.stdout.close()   # the relay's now; ssh gets SIGPIPE when the relay exits
    return ssh, relay


# The page's table logs this, then a cell's NCI, when its row is clicked.
PAGE_PICK_PREFIX = "viz:pick "


def _apply_dark_qt_palette() -> None:
    """Dark window chrome (tabs, toolbar, page backgrounds) for VIZ_THEME=dark.
    Creates the QApplication the way matplotlib would on the first figure
    (via its helper, so HiDPI settings match) and gives it a dark palette.
    The toolbar picks light icons when its background is dark, but only if
    the palette is in place before the toolbar exists."""
    from matplotlib.backends import backend_qt
    from matplotlib.backends.qt_compat import QtGui, QtWidgets

    app = backend_qt._create_qApp()
    app.setStyle(QtWidgets.QStyleFactory.create("Fusion"))
    roles = QtGui.QPalette.ColorRole
    palette = QtGui.QPalette()
    for role, color in (
        (roles.Window, "#1e2025"), (roles.WindowText, THEME["fg"]),
        (roles.Base, THEME["bg"]), (roles.AlternateBase, "#22252b"),
        (roles.Text, THEME["fg"]), (roles.Button, "#2a2d33"),
        (roles.ButtonText, THEME["fg"]), (roles.ToolTipBase, "#2a2d33"),
        (roles.ToolTipText, THEME["fg"]), (roles.Highlight, "#2a78d6"),
        (roles.HighlightedText, "white"),
    ):
        palette.setColor(role, QtGui.QColor(color))
    app.setPalette(palette)


class ModeSwitcher:
    """Monitor/Scan tabs floating over the top-left corner of the Qt window,
    followed by a label naming what the current mode looks at.

    The monitor figure's canvas is moved into a QStackedWidget alongside the
    Scan page, so both modes occupy exactly the same area. The Scan page is
    built on first use: a matplotlib canvas on the left half (CellScoutPane
    above CellMapPane) and an embedded browser (SCAN_URL) on the right half.
    tick_scan() polls the Scan inputs every frame, so the exporter and cell
    lookups keep moving while Monitor is shown; what arrives while Scan is
    hidden is buffered and handed to the Scan panes once it's shown."""

    MODES = ("Monitor", "Scan")
    TAB_POS_PX = (6, 6)   # tab bar offset from the window's top-left corner
    TAB_GAP_PX = 14       # between the tabs and the mode label
    DARK_TAB_STYLE = """
        QTabBar::tab { background: #2a2d33; color: #e6e6e3; padding: 3px 14px;
                       border: 1px solid #3a3d44; }
        QTabBar::tab:first { border-top-left-radius: 5px; border-bottom-left-radius: 5px; }
        QTabBar::tab:last { border-top-right-radius: 5px; border-bottom-right-radius: 5px; }
        QTabBar::tab:selected { background: #2a78d6; color: white; border-color: #2a78d6; }
    """
    ANONYMIZE_LABELS = ("Anonymize", "Deanonymize")   # by checked state
    PAUSE_LABELS = ("Pause", "Resume")                 # by checked state
    ANONYMIZE_STYLE = """
        QPushButton { background: transparent; color: %s; border: 1px solid #8c8a85;
                      border-radius: 5px; padding: 2px 12px; }
        QPushButton:checked { background: #2a78d6; color: white; border-color: #2a78d6; }
    """
    SCM_BUTTON_LABEL = "Export all to ZMS  →"
    SCM_SELECTED_LABEL = "Export to ZMS  →"   # the selected cells (short: it shares the row at 65%)
    SCM_BUTTON_STYLE = """
        QPushButton { background: #2a78d6; color: white; font-weight: bold;
                      border: none; border-radius: 5px; padding: 2px 12px; }
        QPushButton:hover { background: #1f63b5; }
        QPushButton:pressed { background: #184f91; }
        QPushButton:disabled { background: #b9c6d6; }
    """
    # Figure fraction left empty at the top of both pages, so the tabs sit
    # on their own line above the panes.
    TOP_MARGIN = 0.06
    # ... and on the Combined page, where each half's label has a line of
    # its own above its buttons.
    COMBINED_TOP_MARGIN = 0.1
    MAP_GAP = 0.018         # Scan page: page fraction left between the top panes and the map

    def __init__(self, fig, web_view_cls, *, scan_pipeline_factory, mode_titles: Tuple[str, str],
                 replay_pids: Tuple[List[int], List[int]] = ([], []),
                 scan_outputs: Tuple[Optional[str], Optional[str]] = (None, None),
                 monitor_outputs: Tuple[Optional[str], ...] = (None, None, None)):
        """scan_pipeline_factory makes a fresh ScanPipeline (None: no Scan
        inputs). replay_pids are the processes feeding Monitor and Scan that
        Pause/Resume signals (replays, or live relays; see replay_control.py);
        a mode with any gets a Pause/Resume button. The
        replays loop on their own (--loop), and a mode resets when its
        inputs shrink. scan_outputs are the files the Scan replay writes
        (viz's --cellscout and --candidates); with them and a Scan replay,
        Scan gets a Source menu of SCAN_TRACES. monitor_outputs are the
        CSVs Monitor reads (DCI, RACH, and SSB or None); when a runner feeds them (VIZ_MONITOR_FEED_PIDS),
        Monitor gets a Source menu of MONITOR_TRACES and the live run. Set
        on_monitor_restart to what starts Monitor over on fresh inputs."""
        from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

        self.fig = fig
        self.mode_titles = mode_titles
        self.web_view_cls = web_view_cls
        self.scan_pipeline_factory = scan_pipeline_factory
        self.scan_pipeline = scan_pipeline_factory() if scan_pipeline_factory else None
        self.replay_pids = [list(pids) for pids in replay_pids]
        self.scan_outputs = scan_outputs
        self._scan_replay: Optional[subprocess.Popen] = None   # one started by Source
        atexit.register(self._stop_scan_replay)
        self.monitor_outputs = monitor_outputs
        # What feeds Monitor's CSVs: the runner's processes, until Source
        # replaces them with its own (a replay, or two ssh streams).
        self._runner_monitor_feeds = [int(p) for p in os.environ.get("VIZ_MONITOR_FEED_PIDS", "").split()
                                      if p.isdigit()]
        self._monitor_feeds: List[subprocess.Popen] = []
        atexit.register(self._stop_monitor_feeds)
        self.on_monitor_restart = None   # set by main
        self._live_check: Optional[Future] = None   # the NR-Scope status check in progress
        self.paused = [False, False]   # per mode, as last asked of its replay
        self.scan_left = None        # the Scan page's left half, once built
        self._scan_backlog: Optional[ScanTickContext] = None
        self.scan_panes: List[Pane] = []
        self.browser = None          # the Scan page's web view, once built
        self._page_anon_state = None   # what was last sent to the page
        self.cell_table = CellTable()   # what the page shows as Cell information
        self._page_cells_state = None
        self._picked: List[int] = []    # NCIs clicked on the map, highlighted on the page

        window = fig.canvas.manager.window
        # takeCentralWidget rather than setCentralWidget, which would delete
        # the canvas.
        canvas = window.takeCentralWidget()
        container = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        # The header: the title (with the mode's name) and a description line,
        # above the tabs row (which floats over the top of the stack below).
        pt_px = matplotlib.rcParams["figure.dpi"] / 72   # points -> pixels, like matplotlib text
        header = QtWidgets.QWidget()
        header.setObjectName("header")
        header.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        header.setStyleSheet(f"#header {{ background: {THEME['bg']}; }}")
        header.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        header_column = QtWidgets.QVBoxLayout(header)
        header_column.setContentsMargins(self.TAB_POS_PX[0] + 4, 8, self.TAB_POS_PX[0], 2)
        header_column.setSpacing(1)
        # self.header_title = QtWidgets.QLabel(f"{HEADER_TITLE} — {HEADER_MODE_NAMES[0]}")
        self.header_title = QtWidgets.QLabel(f"{HEADER_TITLE}")
        header_font = self.header_title.font()
        header_font.setPixelSize(round(HEADER_TITLE_FONT_SIZE * pt_px))
        header_font.setBold(True)
        self.header_title.setFont(header_font)
        self.header_title.setStyleSheet(f"color: {THEME['fg']};")
        self.header_text = QtWidgets.QLabel(HEADER_DESCRIPTION)
        text_font = self.header_text.font()
        text_font.setPixelSize(round(HEADER_DESCRIPTION_FONT_SIZE * pt_px))
        self.header_text.setFont(text_font)
        self.header_text.setStyleSheet("color: %s;" % ("#a9a9a5" if THEME_NAME == "dark" else "#52514e"))
        # The title's line: the title, then the logo, the QR code and the lab's
        # name right after it.
        title_row = QtWidgets.QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(10)
        # Its own width when there's room, clipped in a narrow window rather
        # than keeping it from getting narrower (the 65% button).
        self.header_title.setSizePolicy(QtWidgets.QSizePolicy.Policy.Maximum,
                                        QtWidgets.QSizePolicy.Policy.Preferred)
        self.header_title.setMinimumWidth(1)
        title_row.addWidget(self.header_title)
        if HEADER_BRAND_IMAGES or HEADER_BRAND_TEXT:
            title_row.addSpacing(14)
            ratio = canvas.devicePixelRatioF()
            for name in HEADER_BRAND_IMAGES:
                img_path = name if os.path.isabs(name) else os.path.join(REPO_DIR, name)
                if not os.path.exists(img_path):
                    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
                pixmap = QtGui.QPixmap(img_path)
                if pixmap.isNull():
                    print(f"header: can't load {name}", file=sys.stderr)
                    continue
                pixmap = pixmap.scaledToHeight(round(HEADER_BRAND_IMAGE_PX * ratio),
                                               QtCore.Qt.TransformationMode.SmoothTransformation)
                pixmap.setDevicePixelRatio(ratio)
                image = QtWidgets.QLabel()
                image.setPixmap(pixmap)
                title_row.addWidget(image, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
            if HEADER_BRAND_TEXT:
                brand = QtWidgets.QLabel(HEADER_BRAND_TEXT)
                brand_font = brand.font()
                brand_font.setPixelSize(round(HEADER_BRAND_FONT_SIZE * pt_px))
                brand_font.setBold(True)
                brand.setFont(brand_font)
                brand.setStyleSheet(f"color: {THEME['fg']};")
                title_row.addWidget(brand, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        title_row.addStretch(1)
        header_column.addLayout(title_row)
        # Clipped in a narrow window too.
        self.header_text.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                       QtWidgets.QSizePolicy.Policy.Preferred)
        header_column.addWidget(self.header_text)
        layout.addWidget(header)
        self._header_h = header.sizeHint().height()
        self.stack = QtWidgets.QStackedWidget()
        # Pages: 0 Monitor, 1 Scan (built when first shown), 2 Combined (both
        # modes side by side, built when first turned on). The Monitor canvas
        # and Scan's canvases and browser move to the Combined page and back.
        self._monitor_holder = QtWidgets.QWidget()
        self._monitor_column = QtWidgets.QVBoxLayout(self._monitor_holder)
        self._monitor_column.setContentsMargins(0, 0, 0, 0)
        self._monitor_column.addWidget(canvas)
        self.stack.addWidget(self._monitor_holder)
        layout.addWidget(self.stack)
        self.combined = False
        self._combined_page = None
        self.on_monitor_relayout = None   # main's: rebuild Monitor's panes, compact or not
        window.setCentralWidget(container)

        # Not in the layout, so it floats over the stack instead of taking space.
        self.tabs = QtWidgets.QTabBar(container)
        for name in self.MODES:
            self.tabs.addTab(name)
        self.tabs.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)  # keep mpl key shortcuts
        # Sized like matplotlib text: points are 1/72 in at the figure's base
        # dpi; Qt wants logical pixels.
        font = self.tabs.font()
        font.setPixelSize(round(TAB_FONT_SIZE * matplotlib.rcParams["figure.dpi"] / 72))
        self.tabs.setFont(font)
        if THEME_NAME == "dark":
            # Fusion's dark tabs barely mark the current one; use the accent.
            self.tabs.setStyleSheet(self.DARK_TAB_STYLE)
        self.tabs.adjustSize()

        # Each mode has its own controls (its row: _row_widgets), shown when
        # its tab is, or both at once on the Combined page; _refresh_controls
        # decides which show and _layout_buttons places them. First, each
        # mode's label (its text: _update_mode_label).
        self._controls_ready = False
        x0, y0 = self.TAB_POS_PX[0], self._header_h + self.TAB_POS_PX[1]   # the row under the header
        self.tabs.move(x0, y0)
        title_font = QtWidgets.QLabel().font()
        title_font.setPixelSize(round(MODE_LABEL_FONT_SIZE * pt_px))
        title_font.setBold(True)
        self.titles = []
        for mode in range(2):
            title = QtWidgets.QLabel(mode_titles[mode], container)
            title.setFont(title_font)
            title.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
            title.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            title.resize(title.fontMetrics().horizontalAdvance(mode_titles[mode]) + 2, self.tabs.height())
            self.titles.append(title)

        # "Pause"/"Resume", after the mode's label: pauses or resumes its
        # replay (or relay). "Stop", while it follows a live run (in Scan, in
        # Pause's place): stops following (the mode keeps what it shows) and
        # stops the run (cmd.sh bg stop).
        self.pauses, self.stops = [], []
        for mode in range(2):
            pause = QtWidgets.QPushButton(self.PAUSE_LABELS[0], container)
            pause.setCheckable(True)
            pause.setFont(font)
            pause.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            pause.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            pause.setStyleSheet(self.ANONYMIZE_STYLE % THEME["fg"])
            pause.clicked.connect(lambda paused, m=mode: self._toggle_pause(m, paused))
            # Wide enough for either label, so it doesn't change size when clicked.
            text_w = max(pause.fontMetrics().horizontalAdvance(t) for t in self.PAUSE_LABELS)
            pause.resize(text_w + 30, self.tabs.height())
            pause.setVisible(False)
            self.pauses.append(pause)
            stop = QtWidgets.QPushButton("Stop", container)
            stop.setFont(font)
            stop.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            stop.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            stop.setStyleSheet(self.ANONYMIZE_STYLE % THEME["fg"])
            stop.clicked.connect(lambda _checked=False, m=mode: self._stop_live(m))
            stop.resize(pause.size())
            stop.setVisible(False)
            self.stops.append(stop)

        # "Example DCI" and "Example RACH", after Pause: each shows the newest
        # row of that log, as of the click, in a panel over the top row of
        # plots; clicking it again closes the panel, and the other replaces it.
        # The open one's button is highlighted.
        self.monitor_state: Optional[dict] = None   # main's {"pipeline", "panes"}
        self.record_panel = None   # built on first use
        self.record_buttons = {}
        for kind in ("DCI", "RACH"):
            button = QtWidgets.QPushButton(f"Example {kind}", container)
            button.setCheckable(True)
            button.setFont(font)
            button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            button.setStyleSheet(self.ANONYMIZE_STYLE % THEME["fg"])
            button.clicked.connect(lambda _checked=False, k=kind: self._toggle_record(k))
            button.resize(button.fontMetrics().horizontalAdvance(button.text()) + 30, self.tabs.height())
            button.setVisible(False)
            self.record_buttons[kind] = button

        # "Fast forward", after Pause while Scan replays a trace: the replay
        # writes the rest of the trace at once and pauses at its end. Smaller
        # text on two lines, so the row still fits at 65%.
        self.fast_forward = QtWidgets.QPushButton("Fast\nforward", container)
        ff_font = QtGui.QFont(font)
        ff_font.setPixelSize(max(9, round(font.pixelSize() * 0.68)))
        self.fast_forward.setFont(ff_font)
        self.fast_forward.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.fast_forward.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.fast_forward.setStyleSheet(self.ANONYMIZE_STYLE % THEME["fg"])
        self.fast_forward.setToolTip("Show the whole trace: replay the rest of it now, then pause at its end")
        self.fast_forward.clicked.connect(self._fast_forward_scan)
        self.fast_forward.resize(self.fast_forward.fontMetrics().horizontalAdvance("forward") + 22,
                                 self.tabs.height())
        self.fast_forward.setVisible(False)
        # The host each mode (Monitor, Scan) follows a live run on, if any.
        self._live_hosts: List[Optional[LiveHost]] = [
            DEFAULT_LIVE_HOST if os.environ.get("VIZ_MONITOR_SOURCE") == "live" else None, None]
        self._stopping = [False, False]   # Stop's cmd.sh bg stop running, per mode

        # "Source", before Pause, one per mode: its menu picks what the mode
        # shows, ticking the current choice. Monitor: MONITOR_TRACES or the
        # live run, when a runner feeds Monitor; Scan: SCAN_TRACES, when Scan
        # is a replay.
        def load_button(items, current):
            """A Source button whose menu has items [(label, callback)],
            ticking current. Returns it and its actions by label."""
            button = QtWidgets.QPushButton("Source", container)
            button.setFont(font)
            button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            button.setStyleSheet(self.ANONYMIZE_STYLE % THEME["fg"])
            menu = QtWidgets.QMenu(button)
            # QActionGroup is in QtGui on Qt6, QtWidgets on Qt5.
            group = (getattr(QtGui, "QActionGroup", None) or QtWidgets.QActionGroup)(menu)
            actions = {}
            for label, callback in items:
                action = menu.addAction(label)
                action.setCheckable(True)
                action.setActionGroup(group)
                action.setChecked(label == current)
                action.triggered.connect(lambda _checked=False, cb=callback: cb())
                actions[label] = action
            button.setMenu(menu)
            button.adjustSize()
            button.resize(button.width() + 10, self.tabs.height())
            button.setVisible(False)
            return button, actions

        def repo_paths(*paths):
            return tuple(os.path.join(REPO_DIR, p) for p in paths)

        source = os.environ.get("VIZ_MONITOR_SOURCE", "")
        monitor_current = (MONITOR_LIVE_LABEL if source == "live" else
                           next((label for label, dci, *_ in MONITOR_TRACES
                                 if source and os.path.abspath(source) == repo_paths(dci)[0]), None))
        monitor_items = [(label, lambda p=repo_paths(dci, rach) + (ssb and repo_paths(ssb)[0],), l=label:
                          self._load_monitor_replay(l, *p))
                         for label, dci, rach, ssb in MONITOR_TRACES]
        monitor_items += [(label, lambda l=label, h=host, a=args: self._load_monitor_live(l, h, a))
                          for label, host, args in MONITOR_LIVE_SOURCES]
        self.monitor_load, self._monitor_actions = load_button(monitor_items, monitor_current)

        scan_inputs = os.environ.get("VIZ_SCAN_INPUTS", "").split(",")
        scan_inputs = tuple(os.path.abspath(c) for c in scan_inputs) if len(scan_inputs) == 2 else None
        scan_current = next((label for label, cells, cands in SCAN_TRACES
                             if repo_paths(cells, cands) == scan_inputs), None)
        scan_items = [(label, lambda p=repo_paths(cells, cands), l=label: self._load_scan_trace(l, *p))
                      for label, cells, cands in SCAN_TRACES]
        scan_items += [(label, lambda l=label, h=host, a=args: self._load_scan_live(l, h, a))
                       for label, host, args in SCAN_LIVE_SOURCES]
        self.load, self._scan_actions = load_button(scan_items, scan_current)
        # What each mode shows (a Source menu label), and its menu's choices.
        self._sources = [monitor_current, scan_current]
        self._source_actions = (self._monitor_actions, self._scan_actions)
        self._update_mode_label()
        self.loads = (self.monitor_load, self.load)
        self.has_load = (bool(self._runner_monitor_feeds) and None not in monitor_outputs[:2],
                         bool(self.replay_pids[1]) and None not in scan_outputs)
        self.monitor_load.setVisible(self.has_load[0])   # starts on Monitor

        # Jump: a percent box and a button, after Pause; Monitor only, while
        # it replays a trace whose inputs are known (_monitor_inputs). They
        # restart the replay that far through the trace's time.
        # VIZ_MONITOR_INPUTS: "DCI,RACH" or "DCI,RACH,SSB".
        inputs = os.environ.get("VIZ_MONITOR_INPUTS", "").split(",")
        self._monitor_inputs = (tuple(os.path.abspath(p) for p in inputs)
                                if len(inputs) in (2, 3) and bool(self.replay_pids[0]) else None)
        self.jump_box = QtWidgets.QLineEdit(container)
        self.jump_box.setFont(font)
        self.jump_box.setPlaceholderText("%")
        self.jump_box.setToolTip("Percent of the way through the trace (0-100); Enter or Jump")
        self.jump_box.setValidator(QtGui.QDoubleValidator(0.0, 99.99, 2, self.jump_box))
        self.jump_box.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.jump_box.setStyleSheet(
            "QLineEdit { background: transparent; color: %s; border: 1px solid #8c8a85; "
            "border-radius: 5px; padding: 2px 6px; }" % THEME["fg"])
        self.jump_box.resize(self.jump_box.fontMetrics().horizontalAdvance("100.00%") + 24,
                             self.tabs.height())
        self.jump_box.returnPressed.connect(self._jump)
        # Between edits the box shows how far through the trace Monitor is
        # (show_monitor_time); a click stops that, so it can be typed in.
        self._trace_spans: Dict[str, Optional[Tuple[float, float]]] = {}
        self._jump_box_watch = self._make_jump_box_watch(self, self.jump_box)
        self.jump_box.installEventFilter(self._jump_box_watch)
        self.jump_button = QtWidgets.QPushButton("Jump", container)
        self.jump_button.setFont(font)
        self.jump_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.jump_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.jump_button.setStyleSheet(self.ANONYMIZE_STYLE % THEME["fg"])
        self.jump_button.adjustSize()
        self.jump_button.resize(self.jump_button.width() + 10, self.tabs.height())
        self.jump_button.clicked.connect(self._jump)
        self._show_jump()

        # "Anonymize" toggle, after Pause; Scan mode only.
        self.anonymize = QtWidgets.QPushButton(container)
        self.anonymize.setCheckable(True)
        self.anonymize.setChecked(ANONYMIZER.on)
        self._label_anonymize_button()
        self.anonymize.setFont(font)
        self.anonymize.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.anonymize.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.anonymize.setStyleSheet(self.ANONYMIZE_STYLE % THEME["fg"])
        self.anonymize.toggled.connect(ANONYMIZER.set)
        self.anonymize.toggled.connect(self._label_anonymize_button)
        # Wide enough for either label, so it doesn't change size when clicked.
        text_w = max(self.anonymize.fontMetrics().horizontalAdvance(t)
                     for t in self.ANONYMIZE_LABELS)
        self.anonymize.resize(text_w + 30, self.tabs.height())
        self.anonymize.raise_()
        self.anonymize.setVisible(False)   # starts on Monitor

        # "Export to ZMS" (the selected cells), after Anonymize; Scan mode only. It
        # uploads the selected cells' records (picked on the map or in the
        # page's table), one at a time being how the demo goes; sized to its
        # label, which reports progress and outcome. (_import_to_scm can also
        # export all of them: add (False, SCM_BUTTON_LABEL) below for that
        # button.)
        self.scm_buttons = {}   # selected-only? -> button
        for selected, label in ((True, self.SCM_SELECTED_LABEL),):
            button = QtWidgets.QPushButton(label, container)
            button.setFont(font)
            button.setStyleSheet(self.SCM_BUTTON_STYLE)
            button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, sel=selected: self._import_to_scm(sel))
            where = "to ZMS" if SCM_CONFIG_PATH else "to a file (no ZMS configured)"
            button.setToolTip(f"Export the selected cells (picked on the map or in the table) {where}"
                              if selected else f"Export every cell with a SIB1 {where}")
            button.setVisible(False)   # starts on Monitor
            self.scm_buttons[selected] = button
        self._scm_upload: Optional[Future] = None   # the Export to ZMS in progress
        self._controls_ready = True
        self._update_mode_label()
        self._refresh_controls()
        self.tabs.raise_()
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # The full-screen button, small, in the top-right corner: full screen
        # (no desktop bars), or back to a window filling the screen. Its icon
        # follows (_update_full_button).
        self.full_button = QtWidgets.QPushButton(container)
        self.full_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.full_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.full_button.setStyleSheet(self.ANONYMIZE_STYLE % THEME["fg"])
        self.full_button.setFixedSize(30, 26)
        self.full_button.clicked.connect(self._toggle_full_screen)
        self.size_buttons = [self.full_button]
        self._update_full_button()
        self._place_size_buttons(container.width())
        # Keep them in the corner as the window resizes.
        switcher = self

        class CornerKeeper(QtCore.QObject):
            def eventFilter(self, obj, event):
                if event.type() == QtCore.QEvent.Type.WindowStateChange:
                    switcher._update_full_button()   # (full screen, or not)
                if event.type() == QtCore.QEvent.Type.Resize:
                    switcher._place_size_buttons(obj.width())
                    if switcher.combined:
                        switcher._layout_buttons()   # (centered in the halves)
                return False
        self._corner_keeper = CornerKeeper(container)
        container.installEventFilter(self._corner_keeper)
        window.installEventFilter(self._corner_keeper)   # (its state changes)
        canvas.setFocus()
        # Monitor and Scan side by side (the Combined page) is the layout; the
        # window opens filling the screen. (Once the event loop runs, so it
        # comes after plt.show() shows the window.)
        QtCore.QTimer.singleShot(0, lambda: (window.showMaximized(), self._toggle_combined(True)))

    def _toggle_pause(self, index: int, paused: bool) -> None:
        """Pause or resume mode index's replay (SIGUSR1 / SIGUSR2; see
        replay_control.py). The other mode's replay carries on."""
        self.paused[index] = paused
        self._refresh_controls()
        for pid in self.replay_pids[index]:
            try:
                os.kill(pid, signal.SIGUSR1 if paused else signal.SIGUSR2)
            except ProcessLookupError:
                print(f"pause: process {pid} is gone", file=sys.stderr)

    def _load_scan_trace(self, label: str, cells: str, candidates: str) -> None:
        """Replay this trace in Scan (replay_jsonl.py, looping)."""
        self._reset_scan_inputs()
        out_cells, out_candidates = self.scan_outputs
        replay = subprocess.Popen(
            [sys.executable, REPLAY_JSONL, cells, out_cells, candidates, out_candidates,
             "--speed", SCAN_SPEED, "--loop", "--loop-hold", SCAN_LOOP_HOLD_S],
            stderr=subprocess.DEVNULL)
        self._start_scan(label, replay, pausable=True)

    def _load_scan_live(self, label: str, host: LiveHost, start_args: str) -> None:
        """Follow the cellscout scan loop on host in Scan, one pass at a time
        (follow_scanloop.py), once a background check finds one running;
        else offer to start one (cmd.sh bg scanloop start_args), and keep
        showing what Scan showed."""
        def follow(session_dir: str) -> None:
            self._reset_scan_inputs()
            follower = subprocess.Popen(
                [sys.executable, FOLLOW_SCANLOOP, "--remote", host.remote or "local",
                 session_dir, *self.scan_outputs],
                stderr=subprocess.DEVNULL)
            self._start_scan(label, follower, pausable=False, live_host=host)
        self._check_live(1, "_scanloop_", "cellscout scan loop", "scripts/start_cellscout.sh",
                         label, follow, host=host,
                         start=lambda: start_background_run(host, f"scanloop {start_args}"))

    def _reset_scan_inputs(self) -> None:
        """Stop what feeds Scan, empty its files and start Scan over."""
        self._stop_scan_replay()
        for path in self.scan_outputs:
            open(path, "w").close()
        self._restart_scan()

    def _start_scan(self, label: str, feed: subprocess.Popen, pausable: bool,
                    live_host: Optional[LiveHost] = None) -> None:
        """Scan now shows label, fed by feed (which Pause signals, if
        pausable; for a live scan loop on live_host, Stop stops it)."""
        self._scan_replay = feed
        self._live_hosts[1] = live_host
        self._set_source(1, label)
        self.replay_pids[1] = [feed.pid] if pausable else []
        self.paused[1] = False
        self._refresh_controls()

    # Colors of the highlighted JSON, as on the Cell information page (scm.html).
    RECORD_COLORS = {"key": "#8a3ab9", "str": "#1a7f37", "num": "#0b5cad", "lit": "#b35900",
                     "punct": "#0b0b0b", "muted": "#52514e"}
    RECORD_ROWS_PER_COLUMN = 15
    RECORD_MIN_ROWS = 8   # (a wide panel: more, shorter columns, but not too short)

    def _shown(self, mode: int) -> bool:
        """Mode's controls are on screen: its tab, or the Combined page."""
        return self.combined or self.tabs.currentIndex() == mode

    def _row_widgets(self, mode: int) -> list:
        """Mode's buttons, in their row's order (shown or not)."""
        if mode == 0:
            return [self.loads[0], self.pauses[0], *self.record_buttons.values(), self.stops[0],
                    self.jump_box, self.jump_button]
        return [self.loads[1], self.pauses[1], self.fast_forward, self.stops[1], self.anonymize,
                *self.scm_buttons.values()]

    def _refresh_controls(self) -> None:
        """Show each mode's controls that apply (while its tab is shown, or
        on the Combined page): Source when a runner feeds it; Pause while it
        replays (checked while paused); Stop while it follows a live run
        ("Stopping…" while that's stopping); Monitor's DCI and RACH while
        paused (and their panel only then), and Jump while it replays a known
        trace; Scan's Fast forward while it replays a trace, Anonymize and
        Export. Then place them."""
        if not self._controls_ready:
            return
        shown = [self._shown(0), self._shown(1)]
        self.tabs.setVisible(not self.combined)
        for mode in range(2):
            self.titles[mode].setVisible(shown[mode])
            self.loads[mode].setVisible(shown[mode] and self.has_load[mode])
            pause = self.pauses[mode]
            pause.setChecked(self.paused[mode])   # setChecked doesn't emit clicked
            pause.setText(self.PAUSE_LABELS[self.paused[mode]])
            pause.setVisible(shown[mode] and bool(self.replay_pids[mode]))
            stop, stopping = self.stops[mode], self._stopping[mode]
            stop.setEnabled(not stopping)
            stop.setText("Stopping…" if stopping else "Stop")
            width = stop.fontMetrics().horizontalAdvance(stop.text()) + 30
            stop.resize(max(width, pause.width()), pause.height())
            stop.setVisible(shown[mode] and (stopping or self._live_hosts[mode] is not None))
        records = shown[0] and self.monitor_state is not None
        for button in self.record_buttons.values():
            button.setVisible(records)
        if not records:
            self._hide_record()
        jump = shown[0] and self._monitor_inputs is not None and bool(self.replay_pids[0])
        for widget in (self.jump_box, self.jump_button):
            widget.setVisible(jump)
        self.fast_forward.setVisible(shown[1] and bool(self.replay_pids[1]))
        self.anonymize.setVisible(shown[1])
        for button in self.scm_buttons.values():
            button.setVisible(shown[1])
        for mode in range(2):
            self.titles[mode].raise_()
            for widget in self._row_widgets(mode):
                widget.raise_()
        self._layout_buttons()

    # (What used to show each kind of control separately.)
    def _show_record_buttons(self) -> None:
        self._refresh_controls()

    def _toggle_record(self, kind: str) -> None:
        """Show the newest DCI or RACH row in the panel (replacing the other
        kind's), or hide it if it already shows that one."""
        panel = self.record_panel
        if panel is not None and panel.isVisible() and panel.kind == kind:
            self._hide_record()
            return
        pipeline = self.monitor_state["pipeline"]
        tail = pipeline.dci_tail if kind == "DCI" else pipeline.rach_tail
        self._show_record(kind, tail.header, tail.last_row)
        for name, button in self.record_buttons.items():
            button.setChecked(name == kind)

    def _hide_record(self) -> None:
        if self.record_panel is not None:
            self.record_panel.hide()
        for button in self.record_buttons.values():
            button.setChecked(False)

    @classmethod
    def _record_html(cls, header: List[str], row: List[str], width_px: Optional[float] = None,
                     char_px: float = 7.0) -> str:
        """The row as pretty-printed, highlighted JSON ({column: value},
        numbers as numbers), in side-by-side columns; long values (DCI's PRB
        bitmap) on full-width lines under them, before the closing brace.
        Columns are as short as fit side by side in width_px (characters
        char_px wide), at least RECORD_MIN_ROWS rows; without a width, up to
        RECORD_ROWS_PER_COLUMN rows."""
        c = cls.RECORD_COLORS
        span = lambda color, text: f'<span style="color:{color}">{html.escape(text)}</span>'

        def value(v: str) -> str:
            try:
                float(v)
                return span(c["num"], v)
            except ValueError:
                return span(c["str"], json.dumps(v))
        fields = list(zip(header, row))
        short = [f for f in fields if len(f[1]) <= 24]
        long = [f for f in fields if len(f[1]) > 24]
        ordered = short + long
        lines = {k: f'  {span(c["key"], json.dumps(k))}{span(c["punct"], ":")} {value(v)}'
                    + (span(c["punct"], ",") if i < len(ordered) - 1 else "")
                 for i, (k, v) in enumerate(ordered)}
        # Each line's length in characters, as shown.
        chars = {k: 2 + len(json.dumps(k)) + 2 + (len(v) if re.fullmatch(r"-?[\d.eE+-]+", v)
                                                  else len(json.dumps(v))) + 1
                 for k, v in ordered}
        per = cls.RECORD_ROWS_PER_COLUMN
        if width_px is not None and short:
            for per in range(cls.RECORD_MIN_ROWS, len(short) + 1):
                groups = [short[i:i + per] for i in range(0, len(short), per)]
                needed = sum(max(chars[k] for k, _ in g) * char_px + 28 for g in groups)
                if needed <= width_px:
                    break
            per = math.ceil(len(short) / math.ceil(len(short) / per))   # columns evened out
        columns = [[lines[k] for k, _ in short[i:i + per]] for i in range(0, len(short), per)] or [[]]
        columns[0].insert(0, span(c["punct"], "{"))
        tail = [lines[k] for k, _ in long] + [span(c["punct"], "}")]
        pre = lambda text: f'<pre style="margin:0">{text}</pre>'
        cells = "".join(f'<td valign="top" style="padding-right:28px">{pre(chr(10).join(col))}</td>'
                        for col in columns)
        return (f'<table cellspacing="0" cellpadding="0"><tr>{cells}</tr>'
                f'<tr><td colspan="{len(columns)}">{pre(chr(10).join(tail))}</td></tr></table>')

    def _show_record(self, kind: str, header: List[str], row: Optional[List[str]]) -> None:
        """The panel over the throughput plots, showing row (the newest of
        NR-Scope's monitor.csv or monitor_rach.csv)."""
        from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

        canvas = self.fig.canvas
        if self.record_panel is None:
            panel = QtWidgets.QFrame(canvas)
            panel.setObjectName("recordPanel")
            panel.setStyleSheet(
                "#recordPanel { background: #ffffff; border: 1px solid #c9c7c1; border-radius: 8px; }"
                " QLabel { background: transparent; border: none; }")
            shadow = QtWidgets.QGraphicsDropShadowEffect(panel)
            shadow.setBlurRadius(18)
            shadow.setOffset(0, 3)
            shadow.setColor(QtGui.QColor(0, 0, 0, 60))
            panel.setGraphicsEffect(shadow)
            column = QtWidgets.QVBoxLayout(panel)
            column.setContentsMargins(14, 10, 10, 12)
            column.setSpacing(8)
            top = QtWidgets.QHBoxLayout()
            panel.title = QtWidgets.QLabel()
            panel.title.setTextFormat(QtCore.Qt.TextFormat.RichText)
            top.addWidget(panel.title, 1)
            close = QtWidgets.QPushButton("×")
            close.setFlat(True)
            close.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            close.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            close.setStyleSheet("QPushButton { border: none; font-size: 18px; color: #52514e; padding: 0 4px; }"
                                " QPushButton:hover { color: #0b0b0b; }")
            close.clicked.connect(self._hide_record)
            top.addWidget(close, 0, QtCore.Qt.AlignmentFlag.AlignTop)
            column.addLayout(top)
            panel.body = QtWidgets.QLabel()
            panel.body.setTextFormat(QtCore.Qt.TextFormat.RichText)
            panel.body.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            panel.body.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
            mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
            mono.setPixelSize(11)
            panel.body.setFont(mono)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidget(panel.body)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: #ffffff; }")
            column.addWidget(scroll, 1)
            self.record_panel = panel
        panel = self.record_panel
        panel.kind = kind
        muted = self.RECORD_COLORS["muted"]
        panel.title.setText(
            f'<span style="font-size:12px; font-weight:600; color:{muted}">'
            f'EXAMPLE {kind}</span>')
        # Over the top row of plots: from the left edge (over Cell Status and
        # Active Users) across the throughput plots, down to their "seconds
        # ago" labels.
        rates = [p.ax for p in self.monitor_state["panes"] if isinstance(p, StackedRatePane)]
        margins = panel.layout().contentsMargins()
        x, y, w, h = 8, 8, canvas.width() - 16, canvas.height() // 2
        if rates:
            renderer = self.fig.canvas.get_renderer()
            boxes = [ax.get_tightbbox(renderer) for ax in rates]   # display pixels, origin bottom-left
            scale = canvas.width() / self.fig.bbox.width   # (hi-dpi: display vs widget pixels)
            x1 = max(ax.get_position().x1 for ax in rates) * self.fig.bbox.width * scale
            y1 = max(ax.get_position().y1 for ax in rates) * self.fig.bbox.height
            y0 = min(b.y0 for b in boxes)
            x, y = 8, round((self.fig.bbox.height - y1) * scale)
            w, h = round(x1) - x, round((y1 - y0) * scale)
        text_w = w - margins.left() - margins.right() - 20   # (room for a scrollbar)
        panel.body.setText(
            self._record_html(header, row, text_w, panel.body.fontMetrics().horizontalAdvance("0"))
            if row and header else f'<span style="color:{muted}">No {kind} rows read yet.</span>')
        # As tall as the record needs (RACH's is short), at most that area.
        needed = (panel.body.sizeHint().height() + panel.title.sizeHint().height()
                  + panel.layout().spacing() + margins.top() + margins.bottom() + 24)
        panel.setGeometry(x, y, w, min(needed, h))
        panel.show()
        panel.raise_()

    def _fast_forward_scan(self) -> None:
        """Have Scan's replay write the rest of its trace now and pause at
        the end (replay_control.FAST_FORWARD_SIGNAL); Pause then reads Resume."""
        if not self.replay_pids[1]:
            return
        for pid in self.replay_pids[1]:
            try:
                os.kill(pid, FAST_FORWARD_SIGNAL)
            except ProcessLookupError:
                print(f"fast forward: process {pid} is gone", file=sys.stderr)
        self.paused[1] = True
        self._refresh_controls()

    def _show_stop(self) -> None:
        self._refresh_controls()

    def _end_live_follow(self, mode: int) -> None:
        """Stop following mode's live run: the mode keeps what it shows."""
        if mode == 1:
            self._stop_scan_replay()
        else:
            self._stop_monitor_feeds()
            self.replay_pids[0] = []   # nothing left to pause
            self.paused[0] = False
        self._live_hosts[mode] = None
        self._refresh_controls()

    def _stop_live(self, mode: int) -> None:
        """Stop: stop following mode's live run, so it keeps what it shows,
        and stop the run itself on its host (cmd.sh bg stop, in the
        background: cellscout or NR-Scope shuts the radio down gracefully)."""
        from matplotlib.backends.qt_compat import QtCore, QtWidgets

        host = self._live_hosts[mode]
        if host is None:
            return
        self._end_live_follow(mode)
        self._stopping[mode] = True
        self._show_stop()
        self._layout_buttons()
        result: Future = Future()

        def work():
            try:
                result.set_result(stop_background_run(host))
            except Exception as e:  # noqa: BLE001 -- reported in the dialog
                result.set_result((False, str(e)))
        threading.Thread(target=work, daemon=True).start()

        def check():
            if not result.done():
                QtCore.QTimer.singleShot(200, check)
                return
            stopped, said = result.result()
            self._stopping[mode] = False
            self._show_stop()
            self._layout_buttons()
            print(f"stop on {host.name}: {said}", file=sys.stderr)
            if not stopped:
                QtWidgets.QMessageBox.warning(
                    self.fig.canvas.manager.window, f"Couldn't stop the run on {host.name}",
                    f"{said}\n\nStop it there with {host.repo}/scripts/cmd.sh bg stop.")
        QtCore.QTimer.singleShot(200, check)

    def _set_source(self, mode: int, label: Optional[str]) -> None:
        """Mode now shows label: tick it in its Source menu (or, for None,
        untick everything)."""
        self._sources[mode] = label
        for name, action in self._source_actions[mode].items():
            action.setChecked(name == label)
        self._update_mode_label()

    def _mode_label(self, mode: int) -> str:
        """What the mode label says for mode: where its Source is (MODE_LABELS)."""
        label = self._sources[mode]
        if not label:
            return self.mode_titles[mode]
        text = MODE_LABELS[mode].format(place=label.split(" (")[0].strip())
        return text + (" (Live)" if "(live)" in label.lower() else "")

    def _update_mode_label(self) -> None:
        """The header, and each mode's label; the buttons after a label move
        with its width."""
        index = self.tabs.currentIndex()
        self.header_title.setText(
            f"{HEADER_TITLE}")
            # f"{HEADER_TITLE} — {HEADER_COMBINED_NAME if self.combined else HEADER_MODE_NAMES[index]}")
        for mode, title in enumerate(self.titles):
            title.setText(self._mode_label(mode))
            title.resize(title.fontMetrics().horizontalAdvance(title.text()) + 2, title.height())
        if self._controls_ready:
            self._layout_buttons()

    def _check_live(self, mode: int, marker: str, what: str, script: str, label: str,
                    on_found, host: LiveHost, start=None, action: str = "check") -> None:
        """Check, in the background (cmd.sh bg status, over ssh for a remote
        host, while the mode's Source button says so), for an active run on
        host that is what (by its dir name's marker); then call
        on_found(run dir). If there's none, keep the mode's current source
        and say how to start one (script), or, given start (a blocking
        function returning (started, message)), offer to start one; if
        another kind of run is active on a host that can_replace, offer to
        stop it and start one instead. action: "check", "start" (start one,
        then follow it) or "replace" (stop the active run first)."""
        from matplotlib.backends.qt_compat import QtCore

        if self._live_check is not None:
            return
        result: Future = Future()

        def work():
            try:
                if action == "replace":
                    stopped, said = stop_background_run(host)
                    if not stopped:
                        result.set_result((None, f"Couldn't stop the active run:\n{said}"))
                        return
                if action in ("start", "replace"):
                    started, said = start()
                    if not started:
                        result.set_result((None, f"Couldn't start it:\n{said}"))
                        return
                    for _ in range(50):   # its dir is the active run once cmd.sh returns
                        run_dir, status = live_run(marker, what, host)
                        if run_dir is not None:
                            break
                        time.sleep(0.2)
                    result.set_result((run_dir, status))
                    return
                result.set_result(live_run(marker, what, host))
            except Exception as e:  # noqa: BLE001 -- reported in the dialog
                result.set_exception(e)
        threading.Thread(target=work, daemon=True).start()
        self._live_check = result
        button = self.loads[mode]
        size = button.size()
        button.setEnabled(False)
        button.setText({"check": f"Checking {host.name}…", "start": f"Starting on {host.name}…",
                        "replace": f"Switching {host.name}…"}[action])
        button.adjustSize()
        button.resize(button.width() + 10, size.height())
        self._layout_buttons()

        def check():
            if not result.done():
                QtCore.QTimer.singleShot(100, check)
                return
            self._live_check = None
            button.setEnabled(True)
            button.setText("Source")
            button.resize(size)
            self._layout_buttons()
            try:
                run_dir, status = result.result()
            except Exception as e:  # noqa: BLE001
                run_dir, status = None, f"Could not check ({e})."
            if run_dir is None:
                self._set_source(mode, self._sources[mode])   # the menu ticked the failed choice
                choice = self._tell_to_start(what, status, script, label, host,
                                             can_start=start is not None and action == "check")
                if choice == "replace":
                    # The other mode may be following the run that's about to stop.
                    other = 1 - mode
                    if self._live_hosts[other] == host:
                        self._end_live_follow(other)
                        self._show_stop()
                        self._layout_buttons()
                if choice:
                    self._check_live(mode, marker, what, script, label, on_found, host, start,
                                     action=choice)
                return
            on_found(run_dir)
        QtCore.QTimer.singleShot(100, check)

    def _tell_to_start(self, what: str, status: str, script: str, label: str,
                       host: LiveHost, can_start: bool = False) -> Optional[str]:
        """Say there's no what to follow on host. With can_start, offer to
        start one ("start"), or, if another kind of run is active on a host
        that can_replace, to stop it and start one ("replace"). Returns the
        choice, or None."""
        from matplotlib.backends.qt_compat import QtWidgets
        other = "something else" in status
        failed = status.startswith("Couldn't")
        where = host.remote or host.name
        window = self.fig.canvas.manager.window
        if other and can_start and host.can_replace:
            kind = run_kind(status)
            article = "an" if what[0] in "AEIOUaeiou" or what.startswith("NR") else "a"
            text = (f"{kind[0].upper() + kind[1:]} is already running on {host.name} "
                    f"({os.path.basename(status.rsplit('): ', 1)[-1].strip())}).\n\n"
                    f"Only one runs at a time. Stop it and start {article} {what} instead?")
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Question,
                                        f"{kind[0].upper() + kind[1:]} is running on {host.name}",
                                        text, QtWidgets.QMessageBox.StandardButton.Cancel, window)
            yes = box.addButton(f"Stop it, start {what}", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
            box.exec()
            return "replace" if box.clickedButton() is yes else None
        text = f"No {what} is active on {where}.\n\n{status}\n\n"
        if other:
            text += (f"{host.name} runs one background run at a time, so stop the active one "
                     f"first ({host.repo}/scripts/cmd.sh bg stop).")
        elif can_start and not failed:
            box = QtWidgets.QMessageBox(
                QtWidgets.QMessageBox.Icon.Question, f"Nothing to follow on {host.name}",
                text + f"Start one now on {host.name}? It runs until stopped "
                       f"(Stop, or {host.repo}/scripts/cmd.sh bg stop).",
                QtWidgets.QMessageBox.StandardButton.Cancel, window)
            start_button = box.addButton(f"Start {what}", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
            box.exec()
            return "start" if box.clickedButton() is start_button else None
        elif not failed:
            text += f"Start one with {script} (from this repo), then pick Source → {label} again."
        QtWidgets.QMessageBox.information(window, f"Nothing to follow on {host.name}", text.strip())
        return None

    def _start_monitor(self, label: str, feeds: List[subprocess.Popen],
                       pausable: List[subprocess.Popen],
                       live_host: Optional[LiveHost] = None) -> None:
        """Monitor now shows label, fed by feeds (pausable: the ones Pause
        signals; for a live run on live_host, Stop stops it)."""
        self._monitor_feeds = feeds
        if not pausable or live_host is not None:   # nothing to jump through
            self._monitor_inputs = None
        self._live_hosts[0] = live_host
        self._set_source(0, label)
        self.replay_pids[0] = [proc.pid for proc in pausable]
        self.paused[0] = False
        self._refresh_controls()

    def _reset_monitor_inputs(self) -> None:
        """Stop what feeds Monitor, empty its CSVs and start Monitor over."""
        self._stop_monitor_feeds()
        for path in self.monitor_outputs:
            if path:
                open(path, "w").close()
        if self.on_monitor_restart is not None:
            self.on_monitor_restart()

    def _load_monitor_replay(self, label: Optional[str], dci: str, rach: str,
                             ssb: Optional[str] = None, start_pct: float = 0.0) -> None:
        """Replay this trace in Monitor (replay.py, looping), from start_pct
        percent of the way through its time. Its SSB log too, if it has one
        and viz reads one (--ssb)."""
        self._reset_monitor_inputs()
        out_dci, out_rach, out_ssb = self.monitor_outputs
        command = [sys.executable, REPLAY_CSV, dci, rach, out_dci, out_rach,
                   "--speed", MONITOR_SPEED, "--loop", "--start", f"{start_pct:g}"]
        if ssb and out_ssb:
            command += ["--ssb", ssb, out_ssb]
        replay = subprocess.Popen(command, stderr=subprocess.DEVNULL)
        self._monitor_inputs = (dci, rach, ssb)
        self._start_monitor(label, [replay], [replay])

    def _jump(self) -> None:
        """Restart Monitor's replay from the percent in the jump box."""
        from matplotlib.backends.qt_compat import QtCore

        try:
            pct = float(self.jump_box.text().rstrip("%"))
        except ValueError:
            return
        if self._monitor_inputs is None or not 0 <= pct < 100:
            return
        self._load_monitor_replay(self._sources[0], *self._monitor_inputs, start_pct=pct)
        self.jump_box.setText(f"{pct:.2f}%")   # until Monitor's time catches up
        # Back to the figure, for matplotlib's keyboard shortcuts.
        self.fig.canvas.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    @staticmethod
    def _make_jump_box_watch(switcher: "ModeSwitcher", box):
        """An event filter for the jump box: on focus (a click), drop the
        shown position's "%" and select it all, so typing replaces it; Esc
        gives up and goes back to showing the position."""
        from matplotlib.backends.qt_compat import QtCore

        class Watch(QtCore.QObject):
            select_on_release = False

            def eventFilter(self, obj, event):
                kind = event.type()
                if (kind in (QtCore.QEvent.Type.FocusIn, QtCore.QEvent.Type.MouseButtonPress)
                        and box.text().endswith("%")):
                    box.setText(box.text().rstrip("%"))
                    box.selectAll()
                    self.select_on_release = True   # the click deselects it again
                elif kind == QtCore.QEvent.Type.MouseButtonRelease and self.select_on_release:
                    self.select_on_release = False
                    QtCore.QTimer.singleShot(0, box.selectAll)   # once the click is done with it
                elif kind == QtCore.QEvent.Type.KeyPress and event.key() == QtCore.Qt.Key.Key_Escape:
                    switcher.fig.canvas.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
                    return True
                return False

        return Watch(box)

    def show_monitor_time(self, now: Optional[float]) -> None:
        """Show in the jump box how far through the trace Monitor's display
        time (now) is, in percent of the DCI log's time span (what Jump
        takes), unless the box is being typed in."""
        box = self.jump_box
        if now is None or not box.isVisible() or box.hasFocus() or self._monitor_inputs is None:
            return
        dci = self._monitor_inputs[0]
        if dci not in self._trace_spans:
            from replay import time_span

            try:
                with open(dci) as fin:
                    fin.readline()
                    self._trace_spans[dci] = time_span(fin, dci)
            except (OSError, SystemExit):
                self._trace_spans[dci] = None
        span = self._trace_spans[dci]
        if span is None or span[1] <= span[0]:
            return
        pct = min(100.0, max(0.0, 100.0 * (now - span[0]) / (span[1] - span[0])))
        text = f"{pct:.2f}%"
        if box.text() != text:
            box.setText(text)

    def _show_jump(self) -> None:
        self._refresh_controls()

    def _load_monitor_live(self, label: str, host: LiveHost, start_args: str) -> None:
        """Stream the live NR-Scope run on host into Monitor, once a
        background check finds one running; else offer to start one (cmd.sh
        bg start start_args), and keep showing what Monitor showed."""
        def follow(run_dir: str) -> None:
            self._reset_monitor_inputs()
            names = (("monitor.csv",), ("monitor_rach.csv",), LIVE_SSB_NAMES)
            streams = [follow_remote_csv([os.path.join(run_dir, n) for n in alts], out, host)
                       for alts, out in zip(names, self.monitor_outputs) if out]
            relays = [relay for _ssh_proc, relay in streams]
            # Relays first, so stopping them doesn't leave ssh blocked on a full pipe.
            self._start_monitor(label, relays + [ssh for ssh, _ in streams], relays,
                                live_host=host)
        self._check_live(0, "_nrscope", "NR-Scope run", "scripts/start_nrscope.sh",
                         label, follow, host=host,
                         start=lambda: start_background_run(host, f"start {start_args}"))

    def _stop_monitor_feeds(self) -> None:
        """Stop what feeds Monitor's CSVs (Load's, or the runner's) and wait
        for it to exit, so nothing writes after the files are emptied."""
        for proc in self._monitor_feeds:
            proc.terminate()
        for proc in self._monitor_feeds:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._monitor_feeds = []
        for pid in self._runner_monitor_feeds:
            _stop_pid(pid)
        self._runner_monitor_feeds = []

    def _stop_scan_replay(self) -> None:
        """Stop the Scan replay (the runner's, or one Source started) and wait
        for it to exit, so it doesn't write after its files are emptied."""
        if self._scan_replay is not None:
            self._scan_replay.terminate()
            try:
                self._scan_replay.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._scan_replay.kill()
            self._scan_replay = None
            return
        for pid in self.replay_pids[1]:
            _stop_pid(pid)

    def _label_anonymize_button(self, _checked=None) -> None:
        self.anonymize.setText(self.ANONYMIZE_LABELS[self.anonymize.isChecked()])

    @property
    def is_monitor(self) -> bool:
        return self.tabs.currentIndex() == 0

    def top_margin(self) -> float:
        return self.COMBINED_TOP_MARGIN if self.combined else self.TOP_MARGIN

    @property
    def monitor_shown(self) -> bool:
        """Monitor's figure is on screen (its tab, or the Combined page)."""
        return self.combined or self.is_monitor

    @property
    def scan_shown(self) -> bool:
        return self.combined or not self.is_monitor

    def tick_scan(self) -> None:
        if self.scan_pipeline is None:
            return
        if self.scan_pipeline.truncated():
            self._restart_scan()
        ctx = self.scan_pipeline.tick()
        if ctx is None:
            return
        # The page's table follows along even while Scan is hidden.
        self.cell_table.ingest(ctx.new_cells)
        if self.scan_pipeline.scm_feed is not None:
            self.cell_table.locate(self.scan_pipeline.scm_feed.locator)
        self._push_page_cells()
        backlog = self._scan_backlog
        if backlog is not None:
            ctx = ScanTickContext(now=ctx.now, new_cells=backlog.new_cells + ctx.new_cells,
                                  new_geo_cells=backlog.new_geo_cells + ctx.new_geo_cells,
                                  new_candidates=backlog.new_candidates + ctx.new_candidates)
        if not self.scan_shown or not self.scan_panes:
            self._scan_backlog = ctx   # Scan hidden (or not built yet): hold on to it
            return
        self._scan_backlog = None
        for pane in self.scan_panes:
            pane.update(ctx)
        self._enable_scm_button()
        self._push_page_anonymize()   # new cells may have new stand-in letters

    def _restart_scan(self) -> None:
        """Start Scan mode over: fresh inputs (and exporter process) and a
        fresh left half of the page. The browser and caches are kept."""
        self.scan_pipeline.close()
        self.scan_pipeline = self.scan_pipeline_factory()
        self._scan_backlog = None
        self.cell_table = CellTable()
        self._push_page_cells()
        self._pick_cells([])
        if self.scan_left is None:
            return   # page not built yet; it'll start fresh when it is
        for pane in self.scan_panes:
            ANONYMIZER.unsubscribe(pane)
        old = (self._scan_top_canvas, self._scan_map_canvas)
        for widget in old:
            self._take(widget)
        self._build_scan_canvases()
        self._place_scan_widgets()
        for widget in old:
            widget.deleteLater()

    def _on_tab_changed(self, index: int) -> None:
        if index == 1:
            self._ensure_scan_page()
        self.stack.setCurrentIndex(2 if self.combined else index)
        self._update_mode_label()
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None:
            toolbar.setEnabled(self.monitor_shown)  # it only drives the monitor figure
        if self.monitor_shown:
            # Full redraw, which also refreshes the blit background.
            self.fig.canvas.draw_idle()
        self.tabs.raise_()
        self._refresh_controls()

    def _build_scan_page(self):
        from matplotlib.backends.qt_compat import QtCore, QtWidgets

        if self.web_view_cls is None:
            browser = QtWidgets.QLabel("Qt WebEngine is not installed")
            browser.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        else:
            browser = self.web_view_cls()
            self.browser = browser
            # Row clicks in the page's table come back as console messages.
            page_cls = _web_page_class()
            if page_cls is not None:
                switcher = self

                class Page(page_cls):
                    def javaScriptConsoleMessage(self, _level, message, _line, _source):
                        if message.startswith(PAGE_PICK_PREFIX):
                            try:
                                switcher._toggle_pick(int(message[len(PAGE_PICK_PREFIX):]))
                            except ValueError:
                                pass

                browser.setPage(Page(browser))
            # No disk cache: QtWebEngine would otherwise keep showing an old
            # copy of the page (mock_scm/scm.html) after it changes.
            profile = browser.page().profile()
            profile.setHttpCacheType(type(profile).MemoryHttpCache)
            profile.clearHttpCache()
            # The page (mock_scm/scm.html) shows the cell table and follows
            # Anonymize: send both whenever it loads (Anonymize first, so it
            # never shows the table un-anonymized) and whenever they change.
            browser.loadFinished.connect(lambda _ok: (self._push_page_anonymize(force=True),
                                                      self._push_page_cells(force=True),
                                                      self._pick_cells(self._picked)))
            ANONYMIZER.subscribe(self._push_page_anonymize)
            if SCAN_URL:
                browser.setUrl(QtCore.QUrl(SCAN_URL))
            else:
                browser.setHtml("<p>Set VIZ_SCAN_URL to choose the page shown here.</p>")

        self._scan_browser = browser
        self._build_scan_canvases()
        self.scan_left = QtWidgets.QWidget()
        self._scan_left_column = QtWidgets.QVBoxLayout(self.scan_left)
        self._scan_left_column.setContentsMargins(0, 0, 0, 0)
        self._scan_left_column.setSpacing(0)
        page = QtWidgets.QWidget()
        self.scan_row = QtWidgets.QHBoxLayout(page)
        self.scan_row.setContentsMargins(0, 0, 0, 0)
        self.scan_row.setSpacing(0)
        self.scan_row.addWidget(self.scan_left, 1)
        # The browser starts below the row of tabs and buttons, which can
        # then run on past the left half without covering the page.
        right = QtWidgets.QWidget()
        # The strip above the browser (behind the buttons) in the figure's
        # background, not the window's grey.
        right.setObjectName("scanRight")
        right.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        right.setStyleSheet(f"#scanRight {{ background: {THEME['bg']}; }}")
        right_column = QtWidgets.QVBoxLayout(right)
        right_column.setContentsMargins(   # (the page is below the header; the tabs row is over it)
            0, self.tabs.geometry().bottom() - self._header_h + self.TAB_POS_PX[1], 0, 0)
        self._scan_right_column = right_column
        self.scan_row.addWidget(right, 1)
        self._place_scan_widgets()
        return page

    def _ensure_scan_page(self) -> None:
        if self.stack.count() == 1:
            self.stack.addWidget(self._build_scan_page())

    def _ensure_combined_page(self) -> None:
        """The Combined page: Monitor's canvas on the left, Scan's on the
        right (its cell-search panes over the map and Cell information)."""
        from matplotlib.backends.qt_compat import QtWidgets

        if self._combined_page is not None:
            return
        self._ensure_scan_page()
        page = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self._combined_left = QtWidgets.QVBoxLayout()
        self._combined_left.setContentsMargins(0, 0, 0, 0)
        row.addLayout(self._combined_left, round(COMBINED_MONITOR_WIDTH * 1000))
        self._combined_line = QtWidgets.QFrame()   # between the halves
        self._combined_line.setFixedWidth(2)
        self._combined_line.setStyleSheet(f"background: {THEME['fg']};")
        row.addWidget(self._combined_line)
        self._combined_right = QtWidgets.QVBoxLayout()
        self._combined_right.setContentsMargins(0, 0, 0, 0)
        self._combined_right.setSpacing(0)
        self._combined_bottom = QtWidgets.QHBoxLayout()
        self._combined_bottom.setContentsMargins(0, 0, 0, 0)
        self._combined_bottom.setSpacing(0)
        self._combined_right.addLayout(self._combined_bottom, round((1 - COMBINED_SCAN_TOP) * 1000))
        row.addLayout(self._combined_right, round((1 - COMBINED_MONITOR_WIDTH) * 1000))
        self._combined_page = page
        self.stack.addWidget(page)   # (index 2)

    def _take(self, widget) -> None:
        """Take widget out of whichever of the pages' layouts holds it."""
        for name in ("_monitor_column", "_scan_left_column", "_scan_right_column",
                     "_combined_left", "_combined_right", "_combined_bottom"):
            layout = getattr(self, name, None)
            if layout is not None:
                layout.removeWidget(widget)

    def _place_scan_widgets(self) -> None:
        """Put Scan's canvases and browser on the Scan page (cell-search
        panes over the map, the browser right of them) or the Combined page
        (cell-search panes on top, map and browser side by side under them),
        and fit the top figure's layout to its share of the height."""
        widgets = (self._scan_top_canvas, self._scan_map_canvas, self._scan_browser)
        for widget in widgets:
            self._take(widget)
        if self.combined:
            top_frac = COMBINED_SCAN_TOP
            self._combined_right.insertWidget(0, self._scan_top_canvas, round(top_frac * 1000))
            self._combined_bottom.addWidget(self._scan_map_canvas, 1)
            self._combined_bottom.addWidget(self._scan_browser, 1)
        else:
            # Below the strip kept clear for the tabs, the two get equal heights.
            map_frac = (1 - self.TOP_MARGIN) / 2
            top_frac = 1 - map_frac
            self._scan_left_column.addWidget(self._scan_top_canvas, round(top_frac * 1000))
            self._scan_left_column.addWidget(self._scan_map_canvas, round(map_frac * 1000))
            self._scan_right_column.addWidget(self._scan_browser)
        gap = self.MAP_GAP / top_frac   # space above the map's title
        self._scan_top_fig.get_layout_engine().set(
            rect=(0, gap, 1, 1 - self.top_margin() / top_frac - gap))
        for widget in widgets:
            widget.show()
        self._scan_top_canvas.draw_idle()

    def _toggle_combined(self, on: bool) -> None:
        """Combined on or off: move the canvases and the browser, show that
        page, and have main rebuild Monitor's panes for their new space
        (compact without clustering when combined) once Qt has resized it."""
        from matplotlib.backends.qt_compat import QtCore

        if on:
            self._ensure_combined_page()   # (before combined is set: it builds the Scan page too)
        self.combined = on
        canvas = self.fig.canvas
        if on:
            self._take(canvas)
            self._combined_left.addWidget(canvas)
        else:
            self._take(canvas)
            self._monitor_column.addWidget(canvas)
        canvas.show()
        self._place_scan_widgets()
        self.stack.setCurrentIndex(2 if on else self.tabs.currentIndex())
        self._hide_record()
        self._update_mode_label()
        self._refresh_controls()
        canvas.setFocus()   # (not the jump box, which Qt would give it to)
        if self.on_monitor_relayout is not None:
            QtCore.QTimer.singleShot(150, lambda: self.on_monitor_relayout(on))

    def _push_page_anonymize(self, force: bool = False) -> None:
        """Tell the browser's page about Anonymize: on/off and each operator's
        stand-in letter and color, by calling its setAnonymize(), if it has
        one (other pages are left alone). Only sent when something changed."""
        if self.browser is None:
            return
        aliases = ANONYMIZER.aliases()
        state = json.dumps({
            "on": ANONYMIZER.on,
            "aliases": {op: {"letter": letter, "color": ANONYMIZER.letter_color(letter)}
                        for op, letter in aliases.items()},
        })
        if not force and state == self._page_anon_state:
            return
        self._page_anon_state = state
        self.browser.page().runJavaScript(
            f"window.setAnonymize && window.setAnonymize({state});")

    def _push_page_cells(self, force: bool = False) -> None:
        """Send the cell table to the browser's page, by calling its
        setCells(), if it has one. Only sent when something changed."""
        if self.browser is None or not (force or self.cell_table.dirty):
            return
        self.cell_table.dirty = False
        # Each cell's raw records (its expandable row) go once, not with every update.
        raw = self.cell_table.raw_updates(everything=force)
        if raw:
            self.browser.page().runJavaScript(f"window.setRaw && window.setRaw({json.dumps(raw)});")
        state = json.dumps(self.cell_table.rows())
        if not force and state == self._page_cells_state:
            return
        self._page_cells_state = state
        self.browser.page().runJavaScript(f"window.setCells && window.setCells({state});")

    def _pick_cells(self, ncis: List[int], scroll: bool = True) -> None:
        """Select these cells (NCIs) for Export to ZMS, and highlight them
        in the page's table, by calling its setPicked(), if it has one;
        scroll brings the first into view. A map click replaces the
        selection; a click on a row of the table toggles that cell."""
        self._picked = ncis
        self._enable_scm_button()
        if self.browser is not None:
            self.browser.page().runJavaScript(
                f"window.setPicked && window.setPicked({json.dumps(ncis)}, {json.dumps(scroll)});")

    def _toggle_pick(self, nci: int) -> None:
        """A row clicked in the page's table: add its cell to the selection,
        or take it out."""
        picked = [n for n in self._picked if n != nci]
        if len(picked) == len(self._picked):
            picked.append(nci)
        self._pick_cells(picked, scroll=False)

    def _build_scan_canvases(self) -> None:
        """Scan's two figures and their panes: the cell-search panes, and
        the map (placed by _place_scan_widgets)."""
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.backends.qt_compat import QtCore, QtWidgets
        from matplotlib.figure import Figure

        # Two figures: the cell-search panes, and the map. Separate canvases
        # so the frequent redraws of the top one (counts, histograms) don't
        # redraw the map, which costs as much as everything else together.
        # Default dpi, like the monitor figure. (Not self.fig.dpi: on HiDPI
        # screens the Qt canvas has already scaled that by the pixel ratio,
        # and the new canvas would scale it again.)
        top_fig = Figure(layout="constrained")
        top_canvas = FigureCanvasQTAgg(top_fig)
        map_fig = Figure(layout="constrained")
        map_canvas = FigureCanvasQTAgg(map_fig)
        self._scan_top_fig, self._scan_top_canvas, self._scan_map_canvas = top_fig, top_canvas, map_canvas

        self.cell_map = CellMapPane(map_fig.add_subplot())
        self.cell_map.on_pick = self._pick_cells
        cell_scout = CellScoutPane(top_fig, top_fig.add_gridspec(1, 1)[0, 0])
        scan_progress = ScanProgressPane(top_fig.add_subplot(cell_scout.progress_cell))
        self.scan_panes = [cell_scout, scan_progress, self.cell_map]
        for pane in self.scan_panes:
            pane.render(None)   # empty state until the first report arrives

        self._enable_scm_button()

    def _place_size_buttons(self, width: int) -> None:
        """The window-size buttons, side by side at the top right (in the header)."""
        x = width - self.TAB_POS_PX[0]
        for button in reversed(self.size_buttons):
            x -= button.width()
            button.move(x, self.TAB_POS_PX[1])
            button.raise_()
            x -= 4

    def _toggle_full_screen(self) -> None:
        """Full screen, or from full screen back to a window filling the
        screen (which can then be resized)."""
        window = self.fig.canvas.manager.window
        if window.isFullScreen():
            window.showMaximized()
        else:
            window.showFullScreen()

    def _update_full_button(self) -> None:
        from matplotlib.backends.qt_compat import QtWidgets

        full = self.fig.canvas.manager.window.isFullScreen()
        pixmap = (QtWidgets.QStyle.StandardPixmap.SP_TitleBarNormalButton if full
                  else QtWidgets.QStyle.StandardPixmap.SP_TitleBarMaxButton)
        self.full_button.setIcon(self.full_button.style().standardIcon(pixmap))
        self.full_button.setToolTip("Leave full screen" if full else "Full screen")

    def _layout_buttons(self) -> None:
        """Place the controls. One mode at a time: its label after the tabs,
        then its buttons in a row (Source, Pause, ...). Combined: each mode
        over its half of the page, its label on a line of its own above its
        buttons, both centered in the half."""
        if not self._controls_ready:
            return
        for button in self.scm_buttons.values():   # each as wide as its current label
            button.resize(button.fontMetrics().horizontalAdvance(button.text()) + 30,
                          self.anonymize.height())
        gap = self.TAB_GAP_PX // 2
        y0 = self._header_h + self.TAB_POS_PX[1]
        row_h = self.tabs.height()

        def place_row(widgets, x, y):
            for widget in widgets:
                widget.move(x, y)
                x += widget.width() + gap

        if not self.combined:
            mode = self.tabs.currentIndex()
            title = self.titles[mode]
            title.setGeometry(self.tabs.geometry().right() + 1 + self.TAB_GAP_PX, y0,
                              title.width(), row_h)
            place_row([w for w in self._row_widgets(mode) if not w.isHidden()],
                      title.geometry().right() + 1 + self.TAB_GAP_PX, y0)
            return
        container = self.tabs.parentWidget()
        split = self._combined_line.mapTo(container, self._combined_line.rect().topLeft()).x()
        halves = ((0, split), (split + self._combined_line.width(), container.width()))
        for mode, (left, right) in enumerate(halves):
            middle = (left + right) // 2
            title = self.titles[mode]
            title_h = title.fontMetrics().height() + 4
            title.setGeometry(middle - title.width() // 2, y0, title.width(), title_h)
            widgets = [w for w in self._row_widgets(mode) if not w.isHidden()]
            total = sum(w.width() for w in widgets) + gap * max(0, len(widgets) - 1)
            place_row(widgets, max(left + self.TAB_POS_PX[0], middle - total // 2),
                      y0 + title_h + 4)

    def _place_scm_buttons(self) -> None:
        self._layout_buttons()

    def _scm_records(self, selected: bool) -> List[dict]:
        """What an export sends: the map's records, or only the picked cells'."""
        cell_map = getattr(self, "cell_map", None)
        if cell_map is None:
            return []
        records = cell_map.scm_records()
        if selected:
            picked = set(self._picked)
            records = [r for r in records if r.get("nci") in picked]
        return records

    def _enable_scm_button(self) -> None:
        """Each export button is enabled when it has records to import
        (including cells that aren't on the map; for "selected", once cells
        are picked on the map), except while an import is running."""
        for selected, button in self.scm_buttons.items():
            button.setEnabled(self._scm_upload is None and bool(self._scm_records(selected)))

    def _import_to_scm(self, selected: bool = False) -> None:
        """Upload the map's records (all, or the picked cells') in the
        background, one POST per record, showing progress and then the
        outcome on the button that was clicked. With no ZMS configured
        (SCM_CONFIG_PATH), save them to a file instead; if ZMS is configured
        but unreachable, say so in a dialog."""
        from matplotlib.backends.qt_compat import QtCore, QtWidgets

        if self._scm_upload is not None:
            return   # one import at a time
        records = self._scm_records(selected)
        if not records:
            return
        button = self.scm_buttons[selected]
        idle_label = self.SCM_SELECTED_LABEL if selected else self.SCM_BUTTON_LABEL
        if SCM_CONFIG_PATH is None:
            label = self._save_scm_records(records)
            if label:
                self._set_scm_label(button, label)
                QtCore.QTimer.singleShot(2500, lambda: self._set_scm_label(button, idle_label))
            return
        result: Future = Future()

        def work():
            try:
                result.set_result(submit_to_scm(records))
            except Exception as e:  # noqa: BLE001 -- reported on the button
                result.set_exception(e)
        threading.Thread(target=work, daemon=True).start()
        self._scm_upload = result
        self._enable_scm_button()
        self._set_scm_label(button, "Exporting…")

        def check():
            if not result.done():
                QtCore.QTimer.singleShot(100, check)
                return
            self._scm_upload = None
            self._enable_scm_button()
            error = None   # (title, text) for a dialog
            try:
                up = result.result()
            except ScmUnreachable as e:
                print(f"Export to ZMS: endpoint unreachable ({e})", file=sys.stderr)
                label = "ZMS unreachable"
                error = ("ZMS unreachable", f"Couldn't connect to the ZMS endpoint in "
                         f"{SCM_CONFIG_PATH} ({e}). Nothing was exported.")
            except (OSError, ValueError) as e:
                print(f"Export to ZMS failed: {SCM_CONFIG_PATH}: {e}", file=sys.stderr)
                label = "Export failed"
                error = ("Export to ZMS failed", f"{SCM_CONFIG_PATH}: {e}")
            else:
                label = f"Exported {up.uploaded} ✓"
                if up.failed:
                    label = f"Exported {up.uploaded}, {up.failed} failed"
                if up.skipped:
                    label += f" ({up.skipped} skipped)"
            self._set_scm_label(button, label)
            if error:
                QtWidgets.QMessageBox.warning(self.fig.canvas.manager.window, *error)
            QtCore.QTimer.singleShot(2500, lambda: self._set_scm_label(button, idle_label))
        QtCore.QTimer.singleShot(100, check)

    def _save_scm_records(self, records: List[dict]) -> Optional[str]:
        """Ask for a file and write the records to it, as JSONL, one SCM
        record per line (what cellscout_scm_exporter.py prints). Returns the
        button's label for the outcome, or None if the dialog was cancelled."""
        from matplotlib.backends.qt_compat import QtWidgets

        default = os.path.join(os.getcwd(), time.strftime("scm_records_%Y%m%d_%H%M%S.jsonl"))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.fig.canvas.manager.window,
            f"Export to ZMS: save {len(records)} SCM record{'s' * (len(records) != 1)} to a file",
            default, "JSON Lines (*.jsonl);;All files (*)")
        if not path:
            return None
        try:
            with open(path, "w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
        except OSError as e:
            print(f"Saving SCM records failed: {path}: {e}", file=sys.stderr)
            return "Save failed"
        print(f"Saved {len(records)} SCM records to {path}", file=sys.stderr)
        return f"Saved {len(records)} to file ✓"

    def _set_scm_label(self, button, label: str) -> None:
        button.setText(label)
        self._place_scm_buttons()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _expand_polars_into_lower_gap(panes: List[Pane]) -> None:
    """tight_layout leaves a wider gap below the middle row than its panes
    need (the polar circles' bottoms are 'tight' and the clustering pane's
    header band is small, but the 'MAC Scheduling' title reserves a lot
    of space above itself). Reclaim the wasted space by extending every
    middle-row pane downward to within `gap` of the scheduler's top edge.
    The scheduler axes itself is left untouched. The polar circles, which
    the row's height limits, also grow upward, their titles to within
    `top_gap` of the data-rate plots' "seconds ago" labels."""
    sched = next((p for p in panes if isinstance(p, SchedulerPane)), None)
    if sched is None:
        return
    gap = 0.035  # figure-fraction gap to leave above the scheduler
    top_gap = 0.022  # ... and between the data-rate labels and the polar titles
    new_y0 = sched.ax.get_position().y1 + gap
    fig = sched.ax.figure
    renderer = fig.canvas.get_renderer()
    rate_bottoms = [fig.transFigure.inverted().transform(
                        pane.ax.get_tightbbox(renderer).p0)[1]
                    for pane in panes if isinstance(pane, StackedRatePane)]
    for pane in panes:
        if isinstance(pane, QualityPolarPane):
            pos = pane.ax.get_position()
            y1 = pos.y1
            if rate_bottoms:
                title_px = pane.ax.title.get_window_extent(renderer).height
                pad_px = plt.rcParams["axes.titlepad"] * fig.dpi / 72
                above = (title_px + pad_px) / fig.bbox.height   # the title, and its pad
                y1 = max(y1, min(rate_bottoms) - top_gap - above)
            # Across, the whole grid cell (tight_layout leaves a polar narrower).
            cell = pane.ax.get_subplotspec().get_position(fig)
            x0, x1 = min(pos.x0, cell.x0), max(pos.x1, cell.x1)
            y0 = min(pos.y0, new_y0)
            pane.ax.set_position([x0, y0, x1 - x0, y1 - y0])
        elif isinstance(pane, ClusteringPane):
            # Its bottom (the centroid captions) stays clear of the scheduler's title.
            _expand_clustering_pane(pane, sched.ax.get_position().y1 + 0.015)


def _expand_clustering_pane(pane: "ClusteringPane", new_y0: float) -> None:
    """Extend the clustering pane's cell downward to `new_y0`, scaling its
    sub-axes (main PCA, k insets, header band) so their relative positions
    inside the cell are preserved."""
    layout = pane.layout
    all_axes = [layout["main"], *layout["insets"], layout["header_ax"]]
    cell_y0 = min(ax.get_position().y0 for ax in all_axes)
    cell_y1 = max(ax.get_position().y1 for ax in all_axes)
    cell_h = cell_y1 - cell_y0
    if new_y0 >= cell_y0 or cell_h <= 0:
        return
    new_h = cell_y1 - new_y0
    for ax in all_axes:
        pos = ax.get_position()
        rel_y0 = (pos.y0 - cell_y0) / cell_h
        rel_h = pos.height / cell_h
        ax.set_position([
            pos.x0,
            new_y0 + rel_y0 * new_h,
            pos.width,
            rel_h * new_h,
        ])


def build_monitor_panes(fig, args, profiler: Optional["RuntimeProfiler"],
                        compact: bool = False) -> List[Pane]:
    """Monitor mode's panes, on a fresh grid in fig. compact: for the
    Combined page's left half: two columns, no clustering pane, and the two
    data-rate panes stacked (half height) right of Cell Status / Active Users."""
    # The top row is the tallest: on the left it stacks Cell Status over Active Users.
    if compact:
        gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 1.25, 0.95])
    else:
        gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1], height_ratios=[1.5, 1.25, 0.95])
    # fig.suptitle("NR-Scope (monitoring  100MHz T-Mobile 5G SA cell at 2518.95 MHz(n41))", y=.996, fontsize=24)
    # fig.text(0.5, 0.965, "John Sonchack, Haoran Wan, Xuyang Cao, Yuxin Liu, Yaxiong Xie, Carlos Caicedo Bastidas, Ivan Seskar, and Kyle Jamieson", ha="center", va="top", fontsize=11, fontstyle="italic")

    # Logo inset — top-right corner.
    # Adjust the four values in `logo_ax = fig.add_axes([x0, y0, w, h])`:
    color_map = RntiColorMap()

    # Top-left cell holds the Active Users table next to a slim copy of the
    # connected-count plot; gs[1, 0] is reserved for the clustering pane.
    # Above them, the Cell Status pane: its status text, then its SSB plot.
    top_left_gs = gs[0, 0].subgridspec(2, 1, height_ratios=[1, 1.15], hspace=0.55)
    cell_gs = top_left_gs[0].subgridspec(2, 1, height_ratios=[1, 2.4], hspace=0.1)
    users_gs = top_left_gs[1].subgridspec(1, 2, width_ratios=[3, 2])

    # Without the clustering pane, the two quality panes split the middle row.
    # The circles are limited by the row's height, so their columns are
    # narrower than the top row's (less blank space beside them) and the
    # clustering pane gets the rest.
    clustering = ENABLE_CLUSTERING and not compact
    if compact:
        rates_gs = gs[0, 1].subgridspec(2, 1, hspace=0.5)
        ul_rate_cell, dl_rate_cell = rates_gs[0], rates_gs[1]
        ul_quality_cell, dl_quality_cell = gs[1, 0], gs[1, 1]
    else:
        ul_rate_cell, dl_rate_cell = gs[0, 1], gs[0, 2]
    if compact:
        pass
    elif clustering:
        mid_gs = gs[1, :].subgridspec(1, 3, width_ratios=[1.3, 0.85, 0.85])
        clustering_cell = mid_gs[0, 0]
        ul_quality_cell, dl_quality_cell = mid_gs[0, 1], mid_gs[0, 2]
    else:
        mid_gs = gs[1, :].subgridspec(1, 2)
        ul_quality_cell, dl_quality_cell = mid_gs[0, 0], mid_gs[0, 1]

    panes: List[Pane] = [
        CellStatusPane(fig.add_subplot(cell_gs[0]), fig.add_subplot(cell_gs[1]),
                       has_log=bool(args.ssb)),
        ActiveListPane(fig.add_subplot(users_gs[0, 0])),
        CRntiCountPane(fig.add_subplot(users_gs[0, 1])),
        StackedRatePane(fig.add_subplot(ul_rate_cell), color_map=color_map, direction="UL"),
        StackedRatePane(fig.add_subplot(dl_rate_cell), color_map=color_map),
    ]
    if compact:
        panes[3].ax.set_xlabel("")   # the stacked Uplink plot: Downlink's, under it, says it
    if clustering:
        panes.append(ClusteringPane(fig, clustering_cell, train_threshold=N_CLUSTER_SAMPLES,
                                    cluster_defs=args.cluster_defs))
    panes += [
        QualityPolarPane(fig.add_subplot(ul_quality_cell, projection="polar"),
                         direction="UL"),
        QualityPolarPane(fig.add_subplot(dl_quality_cell, projection="polar"),
                         direction="DL"),
        SchedulerPane(fig.add_subplot(gs[2, :]), color_map=color_map,
                      downlink_only=args.downlink_only_mac),
    ]
    if profiler is not None:
        for pane in panes:
            pane.profiler = profiler
    return panes


def _pane_label(pane: Pane) -> str:
    direction = getattr(pane, "direction", None) or ("DL" if getattr(pane, "want_dl", None)
                                                      else "UL" if hasattr(pane, "want_dl") else "")
    return pane.__class__.__name__ + (f".{direction}" if direction else "")


def _draw_artists_profiled(artists: List, panes: List[Pane], profiler: "RuntimeProfiler") -> None:
    """The frame loop's draw_artist pass, timed per pane (by axes)."""
    labels = {pane.ax: _pane_label(pane) for pane in panes if getattr(pane, "ax", None) is not None}
    spent: Dict[str, float] = defaultdict(float)
    drawn: Dict[str, int] = defaultdict(int)
    for art in artists:
        if not art.get_visible():
            continue
        ax = getattr(art, "axes", None)
        if ax is None:
            continue
        started = time.monotonic()
        ax.draw_artist(art)
        label = labels.get(ax, "other")
        spent[label] += time.monotonic() - started
        drawn[label] += 1
    for label, dt in spent.items():
        profiler.sample(f"draw.{label}", dt)
        profiler.count(f"artists.{label}", drawn[label])


def _env_pids(name: str) -> List[int]:
    """Process ids from the environment (set by the runners; space-separated)."""
    return [int(p) for p in os.environ.get(name, "").split() if p.isdigit()]


def _lat_lng(text: str) -> Tuple[float, float]:
    """argparse type for "LAT,LNG"."""
    try:
        lat, lng = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected LAT,LNG, got {text!r}")
    return lat, lng


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", help="DCI CSV (tail-read while it grows)")
    ap.add_argument("rach", help="RACH CSV (tail-read while it grows)")
    ap.add_argument("--ssb", default=None, metavar="CSV",
                    help="NR-Scope's SSB track log (ssb_track.csv; tail-read while it grows): "
                         "the Cell Status pane, and time keeps passing when the cell is "
                         "quiet or off the air")
    ap.add_argument(
        "--cluster-defs",
        default=None,
        help="Optional path to a pre-computed cluster defs file produced "
             "by `python streaming_clustering_5g.py <input> <output>`. If "
             "given, the clustering pane skips its online training phase "
             "and projects new windows onto the saved clusters.",
    )
    ap.add_argument(
        "--cellscout",
        default=None,
        help="cellscout cells.jsonl for Scan mode (one found cell per line; "
             "read from the start, then tail-read while it grows).",
    )
    ap.add_argument(
        "--candidates",
        default=None,
        help="cellscout sdr_candidates.jsonl, for Scan mode's band-scan cursor "
             "(read from the start, then tail-read while it grows).",
    )
    ap.add_argument(
        "--gapi-key-file",
        default=DEFAULT_API_KEY_FILE or VIZ_CONFIG.get("gapi_key_file", ""),
        help="Google API key file for locating cells on Scan mode's map "
             "(default: env CELLSCOUT_GAPI_KEY_FILE or viz.config.json). "
             "Locations are cached in cache/cell_locations.json (or VIZ_CACHE_DIR); "
             "without a key, only cached/bundled locations are shown.",
    )
    ap.add_argument(
        "--cell",
        default=None,
        help="How to name the monitored cell in Monitor mode's label "
             "(\"Single Cell Monitor: CELL\"), e.g. \"T-Mobile n41, 2518.95 MHz\".",
    )
    ap.add_argument(
        "--location",
        type=_lat_lng,
        default=None,
        metavar="LAT,LNG",
        help="Where the scan runs, for Scan mode's label "
             "(\"Cell Scanning from lat: LAT; long: LNG\"). With a negative "
             "latitude, write --location=LAT,LNG.",
    )
    ap.add_argument(
        "--downlink-only-mac",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show only downlink grants (DCI 1_x) in Monitor's MAC Scheduling pane "
             "(default: downlink and uplink).",
    )
    ap.add_argument(
        "--anonymize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start in anonymize mode (the default; --no-anonymize to start "
             "without; also toggled by the Anonymize button): operators shown "
             "as A, B, C, the map blurred with accuracy circles only, no "
             "frequencies in the band scan, and the Cell information page's "
             "MHz, BW and PCI blacked out.",
    )
    args = ap.parse_args()
    ANONYMIZER.on = args.anonymize
    if args.cluster_defs is not None and not ENABLE_CLUSTERING:
        print("--cluster-defs ignored: clustering pane is disabled "
              "(set VIZ_CLUSTERING=1 to enable)", file=sys.stderr)

    def make_pipeline() -> Pipeline:
        dci_tail = CsvTail(args.a, [
            "timestamp", "rnti", "transport_block_size", "dci_format", "mcs_index",
            "modulation", "code_rate",
            "system_frame_index", "slot_index", "time_start", "time_length",
            "frequency_start", "frequency_length",
        ], optional_cols=["prb_bitmap_hex"])
        rach_tail = CsvTail(args.rach, ["timestamp", "rnti"])
        # ssb_track.csv's columns, or monitor_ssb.csv's names for them.
        ssb_tail = (CsvTail(args.ssb, ["timestamp", "sfn", "crc_ok", "snr_dB", "rsrp_dB"],
                            aliases={"sfn": "system_frame_index", "crc_ok": "pbch_crc"})
                    if args.ssb else None)
        return Pipeline(dci_tail, rach_tail, ssb_tail)

    profiler: Optional[RuntimeProfiler] = None
    if os.environ.get("VIZ_PROFILE") == "1":
        profiler = RuntimeProfiler(
            report_every_frames=int(os.environ.get("VIZ_PROFILE_EVERY", "50"))
        )

    web_view_cls = None
    if (os.environ.get("VIZ_HEADLESS") != "1"
            and "qt" in matplotlib.get_backend().lower()):
        web_view_cls = _import_web_view()  # before plt.figure creates the QApplication
        if THEME_NAME == "dark":
            _apply_dark_qt_palette()  # also before plt.figure, so the toolbar gets light icons

    fig = plt.figure(figsize=(16, 12))
    # Monitor mode's state, replaced wholesale when its replay restarts.
    # Under Qt, Monitor is the Combined page's left half: its compact layout.
    qt_window = os.environ.get("VIZ_HEADLESS") != "1" and "qt" in matplotlib.get_backend().lower()
    monitor = {"pipeline": make_pipeline(),
               "panes": build_monitor_panes(fig, args, profiler, compact=qt_window)}

    def update(_frame):
        pipeline, panes = monitor["pipeline"], monitor["panes"]
        tick_started = time.monotonic()
        ctx = pipeline.tick()
        if profiler is not None:
            profiler.sample("pipeline.tick", time.monotonic() - tick_started)
        # print(f"pipeline tick completed at clock time: {time.time():.6f}")
        if ctx is None:
            return []
        if profiler is not None:
            profiler.begin_frame(ctx)
        artists: List = []
        for pane in panes:
            pane_started = time.monotonic()
            artists.extend(pane.update(ctx))
            if profiler is not None:
                profiler.sample(f"pane.{pane.__class__.__name__}.update", time.monotonic() - pane_started)
        if profiler is not None:
            profiler.maybe_report()
        return artists

    if os.environ.get("VIZ_HEADLESS") == "1":
        panes = monitor["panes"]
        out_path = os.environ.get("VIZ_HEADLESS_OUT", "viz_smoke.png")
        n_frames = int(os.environ.get("VIZ_HEADLESS_FRAMES", "20"))
        # Lay out before driving update() so bbox-dependent panes see the
        # finalised geometry on the first frame.
        fig.tight_layout(h_pad=0.9)
        _expand_polars_into_lower_gap(panes)
        fig.canvas.draw()
        for i in range(n_frames):
            update(i)
            time.sleep(REDRAW_INTERVAL_MS / 1000.0)
        # animated=True artists are skipped by the normal draw path used by
        # savefig, so un-animate everything for the snapshot.
        for pane in panes:
            for art in pane.artists():
                art.set_animated(False)
        fig.canvas.draw()
        fig.savefig(out_path, dpi=100)
        print(f"saved {out_path}", file=sys.stderr)
        return 0

    backend = matplotlib.get_backend().lower()
    use_qt_timer = "qt" in backend
    # With Qt, leave a strip at the top for the Monitor/Scan tabs.
    # (On the Combined page, a taller strip: set once the ModeSwitcher exists.)
    strip = {"margin": ModeSwitcher.COMBINED_TOP_MARGIN if use_qt_timer else 0}

    def lay_out_monitor() -> None:
        fig.tight_layout(h_pad=1.6, rect=(0, 0, 1, 1 - strip["margin"]))
        _expand_polars_into_lower_gap(monitor["panes"])

    lay_out_monitor()

    anim = None
    if use_qt_timer:
        try:
            from matplotlib.backends.qt_compat import QtCore  # type: ignore
        except Exception as e:
            print(f"Qt timer setup failed ({e}); falling back to FuncAnimation", file=sys.stderr)
        else:
            # The mode labels without a known Source (see MODE_LABELS).
            monitor_title = (f"Monitoring a cell: {args.cell}" if args.cell
                             else "Monitoring a cell")
            scan_title = ("Scanning for cells from lat: {:.5f}; long: {:.5f}".format(*args.location)
                          if args.location else "Scanning for cells")

            def make_scan_pipeline() -> ScanPipeline:
                return ScanPipeline(
                    JsonlTail(args.cellscout),
                    ScmFeed(args.cellscout, CACHE_DIR, args.gapi_key_file),
                    JsonlTail(args.candidates) if args.candidates else None)

            # The scan pipeline starts now, not when Scan is first opened, so
            # cell lookups run in the background while Monitor is shown.
            modes = ModeSwitcher(fig, web_view_cls,
                                 scan_pipeline_factory=make_scan_pipeline if args.cellscout else None,
                                 mode_titles=(monitor_title, scan_title),
                                 replay_pids=(_env_pids("VIZ_MONITOR_REPLAY_PID"),
                                              _env_pids("VIZ_SCAN_REPLAY_PID")),
                                 scan_outputs=(args.cellscout, args.candidates),
                                 monitor_outputs=(args.a, args.rach, args.ssb))
            blit_bg = {"region": None}

            def refresh_background(_event=None):
                blit_bg["region"] = fig.canvas.copy_from_bbox(fig.bbox)

            def restart_monitor() -> None:
                """Monitor's replay restarted: rebuild its panes from scratch
                on fresh inputs."""
                monitor["pipeline"].close()
                fig.clear()
                monitor["pipeline"] = make_pipeline()
                monitor["panes"] = build_monitor_panes(fig, args, profiler, compact=modes.combined)
                lay_out_monitor()
                blit_bg["region"] = None   # the next frame does a full draw

            def relayout_monitor(compact: bool) -> None:
                """The Combined page turned on or off: Monitor's panes again,
                for the canvas's new size (compact: two columns, no
                clustering). The inputs carry on; the panes start empty."""
                fig.clear()
                monitor["panes"] = build_monitor_panes(fig, args, profiler, compact=compact)
                strip["margin"] = modes.top_margin()
                lay_out_monitor()
                blit_bg["region"] = None

            modes.on_monitor_restart = restart_monitor   # Monitor's Source menu
            modes.on_monitor_relayout = relayout_monitor
            modes.monitor_state = monitor   # its pipeline (the DCI/RACH buttons) and panes
            last_tick = {"at": None}

            def on_timeout():
                tick_started = time.monotonic()
                if profiler is not None and last_tick["at"] is not None:
                    profiler.sample("qt.interval", tick_started - last_tick["at"])
                last_tick["at"] = tick_started
                if monitor["pipeline"].truncated():
                    restart_monitor()
                artists = update(None)
                modes.show_monitor_time(monitor["pipeline"].now)
                modes.tick_scan()
                if not modes.monitor_shown:
                    return  # keep monitor state current, but don't draw it
                redraw = [p for p in monitor["panes"] if getattr(p, "needs_full_draw", False)]
                if redraw:   # (e.g. an axis range changed: its tick labels too)
                    for pane in redraw:
                        pane.needs_full_draw = False
                    blit_bg["region"] = None
                region = blit_bg["region"]
                if region is None:
                    # A full draw leaves out the animated artists: draw them
                    # on in this same frame (below), or that frame would show
                    # the plots empty (a flicker).
                    fig.canvas.draw()
                    refresh_background()
                    region = blit_bg["region"]
                draw_started = time.monotonic()
                fig.canvas.restore_region(region)
                if profiler is None:
                    for art in artists:
                        if not art.get_visible():
                            continue
                        ax = getattr(art, "axes", None)
                        if ax is not None:
                            ax.draw_artist(art)
                else:
                    _draw_artists_profiled(artists, monitor["panes"], profiler)
                fig.canvas.blit(fig.bbox)
                if profiler is not None:
                    done = time.monotonic()
                    profiler.sample("qt.draw", done - draw_started)
                    profiler.sample("qt.tick", done - tick_started)

            fig.canvas.draw()
            refresh_background()
            draw_cid = fig.canvas.mpl_connect("draw_event", refresh_background)
            timer = QtCore.QTimer(fig.canvas)
            timer.setInterval(max(1, REDRAW_INTERVAL_MS))
            if hasattr(QtCore.Qt, "TimerType"):
                timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
            elif hasattr(QtCore.Qt, "PreciseTimer"):
                timer.setTimerType(QtCore.Qt.PreciseTimer)
            timer.timeout.connect(on_timeout)
            timer.start()
            # Keep references alive for the lifetime of the figure.
            fig._qt_timer = timer  # type: ignore[attr-defined]
            fig._qt_draw_cid = draw_cid  # type: ignore[attr-defined]

    if not hasattr(fig, "_qt_timer"):
        anim = FuncAnimation(  # noqa: F841 (kept alive by reference for the GUI)
            fig, update, interval=REDRAW_INTERVAL_MS, blit=True, cache_frame_data=False,
        )

    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
