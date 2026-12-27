# NR-Scope Visualizer (`nrscopeviz`)

A real-time PyQt5 / Matplotlib visualization frontend for **[NR-Scope](https://github.com/PrincetonUniversity/NR-Scope)** (5G NR over-the-air control-channel telemetry) and **cellscout** (multi-band 5G NR cell scanning).

![NR-Scope Visualizer demo running on synthetic data](docs/demo.gif)

It displays a combined live dashboard with two halves:
- **Cell Monitor (left)**: Real-time single-cell telemetry from NR-Scope's DCI, RACH, and SSB logs — Cell Status (`ON AIR` / `OFF AIR` + SSB CRC & SNR), Active Users, Uplink/Downlink Data Rates, Uplink/Downlink Channel Quality (MCS / code rate), MAC Scheduling (RB/symbol grid), optional streaming application traffic clustering, and raw **Example DCI / Example RACH** inspection panels.
- **Cell Scan (right)**: Multi-band cell discovery from `cellscout` — animated Band Scan frequency dial, detected cell counts, SNR PDF, Operator breakdown, interactive street basemap with geolocated cells, an embedded **Cell Information** table (with expandable MIB/SIB1 records), an **Anonymize** toggle, and **Export to ZMS** (file or HTTP ingest endpoint).

---

## Quick Start (Synthetic Sample Data)

This repository includes a 100% synthetic sample dataset (see [data/README.md](data/README.md)) so you can try out both Monitor and Scan modes immediately without an SDR, live capture, or API keys.

### 1. Install Dependencies

**Python 3.9+** is required.

- **Ubuntu 24.04**:
  ```bash
  ./scripts/install_deps.sh
  ```
- **macOS / Conda / pip**:
  Install the core packages:
  ```bash
  pip install numpy pandas matplotlib scipy scikit-learn requests \
      PyQt5 PyQtWebEngine contextily xyzservices mercantile pycrate
  ```
  *(Note: `scikit-learn`, `scipy`, and `pandas` are only needed if `VIZ_CLUSTERING=1`; `pycrate` is only needed for fallback SIB1 decoding of raw `bcch_undecoded_hex` payloads.)*

### 2. Run the Replay Demo

```bash
./run_replay.sh
```

If you use a specific Python interpreter (such as Anaconda on macOS):
```bash
PYTHON=/opt/anaconda3/bin/python ./run_replay.sh
```

This starts:
1. `src/replay.py` replaying `data/monitor/sample_synthetic/` in real time (looping).
2. `src/replay_jsonl.py` replaying `data/scan/sample_synthetic/` in real time (looping).
3. `mock_scm/server.py` serving the embedded Cell Information page on `http://127.0.0.1:8765/scm.html`.
4. `src/viz.py` displaying the combined dashboard.

Press `Ctrl-C` or close the window to stop all background processes and remove temporary replay files.

### Useful Options & Environment Variables

```bash
# Dark theme
VIZ_THEME=dark ./run_replay.sh

# Speed up replay (e.g., 2x Monitor, 3x Scan)
MONITOR_SPEED=2 SCAN_SPEED=3 ./run_replay.sh

# Start un-anonymized (shows operator names, frequencies, and unblurred map)
./run_replay.sh --no-anonymize

# Show only downlink grants in the MAC Scheduling pane
./run_replay.sh --downlink-only-mac

# Disable the optional clustering pane
VIZ_CLUSTERING=0 ./run_replay.sh
```

---

## Configuration (`viz.config.json`)

For local customization (live sensor hosts, optional header branding, or a Google Geolocation API key), copy the example config to `viz.config.json` (which is gitignored):

```bash
cp viz.config.example.json viz.config.json
```

### Optional Header Branding
By default, no custom logo or lab text is shown in the header. You can enable branding either in `viz.config.json` (`"branding": {"images": [...], "text": "..."}`) or via environment variables:
```bash
VIZ_BRAND_IMAGES="path/to/logo.png" VIZ_BRAND_TEXT="My Lab" ./run_replay.sh
```

### Geolocation & Map Tiles
- **Street basemap**: Fetched on demand from key-free Esri tiles via `contextily` and cached under `cache/tiles/`. To pre-warm the tile cache for offline demos around a coordinate (default radius 2 km):
  ```bash
  python3 src/basemap.py 40.343,-74.655 2
  ```
- **Cell geolocation**: The bundled synthetic dataset includes fictional coordinates in `data/scan/sample_synthetic/cell_locations.json`, so no API key is needed to try it. For real `cellscout` captures, point `CELLSCOUT_GAPI_KEY_FILE` (or `viz.config.json`'s `gapi_key_file`, or `--gapi-key-file`) to a one-line file containing a Google Geolocation API key. Lookups are cached in `cache/cell_locations.json`.

### Exporting SCM Records ("Export to ZMS")
- **Default (no config)**: Clicking **Export to ZMS** in Scan mode saves the selected cells' SCM records to a local JSONL file (`scm_records_<date>_<time>.jsonl`).
- **HTTP ingest endpoint**: Copy `scm_config/scm.config.example` to `scm_config/scm.config` with your endpoint URL and dedup window, then run with `--realscm`:
  ```bash
  ./run_replay.sh --realscm
  ```
  You can also run the exporter standalone:
  ```bash
  python3 src/cellscout_scm_exporter.py cells.jsonl --upload --config scm_config/scm.config -v
  ```

---

## Live Operation with NR-Scope & `cellscout`

To follow a live NR-Scope run streaming over SSH from a sensor host:

```bash
REMOTE=user@sensor-host ./run_live.sh
```

You can also configure one or more remote or local `cellscout` hosts in `viz.config.json` under `"live_hosts"` (or via `VIZ_LIVE_REMOTE` / `VIZ_LIVE_REPO` / `VIZ_LOCAL_REPO`) so they appear in Monitor's and Scan's **Source** menus. Helper scripts `scripts/start_nrscope.sh` and `scripts/start_cellscout.sh` can start background runs on a configured host.

---

## Running `src/viz.py` Directly

```bash
python3 src/viz.py <monitor.csv> <monitor_rach.csv> \
    [--ssb <ssb_track.csv>] \
    [--cellscout <cells.jsonl>] \
    [--candidates <sdr_candidates.jsonl>] \
    [--no-anonymize] [--downlink-only-mac]
```

Run `python3 src/viz.py --help` for the full list of CLI flags, and see [docs/input_formats.md](docs/input_formats.md) for detailed descriptions of all CSV and JSONL input formats.

---

## Repository Layout

```text
├── run_replay.sh                 # Run combined dashboard on recorded/synthetic traces
├── run_live.sh                   # Run combined dashboard following live SSH NR-Scope stream
├── viz.config.example.json       # Template for optional local config (viz.config.json)
├── scm_config/
│   └── scm.config.example        # Template for optional SCM/ZMS HTTP upload config
├── data/
│   ├── README.md                 # Documentation of synthetic sample datasets
│   ├── monitor/sample_synthetic/ # Synthetic NR-Scope DCI, RACH, and SSB logs
│   └── scan/sample_synthetic/    # Synthetic cellscout sweep + bundled locations
├── docs/
│   └── input_formats.md          # NR-Scope CSV and cellscout JSONL format reference
├── mock_scm/                     # Local HTTP server & HTML table for Cell Information pane
├── scripts/
│   ├── generate_synthetic_data.py# Deterministic generator for data/*/sample_synthetic/
│   ├── install_deps.sh           # Ubuntu 24.04 dependency installer
│   ├── start_cellscout.sh        # Start a remote/local cellscout scan loop
│   └── start_nrscope.sh          # Start a remote NR-Scope background run
└── src/
    ├── viz.py                    # Main PyQt5 + Matplotlib visualization application
    ├── basemap.py                # Esri tile fetcher & disk cache for Scan map
    ├── scm_feed.py               # Live exporter + cached cell geolocation feed
    ├── cellscout_scm_exporter.py # Converts cellscout cells.jsonl -> SCM records
    ├── replay.py                 # Real-time NR-Scope CSV replayer
    ├── replay_jsonl.py           # Real-time cellscout JSONL replayer
    ├── replay_control.py         # Pause/resume/fast-forward signal clock
    ├── relay_csv.py              # Pausable CSV stream relay for live Monitor mode
    ├── follow_scanloop.py        # Multi-pass cellscout scanloop follower
    └── *clustering_5g.py         # Optional streaming UE traffic clustering
```
