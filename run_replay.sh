#!/usr/bin/env bash
# Run src/viz.py on recorded inputs (the sample datasets by default; see INPUTS
# below), replayed as if live: the NR-Scope CSVs feed Monitor mode, and the
# cellscout JSONLs (cells and candidates, replayed on one clock) feed Scan mode. viz.py derives the map's located cells from
# the cellscout feed itself (cellscout_scm_exporter.py plus a cached Google
# geolocation lookup; needs the API key file for cells not yet cached).
# The browser pane shows the Cell information page (mock_scm/scm.html, a table
# of every detected cell that viz fills in), served by mock_scm/server.py on
# localhost. Each
# mode's replay loops (starting over a few seconds after it ends), and each
# mode has a Pause/Resume button for its replay. Closing the window (or
# Ctrl-C) stops everything and removes the temp files.
#
# Pass --realscm to make Export to ZMS upload to the configured SCM endpoint
# (scm_config/scm.config); without it, Export to ZMS saves the records to a
# file (it asks where).
# Scan's and Monitor's Source menus auto-discover traces under data/scan/ and
# data/monitor/, plus any live hosts configured in viz.config.json or env vars.
# Pass --location LAT,LNG to name the scan site in the Scan label. Extra
# arguments go to viz.py.
# Environment overrides (also the inputs below, e.g. DCI_CSV=... ./run_replay.sh):
#   PYTHON           interpreter (default: python3)
#   CELLSCOUT_GAPI_KEY_FILE  Google API key file (optional; see viz.config.example.json)
#   MONITOR_SPEED    replay speed for the CSVs (default: 1, real time)
#   SCAN_SPEED       replay speed for the JSONLs (default: 1, real time; ~5 min)
#   SCAN_LOOP_HOLD   seconds Scan holds its end before looping (default: 60)
#   SCM_PORT         localhost port for the Cell information page (default: 8765)
#   VIZ_CLUSTERING   app traffic clustering pane (default here: 1, on)
#   VIZ_CLUSTER_TRAIN  feature windows before clustering fits (default here: 50,
#                    ~60 s into the replay; viz.py's own default is 300)
# plus anything viz.py reads, e.g. VIZ_THEME=dark for a night look, or
# VIZ_SCAN_URL to show a different page than Cell information.
set -euo pipefail
cd "$(dirname "$0")"   # relative paths below are from the repo directory

# --realscm is ours; every other argument goes to viz.py.
REAL_SCM=0
VIZ_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --realscm) REAL_SCM=1 ;;
        *) VIZ_ARGS+=("$arg") ;;
    esac
done
set -- ${VIZ_ARGS[@]+"${VIZ_ARGS[@]}"}
if [ "$REAL_SCM" = 1 ] && [ ! -f scm_config/scm.config ]; then
    echo "--realscm: scm_config/scm.config not found (see scm_config/scm.config.example)" >&2
    exit 1
fi

# --- INPUTS -----------------------------------------------------------------
DCI_CSV=${DCI_CSV:-data/monitor/sample_synthetic/monitor.csv}
RACH_CSV=${RACH_CSV:-data/monitor/sample_synthetic/monitor_rach.csv}
SSB_CSV=${SSB_CSV-data/monitor/sample_synthetic/ssb_track.csv}   # set SSB_CSV= for none
CELLSCOUT_JSONL=${CELLSCOUT_JSONL:-data/scan/sample_synthetic/cells.jsonl}
CANDIDATES_JSONL=${CANDIDATES_JSONL:-data/scan/sample_synthetic/sdr_candidates.jsonl}
MONITOR_CELL=${MONITOR_CELL:-}   # optional name for the cell NR-Scope monitored
# ----------------------------------------------------------------------------

PY=${PYTHON:-python3}
A=a.tmp.csv
RACH=a_rach.tmp.csv
SSB=a_ssb.tmp.csv
CELLS=cellscout.tmp.jsonl
CANDS=candidates.tmp.jsonl
SCM_PORT=${SCM_PORT:-8765}

cleanup() {
    kill $(jobs -p) 2>/dev/null || true
    # Also what viz started (Source's replays and streams, the exporter), in
    # case viz didn't stop them itself: they're in this script's process
    # group, when it has its own (as when run from a terminal).
    if [ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ]; then
        trap '' TERM
        kill -- -$$ 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    rm -f "$A" "$RACH" "$SSB" "$CELLS" "$CANDS"
}
trap cleanup EXIT

rm -f "$A" "$RACH" "$SSB" "$CELLS" "$CANDS"
# The SSB log (Cell Status pane), if the trace has one.
SSB_REPLAY=()
SSB_VIZ=()
if [ -n "$SSB_CSV" ] && [ -f "$SSB_CSV" ]; then
    SSB_REPLAY=(--ssb "$SSB_CSV" "$SSB")
    SSB_VIZ=(--ssb "$SSB")
fi
"$PY" mock_scm/server.py "$SCM_PORT" 2>/dev/null &
export VIZ_SCAN_URL=${VIZ_SCAN_URL:-http://127.0.0.1:$SCM_PORT/scm.html}
if [ "$REAL_SCM" = 1 ]; then
    export VIZ_SCM_CONFIG=scm_config/scm.config   # Export to ZMS uploads to the real endpoint
    echo "Export to ZMS will upload to the REAL SCM endpoint (scm_config/scm.config)" >&2
fi   # (otherwise, with no VIZ_SCM_CONFIG, Export to ZMS saves the records to a file)
export VIZ_CLUSTERING=${VIZ_CLUSTERING:-1}
export VIZ_CLUSTER_TRAIN=${VIZ_CLUSTER_TRAIN:-50}
"$PY" src/replay.py "$DCI_CSV" "$RACH_CSV" "$A" "$RACH" ${SSB_REPLAY[@]+"${SSB_REPLAY[@]}"} \
    --speed "${MONITOR_SPEED:-1}" --loop &
export VIZ_MONITOR_REPLAY_PID=$!   # viz's Pause/Resume buttons signal these
export VIZ_MONITOR_FEED_PIDS=$VIZ_MONITOR_REPLAY_PID   # what Monitor's Source menu replaces
export VIZ_MONITOR_SOURCE=$DCI_CSV                     # what it ticks
export VIZ_MONITOR_INPUTS="$DCI_CSV,$RACH_CSV${SSB_REPLAY[@]+,$SSB_CSV}"   # what Monitor's Jump restarts
export VIZ_MONITOR_SPEED=${MONITOR_SPEED:-1}           # for traces picked from it
"$PY" src/replay_jsonl.py "$CELLSCOUT_JSONL" "$CELLS" "$CANDIDATES_JSONL" "$CANDS" \
    --speed "${SCAN_SPEED:-1}" --loop --loop-hold "${SCAN_LOOP_HOLD:-60}" &
export VIZ_SCAN_REPLAY_PID=$!
export VIZ_SCAN_SPEED=${SCAN_SPEED:-1}   # for traces picked from Scan's Source menu
export VIZ_SCAN_LOOP_HOLD=${SCAN_LOOP_HOLD:-60}
export VIZ_SCAN_INPUTS="$CELLSCOUT_JSONL,$CANDIDATES_JSONL"   # the trace Source starts on
"$PY" src/viz.py "$A" "$RACH" ${SSB_VIZ[@]+"${SSB_VIZ[@]}"} --cellscout "$CELLS" --candidates "$CANDS" \
    ${MONITOR_CELL:+--cell "$MONITOR_CELL"} "$@"
