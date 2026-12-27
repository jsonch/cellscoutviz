#!/usr/bin/env bash
# Run src/viz.py live: Monitor mode follows the NR-Scope run currently
# spooling on a remote host over SSH; Scan mode replays a recorded cellscout
# sweep (or switches to a live cellscout scan loop via the Source menu).
#
# Assumes NR-Scope is already running on REMOTE, writing into the newest
# runs/*_nrscope* directory under RUNS_DIR. Its monitor.csv, monitor_rach.csv
# and monitor_ssb.csv (or ssb_track.csv) are streamed here over ssh: just the
# header plus the rows written from now on, so Monitor starts at the present
# rather than replaying the run's history.
#
# Closing the window (or Ctrl-C) stops everything and removes the temp files.
# Pass --realscm to make Export to ZMS upload to the configured SCM endpoint
# (scm_config/scm.config); without it, Export to ZMS saves the records to a
# file (it asks where).
# Extra arguments go to viz.py. Environment overrides:
#   REMOTE           ssh destination (required, e.g. user@sensor-host)
#   RUNS_DIR         NR-Scope runs directory there (default: ~/cellscout/runs)
#   RUN_DIR          a specific run directory there (default: the newest *_nrscope*)
#   MONITOR_SPEED    replay speed for a trace picked from Monitor's Source menu (default: 1)
#   PYTHON           local interpreter (default: python3)
#   CELLSCOUT_GAPI_KEY_FILE, SCAN_SPEED, SCAN_LOOP_HOLD, SCM_PORT, VIZ_CLUSTERING,
#   VIZ_CLUSTER_TRAIN, VIZ_THEME, VIZ_SCAN_URL: as in run_replay.sh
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

REMOTE=${REMOTE:-${VIZ_LIVE_REMOTE:-}}
if [ -z "$REMOTE" ]; then
    echo "REMOTE (or VIZ_LIVE_REMOTE) must be set, e.g.: REMOTE=user@host ./run_live.sh" >&2
    exit 1
fi
RUNS_DIR=${RUNS_DIR:-'~/cellscout/runs'}   # expanded on the remote side
CELLSCOUT_JSONL=${CELLSCOUT_JSONL:-data/scan/sample_synthetic/cells.jsonl}
CANDIDATES_JSONL=${CANDIDATES_JSONL:-data/scan/sample_synthetic/sdr_candidates.jsonl}

PY=${PYTHON:-python3}
A=a.live.csv
RACH=a_rach.live.csv
SSB=a_ssb.live.csv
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

if [ -z "${RUN_DIR:-}" ]; then
    # Run directories are named <date>_<time>_nrscope.<...>, so the newest sorts last.
    RUN_DIR=$(ssh "$REMOTE" "ls -1d $RUNS_DIR/*_nrscope* 2>/dev/null | sort | tail -n 1")
    if [ -z "$RUN_DIR" ]; then
        echo "no *_nrscope* run directory in $RUNS_DIR on $REMOTE" >&2
        exit 1
    fi
fi
echo "following $REMOTE:$RUN_DIR" >&2

follow() {  # follow REMOTE_FILE LOCAL_FILE [OTHER_REMOTE_FILE]: header, then
    # rows from now on (waiting for the file, or the other, to appear).
    # Through relay_csv.py, which Monitor's Pause button pauses; $! is it.
    ssh "$REMOTE" "f=; while [ -z \"\$f\" ]; do for c in '$1' ${3:+'$3'}; do if [ -f \"\$c\" ]; then f=\$c; break; fi; done; [ -n \"\$f\" ] || sleep 1; done; head -n 1 \"\$f\" && tail -n 0 -F \"\$f\" 2>/dev/null" \
        | "$PY" src/relay_csv.py "$2" &
}

rm -f "$A" "$RACH" "$SSB" "$CELLS" "$CANDS"
follow "$RUN_DIR/monitor.csv" "$A"
FOLLOW_DCI=$!
follow "$RUN_DIR/monitor_rach.csv" "$RACH"
FOLLOW_RACH=$!
follow "$RUN_DIR/monitor_ssb.csv" "$SSB" "$RUN_DIR/ssb_track.csv"   # the Cell Status pane's SSB log (older runs: ssb_track.csv)
export VIZ_MONITOR_FEED_PIDS="$FOLLOW_DCI $FOLLOW_RACH $!"   # what Monitor's Source menu replaces
export VIZ_MONITOR_REPLAY_PID=$VIZ_MONITOR_FEED_PIDS   # what its Pause button pauses
export VIZ_MONITOR_SOURCE=live                  # what it ticks
export VIZ_MONITOR_SPEED=${MONITOR_SPEED:-1}    # for traces picked from it
export VIZ_LIVE_REMOTE=$REMOTE                  # where its live choice looks

"$PY" mock_scm/server.py "$SCM_PORT" 2>/dev/null &
export VIZ_SCAN_URL=${VIZ_SCAN_URL:-http://127.0.0.1:$SCM_PORT/scm.html}
if [ "$REAL_SCM" = 1 ]; then
    export VIZ_SCM_CONFIG=scm_config/scm.config   # Export to ZMS uploads to the real endpoint
    echo "Export to ZMS will upload to the REAL SCM endpoint (scm_config/scm.config)" >&2
fi   # (otherwise, with no VIZ_SCM_CONFIG, Export to ZMS saves the records to a file)
export VIZ_CLUSTERING=${VIZ_CLUSTERING:-1}
export VIZ_CLUSTER_TRAIN=${VIZ_CLUSTER_TRAIN:-50}
"$PY" src/replay_jsonl.py "$CELLSCOUT_JSONL" "$CELLS" "$CANDIDATES_JSONL" "$CANDS" \
    --speed "${SCAN_SPEED:-1}" --loop --loop-hold "${SCAN_LOOP_HOLD:-60}" &
export VIZ_SCAN_REPLAY_PID=$!   # Scan's Pause/Resume button
export VIZ_SCAN_SPEED=${SCAN_SPEED:-1}   # for traces picked from Scan's Source menu
export VIZ_SCAN_LOOP_HOLD=${SCAN_LOOP_HOLD:-60}
export VIZ_SCAN_INPUTS="$CELLSCOUT_JSONL,$CANDIDATES_JSONL"   # the trace Source starts on
"$PY" src/viz.py "$A" "$RACH" --ssb "$SSB" --cellscout "$CELLS" --candidates "$CANDS" "$@"
