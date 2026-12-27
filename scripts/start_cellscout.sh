#!/usr/bin/env bash
# Start a cellscout scan loop in the background (its cellscout checkout's
# scripts/cmd.sh bg scanloop): cellscout scans, pass after pass, until
# stopped. Runs on REMOTE over SSH by default, or on this machine with --local.
#
#   scripts/start_cellscout.sh [--local] [run.sh options] [CONFIG]
#
# Environment overrides:
#   REMOTE       ssh destination (required unless --local; or VIZ_LIVE_REMOTE)
#   REMOTE_REPO  the cellscout checkout there (default: ~/cellscout)
#   LOCAL_REPO   this machine's checkout (default: ../cellscout from this repo)
set -euo pipefail

REMOTE=${REMOTE:-${VIZ_LIVE_REMOTE:-}}
REMOTE_REPO=${REMOTE_REPO:-'~/cellscout'}   # expanded on the remote side
LOCAL_REPO=${LOCAL_REPO:-"$(cd "$(dirname "$0")/../.." && pwd)/cellscout"}

LOCAL=0
if [ "${1:-}" = --local ]; then
    LOCAL=1
    shift
fi
if [ "$LOCAL" = 0 ] && [ -z "$REMOTE" ]; then
    echo "REMOTE (or VIZ_LIVE_REMOTE) must be set unless --local is passed" >&2
    exit 1
fi
args=""
for arg in "$@"; do
    args+=" $(printf '%q' "$arg")"
done
start='if sudo -n -l "$PWD/scripts/cmd.sh" >/dev/null 2>&1; then
    exec sudo -n "$PWD/scripts/cmd.sh" bg scanloop'"$args"'
fi
exec ./scripts/cmd.sh bg scanloop'"$args"
if [ "$LOCAL" = 1 ]; then
    cd "$LOCAL_REPO"
    exec bash -c "$start"
fi
exec ssh -t "$REMOTE" "cd $REMOTE_REPO && $start"
