#!/usr/bin/env bash
# Start NR-Scope on a remote host as a background run (its cellscout checkout's
# scripts/cmd.sh bg start).
#
#   scripts/start_nrscope.sh [CONFIG]
#
# Environment overrides:
#   REMOTE       ssh destination (required; or VIZ_LIVE_REMOTE)
#   REMOTE_REPO  the cellscout checkout there (default: ~/cellscout)
set -euo pipefail

REMOTE=${REMOTE:-${VIZ_LIVE_REMOTE:-}}
if [ -z "$REMOTE" ]; then
    echo "REMOTE (or VIZ_LIVE_REMOTE) must be set, e.g.: REMOTE=user@host scripts/start_nrscope.sh" >&2
    exit 1
fi
REMOTE_REPO=${REMOTE_REPO:-'~/cellscout'}   # expanded on the remote side

config=""
if [ $# -gt 0 ]; then
    config=$(printf '%q' "$1")
fi
exec ssh -t "$REMOTE" "cd $REMOTE_REPO && ./scripts/cmd.sh bg start $config"
