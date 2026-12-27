#!/usr/bin/env python3
"""Replay one or more JSONL logs in real time, on a shared clock.

Usage:
    replay_jsonl.py <in.jsonl> <out.jsonl> [<in.jsonl> <out.jsonl> ...] [--speed N] [--loop [--loop-hold S]]

Writes each line of each input to its output at the rate implied by the
line's timestamp. Inputs are merged into one timeline, so feeds recorded
together stay in sync. Each input must already be in timestamp order. Lines
are copied verbatim.

The timestamp is the first field found of: ts_utc (ISO-8601 UTC string like
"2026-07-19T19:03:53Z") or measurement_time_ms (epoch milliseconds).

With --loop, the replay starts over (outputs truncated) --loop-hold seconds
(default a few) after it ends. SIGUSR1 pauses it and SIGUSR2 resumes it (viz.py's Pause/Resume
button sends them), and replay_control.FAST_FORWARD_SIGNAL writes the rest
of the pass at once and pauses at its end (Scan's Fast forward button). See
replay_control.py.
"""

import argparse
import heapq
import json
import sys
from datetime import datetime
from typing import Iterator, TextIO, Tuple

from replay_control import LOOP_HOLD_S, Clock


def row_ts(row: dict) -> float:
    if "ts_utc" in row:
        return datetime.fromisoformat(row["ts_utc"].replace("Z", "+00:00")).timestamp()
    if "measurement_time_ms" in row:
        return float(row["measurement_time_ms"]) / 1000.0
    raise KeyError("no ts_utc or measurement_time_ms field")


def read_rows(path: str) -> Iterator[Tuple[float, str]]:
    with open(path) as fin:
        for line in fin:
            if not line.strip():
                continue
            try:
                ts = row_ts(json.loads(line))
            except (ValueError, KeyError, AttributeError) as e:
                raise SystemExit(f"{path}: bad row ({e}): {line[:80]!r}")
            yield ts, line if line.endswith("\n") else line + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="IN OUT",
                    help="pairs of input and output paths")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback rate multiplier (1.0 = real time, 2.0 = 2x faster)")
    ap.add_argument("--loop", action="store_true",
                    help="start over after the end, indefinitely")
    ap.add_argument("--loop-hold", type=float, default=LOOP_HOLD_S, metavar="S",
                    help="with --loop, wall seconds to hold the end before starting over "
                         "(default: %(default)g)")
    args = ap.parse_args()

    if len(args.paths) % 2:
        ap.error("paths must come in IN OUT pairs")
    if args.speed <= 0:
        ap.error("--speed must be > 0")

    pairs = list(zip(args.paths[0::2], args.paths[1::2]))
    clock = Clock(args.speed)
    clock.install_signals()
    while True:
        replay(pairs, clock)
        clock.end_of_pass()   # (paused here if it was fast-forwarded)
        if not args.loop:
            return 0
        clock.hold(args.loop_hold)
        print("looping", file=sys.stderr)


def replay(pairs, clock: Clock) -> int:
    """One pass over the inputs, from the start (outputs truncated)."""
    outs: list[TextIO] = [open(out, "w", buffering=1) for _, out in pairs]
    try:
        return _replay_into(pairs, outs, clock)
    finally:
        for fout in outs:
            fout.close()


def _replay_into(pairs, outs, clock: Clock) -> int:
    def keyed(i: int, src: str) -> Iterator[Tuple[float, int, int, str]]:
        for n, (ts, line) in enumerate(read_rows(src)):
            yield ts, i, n, line

    # Merge on timestamp; ties keep input order (stream index, then line order).
    merged = heapq.merge(*[keyed(i, src) for i, (src, _) in enumerate(pairs)])

    started = False
    written = [0] * len(pairs)
    for ts, i, _n, line in merged:
        if not started:
            clock.start(ts)
            started = True
        clock.wait_until(ts)
        outs[i].write(line)
        outs[i].flush()
        written[i] += 1

    print("done: " + ", ".join(f"{n} rows -> {out}" for n, (_, out) in zip(written, pairs)),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
