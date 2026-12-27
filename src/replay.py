#!/usr/bin/env python3
"""Replay NR-Scope CSV logs in real time.

Usage:
    replay.py <a.csv> <a_rach.csv> <a.tmp.csv> <a_rach.tmp.csv> [--ssb <ssb_track.csv> <out.csv>]
              [--speed N] [--start PCT] [--loop [--loop-hold S]]

Reads the input CSVs and writes rows to the output CSVs at the rate
implied by the first column (seconds, float). The streams share a
timeline, so they are merged and emitted in timestamp order. --ssb adds
NR-Scope's SSB track log (ssb_track.csv) as a third stream.

With --start, the first pass starts PCT percent of the way through the DCI
log's time span (found by binary search, so it's instant on a big file),
and at the same time in the other logs; a looped pass starts from the
beginning again. With --loop, the replay starts over (outputs truncated) --loop-hold seconds
(default a few) after it ends. SIGUSR1 pauses it and SIGUSR2 resumes it (viz.py's Pause/Resume
button sends them). See replay_control.py.
"""

import argparse
import heapq
import os
import sys
from typing import List, Optional, TextIO, Tuple

from replay_control import LOOP_HOLD_S, Clock


def open_stream(path: str, out_path: str) -> Tuple[TextIO, TextIO]:
    fin = open(path, "r")
    header = fin.readline()
    if not header:
        raise SystemExit(f"{path}: empty file (no header)")
    fout = open(out_path, "w", buffering=1)  # line-buffered
    fout.write(header)
    fout.flush()
    return fin, fout


def time_span(fin: TextIO, path: str) -> Optional[Tuple[float, float]]:
    """The first and last row times of a file (fin just past its header,
    and left there)."""
    start = fin.tell()
    first = read_row(fin)
    if first is None:
        fin.seek(start)
        return None
    size = os.path.getsize(path)
    fin.seek(max(start, size - 65536))
    if fin.tell() > start:
        fin.readline()
    last = first
    while True:
        row = read_row(fin)
        if row is None:
            break
        last = row
    fin.seek(start)
    return first[0], last[0]


def seek_time(fin: TextIO, path: str, ts: float) -> None:
    """Move fin (just past the header) to the first row at or after ts, by a
    binary search over byte offsets (rows are in time order)."""
    start, size = fin.tell(), os.path.getsize(path)
    lo, hi = start, size     # the first row at or after ts begins in [lo, hi]
    while hi - lo > 4096:
        mid = (lo + hi) // 2
        fin.seek(mid)
        fin.readline()        # skip to the next row's start
        row = read_row(fin)
        if row is None or row[0] >= ts:
            hi = mid
        else:
            lo = mid
    fin.seek(lo)
    if lo > start:
        fin.seek(lo - 1)
        if fin.read(1) != "\n":
            fin.readline()
    while True:
        pos = fin.tell()
        row = read_row(fin)
        if row is None or row[0] >= ts:
            fin.seek(pos)
            return


def read_row(fin: TextIO) -> Optional[Tuple[float, str]]:
    """Return (timestamp, raw_line) for the next row, or None at EOF."""
    while True:
        line = fin.readline()
        if not line:
            return None
        if line.strip() == "":
            continue
        comma = line.find(",")
        if comma < 0:
            raise SystemExit(f"malformed row (no comma): {line!r}")
        try:
            ts = float(line[:comma])
        except ValueError:
            raise SystemExit(f"malformed timestamp: {line[:comma]!r}")
        return ts, line


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a_in")
    ap.add_argument("rach_in")
    ap.add_argument("a_out")
    ap.add_argument("rach_out")
    ap.add_argument("--ssb", nargs=2, metavar=("IN", "OUT"),
                    help="also replay this SSB track log (ssb_track.csv) into OUT")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback rate multiplier (1.0 = real time, 2.0 = 2x faster)")
    ap.add_argument("--start", type=float, default=0.0, metavar="PCT",
                    help="start the first pass this percent of the way through the trace's time (0-100)")
    ap.add_argument("--loop", action="store_true",
                    help="start over after the end, indefinitely")
    ap.add_argument("--loop-hold", type=float, default=LOOP_HOLD_S, metavar="S",
                    help="with --loop, wall seconds to hold the end before starting over "
                         "(default: %(default)g)")
    args = ap.parse_args()

    if args.speed <= 0:
        ap.error("--speed must be > 0")
    if not 0 <= args.start < 100:
        ap.error("--start must be in [0, 100)")
    clock = Clock(args.speed)
    clock.install_signals()
    start = args.start / 100
    while True:
        replay(args, clock, start)
        start = 0.0   # later passes play it all
        if not args.loop:
            return 0
        clock.hold(args.loop_hold)
        print("looping", file=sys.stderr)


def replay(args, clock: Clock, start: float = 0.0) -> int:
    """One pass over the inputs (outputs truncated), from start (a fraction
    of the way through the DCI log's time span; every log from that time)."""
    paths = [(args.a_in, args.a_out), (args.rach_in, args.rach_out)]
    if args.ssb:
        paths.append(tuple(args.ssb))
    streams = [open_stream(path, out) for path, out in paths]
    span = time_span(streams[0][0], args.a_in) if start > 0 else None
    if span is not None:
        t = span[0] + start * (span[1] - span[0])
        for (path, _out), (fin, _fout) in zip(paths, streams):
            seek_time(fin, path, t)
    try:
        return _replay_streams(clock, streams)
    finally:
        for fin, fout in streams:
            fin.close()
            fout.close()


STREAM_NAMES = ("DCI", "RACH", "SSB")


def _replay_streams(clock: Clock, streams: List[Tuple[TextIO, TextIO]]) -> int:
    """Write the streams' rows, merged in timestamp order (ties: the
    earlier stream first), each when the clock says it's due."""
    heap = []   # (ts, stream index, line)
    for i, (fin, _fout) in enumerate(streams):
        row = read_row(fin)
        if row is not None:
            heap.append((row[0], i, row[1]))
    if not heap:
        print("the inputs are empty after their headers", file=sys.stderr)
        return 0
    heapq.heapify(heap)
    clock.start(heap[0][0])

    written = [0] * len(streams)
    while heap:
        ts, i, line = heap[0]
        clock.wait_until(ts)
        fin, fout = streams[i]
        fout.write(line)
        fout.flush()
        written[i] += 1
        row = read_row(fin)
        if row is None:
            heapq.heappop(heap)
        else:
            heapq.heapreplace(heap, (row[0], i, row[1]))

    print("done: " + ", ".join(f"{n} {name} rows" for n, name in zip(written, STREAM_NAMES)),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
