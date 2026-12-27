#!/usr/bin/env python3
"""Relay a live NR-Scope CSV stream to a file, so it can be paused.

Usage:
    ssh ... 'tail -F monitor.csv' | relay_csv.py <out.csv>

Copies the header at once, then each row when its timestamp (the first
column, seconds) is due: at first that's as soon as it arrives, since a live
stream comes in real time. SIGUSR1 pauses it and SIGUSR2 resumes it (viz.py's
Pause/Resume button sends them), like replay.py: while paused, rows wait
unread in the pipe (so ssh, and the tail on the far end, just wait too), and
on resume they're copied at the pace they were written, so the file stays
behind the live run by however long it was paused. Exits at the end of the
stream, or when the process that started it is gone (see replay_control.py).
"""

import sys

from replay_control import Clock


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__.strip().splitlines()[2].strip())
    clock = Clock(1.0)
    clock.install_signals()
    started = False
    with open(sys.argv[1], "w", buffering=1) as out:
        for line in sys.stdin:
            try:
                ts = float(line[:line.index(",")])
            except ValueError:   # the header (or a stray line): copy it at once
                out.write(line)
                continue
            if not started:
                clock.start(ts)
                started = True
            clock.wait_until(ts)
            out.write(line)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, BrokenPipeError):
        sys.exit(0)
