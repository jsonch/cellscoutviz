#!/usr/bin/env python3
"""Follow a remote or local cellscout scan loop into Scan mode's two input files.

Usage:
    follow_scanloop.py [--remote DEST] <session dir> <out cells.jsonl> <out candidates.jsonl>

A scan loop (cellscout's scripts/cmd.sh bg scanloop) runs pass after pass,
each in <session>/pass_NNNN_<timestamp>/, and logs "pass N start: <dir>"
lines to <session>/scan_loop.log. This follows the current pass's files
over ssh into the outputs, and when the log says a new pass started,
empties the outputs and follows the new pass instead. viz.py starts Scan
over when its inputs shrink, so Scan shows one pass at a time, restarting
with the loop.

The pass's files aren't plain logs, so they aren't just tailed:
- cells: cellscout keeps a deduplicated set of the pass's cells and rewrites
  the whole file whenever it finds a cell or a better report of one. It's
  re-read every SNAPSHOT_S, and only rows that are new (or changed) are
  passed on.
- candidates: appended, but through an 8 KB stdio buffer, so rows arrive in
  bursts of a few seconds' worth (sometimes cut mid-line, until the rest
  comes).
Rows of both are written out at their own time (ts_utc) plus DELAY_S, on
this machine's clock: the bursts come out as the steady sweep they were,
and a cell's light comes on as the band-scan cursor reaches it. The offset
between the two clocks is taken from the freshest rows seen, so rows
written before this started (the pass so far) come out at once.

The scan loop runs on --remote (an ssh destination; default VIZ_LIVE_REMOTE),
or on this machine with --remote local (then the same commands run here,
without ssh). Exits (stopping its streams) on SIGTERM, or when the process
that started it exits.
"""

import heapq
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

REMOTE = os.environ.get("VIZ_LIVE_REMOTE", "")
PASS_START = re.compile(r"pass (\d+) start: (\S+)")
COMBINED_CELLS = re.compile(r"combined cells: (\S+)")   # the cells file's name, in each pass dir too
CANDIDATES_GLOB = "sdr_candidates*.jsonl"
SNAPSHOT_S = 2          # how often the cells snapshot is re-read
SNAPSHOT_END = "@@end-of-snapshot@@"
DELAY_S = 15.0          # rows are written this long after their time (> the longest buffer burst)
TS_FIELD = re.compile(r'"ts_utc":\s*"([^"]+)"')


def argv(command: str):
    """Run the shell command where the scan loop is: over ssh, or here."""
    if REMOTE == "local":
        return ["bash", "-c", command]
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", REMOTE, command]


def ssh(command: str, **kwargs) -> subprocess.Popen:
    return subprocess.Popen(argv(command), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            **kwargs)


def row_ts(line: str):
    m = TS_FIELD.search(line)
    try:
        return datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).timestamp() if m else None
    except ValueError:
        return None


class Pass:
    """One pass's two streams, queued into a shared, time-ordered outbox."""

    def __init__(self, follower: "Follower", pass_dir: str, cells_name: str):
        self.follower = follower
        self.gone = False
        d = shlex.quote(pass_dir)
        wait = lambda path: f"while ! ls {path} >/dev/null 2>&1; do sleep 1; done; "
        cands = f"{d}/{CANDIDATES_GLOB}"
        cells = f"{d}/{cells_name}"
        self.procs = [
            ssh(wait(cands) + f"exec tail -n +1 -F {cands} 2>/dev/null",
                stdout=subprocess.PIPE, text=True),
            ssh(wait(cells) + f"while :; do cat {cells} 2>/dev/null; echo {SNAPSHOT_END}; "
                f"sleep {SNAPSHOT_S}; done", stdout=subprocess.PIPE, text=True),
        ]
        threading.Thread(target=self.read_candidates, daemon=True).start()
        threading.Thread(target=self.read_cells, daemon=True).start()

    def read_candidates(self) -> None:
        for line in self.procs[0].stdout:
            if self.gone:
                return
            self.follower.queue(1, line, self)

    def read_cells(self) -> None:
        sent, snapshot = set(), []
        for line in self.procs[1].stdout:
            if self.gone:
                return
            if line.strip() != SNAPSHOT_END:
                snapshot.append(line)
                continue
            for row in snapshot:
                if row.endswith("\n") and row not in sent:   # new, or a better report of a cell
                    sent.add(row)
                    self.follower.queue(0, row, self)
            snapshot = []

    def stop(self) -> None:
        self.gone = True
        for proc in self.procs:
            proc.terminate()
        for proc in self.procs:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


class Follower:
    def __init__(self, outs):
        self.outs = outs                      # (cells, candidates) paths
        self.cells_name = "cells*.jsonl"
        self.current = None                   # the Pass being followed
        self.pass_dir = None
        self.lock = threading.Condition()
        self.outbox = []                      # heap of (row time, seq, which, line)
        self.seq = 0
        self.skew = None                      # min over rows of (arrival - row time)
        self.files = None

    def start_pass(self, pass_dir: str) -> None:
        if pass_dir == self.pass_dir:
            return
        with self.lock:
            if self.current is not None:
                self.current.stop()
            self.outbox = []
            if self.files:
                for f in self.files:
                    f.close()
            self.files = [open(path, "w", buffering=1) for path in self.outs]   # emptied
            self.pass_dir = pass_dir
            self.current = Pass(self, pass_dir, self.cells_name)
            self.lock.notify()
        print(f"follow_scanloop: following {pass_dir}", file=sys.stderr)

    def queue(self, which: int, line: str, source: Pass) -> None:
        now = time.time()
        ts = row_ts(line)
        with self.lock:
            if source is not self.current:
                return
            if ts is None:
                ts = float("-inf")   # write at once
            else:
                self.skew = now - ts if self.skew is None else min(self.skew, now - ts)
            heapq.heappush(self.outbox, (ts, self.seq, which, line))
            self.seq += 1
            self.lock.notify()

    def write_loop(self) -> None:
        """Write queued rows when due (forever; on a daemon thread). A row is
        due DELAY_S after its time, on this clock by the latest skew: rows
        read before fresher ones lowered the skew (the pass so far) are due
        at once, not when they were read."""
        with self.lock:
            while True:
                if not self.outbox:
                    self.lock.wait()
                    continue
                ts, _, which, line = self.outbox[0]
                wait = ts + (self.skew or 0.0) + DELAY_S - time.time()
                if wait > 0:
                    self.lock.wait(timeout=min(wait, 0.2))
                    continue
                heapq.heappop(self.outbox)
                self.files[which].write(line)

    def line(self, text: str) -> None:
        m = COMBINED_CELLS.search(text)
        if m:
            self.cells_name = os.path.basename(m.group(1))
        m = PASS_START.search(text)
        if m:
            self.start_pass(m.group(2))


def die_with_parent() -> None:
    """Get SIGTERM when the parent (viz.py) exits (Linux; elsewhere, skip)."""
    try:
        import ctypes
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


def main() -> int:
    global REMOTE
    args = sys.argv[1:]
    if args[:1] == ["--remote"] and len(args) > 1:
        REMOTE, args = args[1], args[2:]
    if len(args) != 3:
        sys.exit(__doc__.strip().splitlines()[2].strip())
    session, out_cells, out_candidates = args
    follower = Follower((out_cells, out_candidates))
    log_proc = None

    def stop(_signum=None, _frame=None):
        if follower.current is not None:
            follower.current.stop()
        if log_proc is not None:
            log_proc.terminate()
        os._exit(0)   # the reader and writer threads go with it
    signal.signal(signal.SIGTERM, stop)
    die_with_parent()
    if os.getppid() == 1:   # the parent was already gone
        stop()
    threading.Thread(target=follower.write_loop, daemon=True).start()

    log = f"{shlex.quote(session)}/scan_loop.log"
    # The log so far: start on the current pass, not every past one in turn.
    history = subprocess.run(argv(f"cat {log}"), capture_output=True, text=True, timeout=30)
    lines = history.stdout.splitlines()
    current = None
    for text in lines:
        m = COMBINED_CELLS.search(text)
        if m:
            follower.cells_name = os.path.basename(m.group(1))
        m = PASS_START.search(text)
        if m:
            current = m.group(2)
    if current:
        follower.start_pass(current)
    # Then each new line, from just after what was read.
    log_proc = ssh(f"exec tail -n +{len(lines) + 1} -F {log} 2>/dev/null",
                   stdout=subprocess.PIPE, text=True)
    for text in log_proc.stdout:
        follower.line(text)
    stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
