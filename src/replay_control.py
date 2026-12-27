"""Pause/resume and looping for the replay scripts (replay.py, replay_jsonl.py).

A replay writes each row when the Clock says its timestamp is due. SIGUSR1
pauses the clock and SIGUSR2 resumes it (viz.py's Pause/Resume button sends
them): while paused nothing is written, and on resume the replay carries on
from where it stopped instead of catching up on the paused time.
FAST_FORWARD_SIGNAL (viz.py's Fast forward button in Scan) makes the rest of
the current pass due at once, so it's all written straight away, and then
pauses the replay at the end (a replay that's paused or holding its end
fast-forwards too). Resume carries on from there, looping as usual.

With --loop, a finished replay holds for --loop-hold seconds (LOOP_HOLD_S by
default; so its end state stays up for a while) and then starts over, truncating its outputs; viz.py resets
a mode when its input files shrink.

A replay (or relay_csv.py, the live counterpart) exits when the process that
started it (a run script, or viz.py's Source menu) is gone, so one is never
left writing on its own.
"""

import os
import signal
import sys
import time

# Fast forward: unused otherwise, and ignored by default, so a process
# without the handler is unaffected.
FAST_FORWARD_SIGNAL = signal.SIGURG
LOOP_HOLD_S = 5.0   # default wall seconds between the end of a pass and the next (--loop-hold)
POLL_S = 0.05       # longest single sleep, so a pause or resume takes effect quickly


class Clock:
    """Maps row timestamps to wall time at a playback speed, minus any time
    spent paused."""

    def __init__(self, speed: float):
        self.speed = speed
        self._wall_start = time.monotonic()
        self._first_ts = 0.0
        self._paused_at = None   # monotonic time of the pause, while paused
        self._fast_forward = False   # the rest of this pass is due now; then pause
        self._parent = os.getppid()

    def install_signals(self) -> None:
        signal.signal(signal.SIGUSR1, lambda _signum, _frame: self.pause())
        signal.signal(signal.SIGUSR2, lambda _signum, _frame: self.resume())
        signal.signal(FAST_FORWARD_SIGNAL, lambda _signum, _frame: self.fast_forward())

    def fast_forward(self) -> None:
        self._fast_forward = True

    def end_of_pass(self) -> None:
        """A pass is done: if it was fast-forwarded, pause here, at its end."""
        if self._fast_forward:
            self._fast_forward = False
            self.pause()

    def pause(self) -> None:
        if self._paused_at is None:
            self._paused_at = time.monotonic()

    def resume(self) -> None:
        if self._paused_at is not None:
            self._wall_start += time.monotonic() - self._paused_at
            self._paused_at = None

    def start(self, first_ts: float) -> None:
        """Begin a pass: first_ts is due now."""
        self._wall_start = time.monotonic()
        self._first_ts = first_ts
        if self._paused_at is not None:
            self._paused_at = self._wall_start   # paused time before the start doesn't count

    def wait_until(self, ts: float) -> None:
        """Sleep until row timestamp ts is due (staying put while paused)."""
        while True:
            if os.getppid() != self._parent:
                sys.exit("replay: parent process exited")
            if self._fast_forward:
                return
            if self._paused_at is not None:
                time.sleep(POLL_S)
                continue
            delay = self._wall_start + (ts - self._first_ts) / self.speed - time.monotonic()
            if delay <= 0:
                return
            time.sleep(min(delay, POLL_S))

    def hold(self, seconds: float) -> None:
        """Sleep for this many wall seconds, not counting time paused. A fast
        forward meanwhile pauses it (the pass's end is already showing)."""
        self.start(0.0)
        while True:
            if os.getppid() != self._parent:
                sys.exit("replay: parent process exited")
            if self._fast_forward:
                self.end_of_pass()
            if self._paused_at is not None:
                time.sleep(POLL_S)
                continue
            delay = self._wall_start + seconds - time.monotonic()
            if delay <= 0:
                return
            time.sleep(min(delay, POLL_S))
