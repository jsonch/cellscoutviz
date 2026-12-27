"""SCM records with cell locations, for viz.py's Scan mode.

ScmFeed turns a cellscout cells.jsonl into SCM records (one per decoded SIB1)
with lat/lng attached where known:

- cellscout_scm_exporter.py runs unmodified in its own process
  (`--live --from-start`, no `--geolocate`) and its stdout is read on a
  background thread. Its record database is a throwaway temp file.
- Locations come from a persistent cache (CellLocator) keyed by
  (MCC, MNC, NCI). Only cells the cache doesn't know are looked up with the
  Google Geolocation API, one at a time on a background thread, so the UI
  never waits on the network. A "not found" answer is cached too and asked
  again after a day; network errors and quota errors aren't cached.

All cache reads and writes happen on the caller's thread (poll()); the
worker thread only makes HTTP requests.
"""

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

EXPORTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cellscout_scm_exporter.py")
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_API_KEY_FILE = os.environ.get("CELLSCOUT_GAPI_KEY_FILE", "")
GEOLOCATE_URL = "https://www.googleapis.com/geolocation/v1/geolocate"
NOT_FOUND_RETRY_S = 24 * 3600

CellId = Tuple[int, int, int]   # (mcc, mnc, nci)
Location = Dict[str, Optional[float]]   # {"lat", "lng", "accuracy"}


class ExporterProcess:
    """cellscout_scm_exporter.py following a cellscout file; poll() returns
    the SCM records it has printed since the last call."""

    def __init__(self, cellscout_path: str):
        cmd = [sys.executable, EXPORTER, cellscout_path, "--live", "--from-start"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
        self._lines: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        atexit.register(self.close)

    def _read(self) -> None:
        for line in self.proc.stdout:
            self._lines.put(line)

    def poll(self) -> List[dict]:
        out = []
        while True:
            try:
                line = self._lines.get_nowait()
            except queue.Empty:
                return out
            try:
                out.append(json.loads(line))
            except ValueError:
                continue

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class CellLocator:
    """Persistent cell-location cache in front of the Google Geolocation API.

    locate(cell) answers from the cache, or queues a lookup and returns
    PENDING; poll() returns lookups that finished since the last call. The
    cache file is JSON: {"cells": {"mcc-mnc-nci": {"lat", "lng", "accuracy",
    "checked_at"}}}, with lat/lng null for cells Google didn't find."""

    PENDING = "pending"
    _NOT_FOUND = "not found"

    def __init__(self, cache_path: str, api_key: Optional[str],
                 bundled_paths: Optional[List[str]] = None):
        self.cache_path = cache_path
        self.api_key = api_key
        self.cells: Dict[str, dict] = {}
        self._bundled: Dict[str, dict] = {}
        for bp in (bundled_paths or ()):
            try:
                with open(bp) as f:
                    self._bundled.update(json.load(f).get("cells", {}))
            except (OSError, ValueError):
                pass
        try:
            with open(cache_path) as f:
                self.cells = json.load(f).get("cells", {})
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            print(f"cell locations: ignoring unreadable cache {cache_path} ({e})", file=sys.stderr)
        self._pending: set = set()
        self._requests: "queue.Queue[CellId]" = queue.Queue()
        self._results: "queue.Queue[Tuple[CellId, object]]" = queue.Queue()
        if api_key:
            threading.Thread(target=self._work, daemon=True).start()

    @staticmethod
    def _key(cell: CellId) -> str:
        return "-".join(str(v) for v in cell)

    def locate(self, cell: CellId):
        """A Location, None (unknown, or no API key), or PENDING."""
        key = self._key(cell)
        entry = self.cells.get(key)
        if entry is not None and entry["lat"] is not None:
            return {k: entry[k] for k in ("lat", "lng", "accuracy")}
        bundled = self._bundled.get(key)
        if bundled is not None and bundled.get("lat") is not None:
            return {k: bundled[k] for k in ("lat", "lng", "accuracy")}
        if not self.api_key:
            return None
        if entry is not None and time.time() - entry["checked_at"] < NOT_FOUND_RETRY_S:
            return None   # Google recently said it doesn't know this cell
        if cell not in self._pending:
            self._pending.add(cell)
            self._requests.put(cell)
        return self.PENDING

    def poll(self) -> List[Tuple[CellId, Optional[Location]]]:
        """Lookups that finished since the last call, as (cell, location or None)."""
        done = []
        changed = False
        while True:
            try:
                cell, result = self._results.get_nowait()
            except queue.Empty:
                break
            self._pending.discard(cell)
            loc = None
            if isinstance(result, dict):
                loc = result
                self.cells[self._key(cell)] = {**result, "checked_at": time.time()}
                changed = True
            elif result == self._NOT_FOUND:
                self.cells[self._key(cell)] = {"lat": None, "lng": None, "accuracy": None,
                                               "checked_at": time.time()}
                changed = True
            done.append((cell, loc))
        if changed:
            self._save()
        return done

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"cells": self.cells}, f, indent=1, sort_keys=True)
        os.replace(tmp, self.cache_path)

    def _work(self) -> None:
        while True:
            cell = self._requests.get()
            self._results.put((cell, self._geolocate(cell)))

    def _geolocate(self, cell: CellId):
        """One Google Geolocation API request for an NR cell: a Location,
        _NOT_FOUND, or None for errors worth retrying. The key is never logged."""
        mcc, mnc, nci = cell
        body = json.dumps({
            "considerIp": False,
            "radioType": "nr",
            "cellTowers": [{"newRadioCellId": nci, "mobileCountryCode": mcc,
                            "mobileNetworkCode": mnc}],
        }).encode()
        req = urllib.request.Request(f"{GEOLOCATE_URL}?key={self.api_key}", data=body,
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return self._NOT_FOUND
            print(f"cell locations: Google returned HTTP {e.code} for nci={nci}", file=sys.stderr)
            return None
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            print(f"cell locations: lookup failed for nci={nci} ({e})", file=sys.stderr)
            return None
        loc = data.get("location", {})
        if loc.get("lat") is None or loc.get("lng") is None:
            return self._NOT_FOUND
        return {"lat": loc["lat"], "lng": loc["lng"], "accuracy": data.get("accuracy")}


class ScmFeed:
    """SCM records for a cellscout file, with lat/lng/accuracy added where
    the location is known. poll() returns records as soon as their location
    is settled: at once from the cache, or when a Google lookup finishes."""

    def __init__(self, cellscout_path: str, cache_dir: str,
                 api_key_file: str = DEFAULT_API_KEY_FILE):
        api_key = None
        if api_key_file:
            try:
                with open(os.path.expanduser(api_key_file)) as f:
                    api_key = f.read().strip() or None
            except OSError:
                pass
        if api_key is None:
            msg = f"at {api_key_file}" if api_key_file else "configured"
            print(f"cell locations: no Google API key {msg}; "
                  f"only cached/bundled locations will be shown", file=sys.stderr)
        bundled_paths: List[str] = []
        scan_root = os.path.join(REPO_DIR, "data", "scan")
        if os.path.isdir(scan_root):
            for name in sorted(os.listdir(scan_root)):
                p = os.path.join(scan_root, name, "cell_locations.json")
                if os.path.isfile(p):
                    bundled_paths.append(p)
        self.locator = CellLocator(os.path.join(cache_dir, "cell_locations.json"), api_key,
                                   bundled_paths=bundled_paths)
        self.exporter = ExporterProcess(cellscout_path)
        self._waiting: Dict[CellId, List[dict]] = {}   # records awaiting a lookup

    def poll(self) -> List[dict]:
        out = []
        for rec in self.exporter.poll():
            cell = (rec.get("mcc"), rec.get("mnc"), rec.get("nci"))
            loc = None if None in cell else self.locator.locate(cell)
            if loc == CellLocator.PENDING:
                self._waiting.setdefault(cell, []).append(rec)
            else:
                out.append({**rec, **loc} if loc else rec)
        for cell, loc in self.locator.poll():
            for rec in self._waiting.pop(cell, []):
                out.append({**rec, **loc} if loc else rec)
        return out
