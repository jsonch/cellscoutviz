#!/usr/bin/env python3
# Export cellscout `cells.jsonl` output as SCM (spectrum consumption modeling)
# records — one JSON record per NR cell with a decoded SIB1 — and optionally
# upload them to an SCM ingest endpoint.
#
# cellscout writes one flat JSON record per line, one found cell per line, for
# both LTE and NR ("rat" field). NR lines with sib1_ok=true carry the complete
# srsRAN ASN.1 SIB1 dump as an embedded JSON *string* in `sib1_json`. Only
# those lines produce output; LTE lines and NR lines without a SIB1 are
# skipped silently.
#
# Fallback: srsRAN's ASN.1 library can't parse some newer SIB1s (e.g. Verizon
# n77). cellscout then leaves sib1_ok=false but keeps the raw payloads, which
# passed the PDSCH CRC, in `bcch_undecoded_hex`. If pycrate is installed
# (`pip install pycrate`), those payloads are decoded here and exported like
# any other SIB1. Without pycrate they're skipped (noted with -v).
#
# Every record is printed. With --upload, each one is also POSTed to the SCM
# ingest endpoint named in a config file (see "upload" below), subject to a
# per-endpoint dedup window. The upload history is kept in cache/ next to this
# script, so the script and its state can be moved together.
#
# Usage (see --help):
#   cellscout_scm_exporter.py [FILE] [--live [--from-start]] [--geolocate] [-v]
#                             [--upload [--config PATH] [-d N] [--db PATH]]
#   cellscout_scm_exporter.py --dump [--config PATH] [--db PATH]
#     FILE                cellscout cells JSONL file (default: cells.jsonl)
#     --cellscout-time    set measurement_time_ms from cellscout's ts_utc (when the
#                         cell was seen) instead of the time it's exported
#     --live              follow new records as they are appended (like `tail -f`);
#                         waits for FILE to appear
#     --from-start        with --live, first process what's already in FILE
#     --geolocate         add lat/lng via the Google Geolocation API (networked)
#     --api-key-file      file holding the Google API key (or CELLSCOUT_GAPI_KEY_FILE)
#     --upload            also POST each record to the endpoint in the config file
#                         (implies --geolocate)
#     --config PATH       upload config, JSON: {"url": ..., "dedup_minutes": N,
#                         "extra_fields": [...]} (see load_config())
#                         (default: ../scm_config/scm.config from this script)
#     -d/--dedup-window N with --upload, only upload a cell if its last upload to
#                         this endpoint is at least N minutes older than the new
#                         observation (default: the config's dedup_minutes, else 15)
#     --db PATH           upload database (default: cache/scm_upload_db.json
#                         next to this script)
#     --dump              print the records last uploaded (to the --config
#                         endpoint if given, else to every endpoint) and exit
#     -v/--verbose        diagnostics on stderr (default: silent except for upload
#                         failures; stdout is only ever SCM records, one JSON per line)

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

import requests

DEFAULT_FILE = "cells.jsonl"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Upload config, in the scm_config directory beside this script's directory.
# It holds the endpoint URL, which may be private: keep it out of version control.
DEFAULT_CONFIG = os.path.join(os.path.dirname(SCRIPT_DIR), "scm_config", "scm.config")
DEFAULT_DB = os.path.join(os.path.dirname(SCRIPT_DIR), "cache", "scm_upload_db.json")
DEFAULT_DEDUP_MINUTES = 15
UPLOAD_TIMEOUT_S = 10

# Geolocation (opt-in via --geolocate or --upload). The API key is read from a
# file kept outside the repository so it is never committed; main() loads it
# only when geolocation is on. Pass --api-key-file or set CELLSCOUT_GAPI_KEY_FILE.
DEFAULT_API_KEY_FILE = ""
GEOLOCATE_URL = "https://www.googleapis.com/geolocation/v1/geolocate"
_GEO_API_KEY = None   # set by main() when geolocation is on
_UPLOADER = None      # Uploader, set by main() with --upload
_CELLSCOUT_TIME = False   # --cellscout-time: measurement time from ts_utc, not export time
_VERBOSE = False


def log(msg):
    """Diagnostics go to stderr and only with --verbose; stdout carries nothing
    but SCM records."""
    if _VERBOSE:
        print(msg, file=sys.stderr)


def warn(msg):
    """Problems the user should see even without --verbose (upload failures)."""
    print(msg, file=sys.stderr)


# --- record handler ---------------------------------------------------------
# This is the single extension point: to change what's emitted, edit here.
def process_record(rec):
    """Handle one cellscout line (already parsed). Emits one SCM record for an
    NR cell with a parseable SIB1 (and uploads it, with --upload); returns
    True if a record was emitted."""
    if rec.get("rat") != "NR":
        return False
    if rec.get("sib1_ok") and rec.get("sib1_json"):
        sib1 = parse_sib1_json(rec["sib1_json"])
        if sib1 is None:
            log(f"warning: unparseable sib1_json (pci={rec.get('pci')}, "
                f"ts={rec.get('ts_utc')}); skipped")
            return False
    elif rec.get("bcch_undecoded_hex"):
        sib1 = sib1_from_undecoded_hex(rec["bcch_undecoded_hex"])
        if sib1 is None:
            return False
        log(f"note: SIB1 for pci={rec.get('pci')} decoded from bcch_undecoded_hex (pycrate)")
    else:
        return False
    row = scm_record(rec, sib1)
    if _GEO_API_KEY:  # only when geolocation is on
        loc = geolocate(row["mcc"], row["mnc"], row["nci"], _GEO_API_KEY)
        if loc:
            row.update(loc)
    print(json.dumps(row), flush=True)
    if _UPLOADER:
        _UPLOADER.offer(row)
    return True


# --- upload to the SCM ingest endpoint (opt-in via --upload) ---------------
# The endpoint takes one record per POST, a JSON object with the fields in
# UPLOAD_FIELDS. A record is uploaded only if it has a
# location and no null fields, and if it passes the dedup window: a cell is
# re-uploaded to an endpoint only once its new measurement is at least the
# window after the one last uploaded there, comparing measurement_time_ms
# (the export time, or with --cellscout-time when cellscout saw the cell). The
# upload database records each upload only after the endpoint
# accepts it, so a failed upload is retried the next time the cell is seen.
# The window itself isn't stored, so each run can use its own.

# Fields sent to the endpoint, in the order it documents. The printed records
# also carry runid and snr_db, which are sent only if a config lists them in
# "extra_fields".
UPLOAD_FIELDS = (
    "sensor_id", "measurement_time_ms", "mcc", "mnc", "tac", "nci", "gnb_id",
    "sector_id", "pci", "center_freq_hz", "band", "duplex", "nprb", "scs_khz",
    "bandwidth_mhz", "ss_pbch_block_power_dbm", "lat", "lng", "accuracy",
)

# Where scm_record() gets each upload field, for the reasons a record isn't
# uploaded. Keep in step with scm_record().
_PLMN_INFO = "SIB1 cellAccessRelatedInfo.plmn-IdentityList[0]"
_FREQ_INFO_DL = "SIB1 servingCellConfigCommon.downlinkConfigCommon.frequencyInfoDL"
FIELD_SOURCES = {
    "sensor_id": "cellscout record (site/host/sdr)",
    "measurement_time_ms": "export time (cellscout ts_utc with --cellscout-time)",
    "mcc": f"{_PLMN_INFO}.plmn-IdentityList[0].mcc",
    "mnc": f"{_PLMN_INFO}.plmn-IdentityList[0].mnc",
    "tac": f"{_PLMN_INFO}.trackingAreaCode",
    "nci": f"{_PLMN_INFO}.cellIdentity",
    "gnb_id": f"the NCI's upper bits, {_PLMN_INFO}.cellIdentity",
    "sector_id": f"the NCI's lower bits, {_PLMN_INFO}.cellIdentity",
    "pci": "cellscout record (cell search, PSS/SSS)",
    "center_freq_hz": "cellscout record (SSB frequency)",
    "band": f"{_FREQ_INFO_DL}.frequencyBandList[0].freqBandIndicatorNR",
    "duplex": f"the band, {_FREQ_INFO_DL}.frequencyBandList[0].freqBandIndicatorNR",
    "nprb": f"{_FREQ_INFO_DL}.scs-SpecificCarrierList[0].carrierBandwidth",
    "scs_khz": f"{_FREQ_INFO_DL}.scs-SpecificCarrierList[0].subcarrierSpacing",
    "bandwidth_mhz": f"nprb and scs_khz, {_FREQ_INFO_DL}.scs-SpecificCarrierList[0]",
    "ss_pbch_block_power_dbm": "SIB1 servingCellConfigCommon.ss-PBCH-BlockPower",
    "lat": "a Google Geolocation API lookup of the MCC, MNC and NCI",
    "lng": "a Google Geolocation API lookup of the MCC, MNC and NCI",
    "accuracy": "a Google Geolocation API lookup of the MCC, MNC and NCI",
}


def load_config(path):
    """Read an upload config, a JSON object:
        {"url": ..., "dedup_minutes": N, "extra_fields": ["snr_db", ...]}
    dedup_minutes and extra_fields are optional. extra_fields names record
    fields to send beyond UPLOAD_FIELDS, for endpoints that accept them.
    Raises OSError, or ValueError naming the problem."""
    with open(path) as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("url"), str) or not cfg["url"]:
        raise ValueError('expected a JSON object with a "url" string')
    d = cfg.get("dedup_minutes")
    if d is not None and (isinstance(d, bool) or not isinstance(d, (int, float)) or d < 0):
        raise ValueError('"dedup_minutes" must be a number >= 0')
    extra = cfg.get("extra_fields", [])
    if not isinstance(extra, list) or not all(isinstance(k, str) for k in extra):
        raise ValueError('"extra_fields" must be a list of field names')
    return cfg


def post_scm_record(url, record, timeout=UPLOAD_TIMEOUT_S):
    """POST one SCM record (a dict) to the ingest endpoint. Returns the response; raises requests.RequestException
    if there's none (connection refused, timeout, ...)."""
    payload = json.dumps(record)
    headers = {"Content-Type": "application/json"}
    return requests.request("POST", url, headers=headers, data=payload, timeout=timeout)


# ss-PBCH-BlockPower of -60 dBm (the bottom of its range, the ASN.1 value 0)
# is what some cells broadcast as a placeholder rather than a real power. The
# printed record keeps it as is, but it isn't uploaded: the record counts as
# incomplete, like one with a null field.
SS_PBCH_POWER_PLACEHOLDER_DBM = -60


def not_uploadable(row):
    """Why row can't be uploaded (a short reason), or None if it can."""
    if not has_location(row):
        return f"no location (from {FIELD_SOURCES['lat']})"
    nulls = [k for k in UPLOAD_FIELDS if row.get(k) is None]
    if nulls:
        return "null " + ", ".join(f"{k} (from {FIELD_SOURCES[k]})" for k in nulls)
    if row.get("ss_pbch_block_power_dbm") == SS_PBCH_POWER_PLACEHOLDER_DBM:
        return ("placeholder ss_pbch_block_power_dbm -60 (from "
                f"{FIELD_SOURCES['ss_pbch_block_power_dbm']})")
    return None


def upload_payload(row, extra_fields=()):
    """The record as uploaded: UPLOAD_FIELDS in order, then any extra_fields
    the record has."""
    payload = {k: row[k] for k in UPLOAD_FIELDS}
    payload.update((k, row[k]) for k in extra_fields if k in row and k not in payload)
    return payload


def has_location(row):
    return row.get("lat") is not None and row.get("lng") is not None


def describe(row):
    return f"nci={row.get('nci')} pci={row.get('pci')} ({row.get('sensor_id')})"


def endpoint_id(url):
    """Stable short id for an endpoint URL: the database is keyed by this
    rather than the URL, so it never holds the (private) URL itself."""
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def cell_key(row):
    """Identity of a cell as seen from one sensor. NCI alone would do, but pci
    and frequency keep the key usable if the NCI failed to decode."""
    return "|".join(str(row.get(k)) for k in ("sensor_id", "nci", "pci", "center_freq_hz"))


class UploadDb:
    """JSON database of the last record uploaded to each endpoint, per cell:
    {endpoint_id(url): {cell_key: record}}. Re-read before every change and
    rewritten atomically, so two uploaders sharing the file (e.g. two runs of
    this script, or another program using Uploader) don't drop each other's
    entries."""

    def __init__(self, path):
        self.path = path
        self.data = self._load()

    def _load(self):
        """Raises OSError or ValueError (bad JSON) if the file is unreadable."""
        try:
            with open(self.path) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def get(self, url, row):
        return self.data.get(endpoint_id(url), {}).get(cell_key(row))

    def put(self, url, row):
        self.data = self._load()
        self.data.setdefault(endpoint_id(url), {})[cell_key(row)] = row
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path) or ".", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)

    def dump(self, url=None):
        """Print the stored records as JSONL (for one endpoint, or all),
        ordered by sensor then time."""
        groups = [self.data.get(endpoint_id(url), {})] if url else self.data.values()
        rows = [r for g in groups for r in g.values()]
        for row in sorted(rows, key=lambda r: (r["sensor_id"], r.get("measurement_time_ms") or 0)):
            print(json.dumps(row))


class Uploader:
    """Uploads records to one endpoint, one POST each, through the dedup
    window (window_minutes 0: upload every time). Counts what happened."""

    def __init__(self, url, window_minutes, db, extra_fields=()):
        self.url = url
        self.extra_fields = tuple(extra_fields)
        self.window_ms = int(window_minutes * 60_000)
        self.db = db
        self.uploaded = self.failed = self.skipped = 0

    def due(self, row):
        """Dedup decision: upload unless this endpoint got a record for the same
        cell less than the window before this one. A stored record from the
        *future* (files fed in out of order) suppresses too. Records with no
        timestamp are always uploaded."""
        if self.window_ms == 0:
            return True
        prev = self.db.get(self.url, row)
        if prev is None:
            return True
        t_new, t_old = row.get("measurement_time_ms"), prev.get("measurement_time_ms")
        if t_new is None or t_old is None:
            return True
        return t_new >= t_old + self.window_ms

    def offer(self, row):
        """Upload row if it qualifies. Returns True if the endpoint accepted it."""
        reason = not_uploadable(row)
        if reason is None and not self.due(row):
            reason = "uploaded within the dedup window"
        if reason:
            log(f"upload: skipped {describe(row)}: {reason}")
            self.skipped += 1
            return False
        payload = upload_payload(row, self.extra_fields)
        try:
            resp = post_scm_record(self.url, payload)
        except requests.RequestException as e:
            # The exception's text includes the URL; name its type only.
            warn(f"upload failed for {describe(row)}: {type(e).__name__}")
            self.failed += 1
            return False
        text = resp.text.strip()
        if not 200 <= resp.status_code < 300:
            warn(f"upload failed for {describe(row)}: HTTP {resp.status_code} {text[:300]}")
            self.failed += 1
            return False
        log(f"upload: {describe(row)}: HTTP {resp.status_code} {text[:300]}")
        self.db.put(self.url, payload)
        self.uploaded += 1
        return True


# --- cellscout-specific parsing ----------------------------------------------

# cellscout's SIB1 dump writes srsRAN's setup/release choices as a bare double
# brace — `"pdcch-ConfigCommon": { { ... } }`
# — which is invalid JSON. Until that's fixed upstream, name the inner object
# "setup" so it parses.
_BARE_BRACE = re.compile(r"\{\s*\n(\s*)\{")


def parse_sib1_json(s):
    """Parse cellscout's embedded SIB1 dump, repairing the known bare-brace
    quirk if plain parsing fails. Returns the dict, or None if unparseable."""
    for text in (s, _BARE_BRACE.sub(r'{\n\1"setup": {', s)):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            continue
    return None


# --- fallback SIB1 decode with pycrate ---------------------------------------
# For payloads srsRAN couldn't unpack. pycrate's value tree differs from
# srsRAN's JSON dump (BIT STRINGs are (value, nbits) tuples, CHOICEs are
# (name, value) tuples, and the outer PLMN list is `plmn-IdentityInfoList`),
# so the fields scm_record() reads are copied into srsRAN's layout.

_PYCRATE_MSG = None   # BCCH-DL-SCH-Message type, False if pycrate is missing


def _pycrate_bcch_msg():
    global _PYCRATE_MSG
    if _PYCRATE_MSG is None:
        try:
            from pycrate_asn1dir import RRCNR
            _PYCRATE_MSG = RRCNR.NR_RRC_Definitions.BCCH_DL_SCH_Message
        except ImportError:
            log("note: pycrate not installed; skipping bcch_undecoded_hex payloads "
                "(pip install pycrate)")
            _PYCRATE_MSG = False
    return _PYCRATE_MSG or None


def _pycrate_bits(v):
    """pycrate BIT STRING (value, nbits) → srsRAN-style '0101…' string."""
    if isinstance(v, tuple) and len(v) == 2:
        return format(v[0], f"0{v[1]}b")
    return None


def sib1_from_undecoded_hex(hex_list):
    """Decode cellscout's bcch_undecoded_hex payloads with pycrate. Returns the
    first SIB1 found, reshaped to the srsRAN sib1_json layout scm_record()
    expects, or None (no pycrate, no SIB1, or nothing decodes). Other SI
    messages (SIB2+) in the list are ignored."""
    msg = _pycrate_bcch_msg()
    if msg is None:
        return None
    for h in hex_list:
        try:
            msg.from_uper(bytes.fromhex(h))
            val = msg.get_val()
        except Exception as e:  # pycrate raises assorted decode errors
            log(f"warning: pycrate could not decode a bcch_undecoded_hex payload: {e}")
            continue
        c1 = _dig(val, "message")
        if not (isinstance(c1, tuple) and c1[0] == "c1" and isinstance(c1[1], tuple)
                and c1[1][0] == "systemInformationBlockType1"):
            continue
        s = c1[1][1]
        info = _dig(s, "cellAccessRelatedInfo", "plmn-IdentityInfoList", 0)
        scc = _dig(s, "servingCellConfigCommon") or {}
        fdl = _dig(scc, "downlinkConfigCommon", "frequencyInfoDL") or {}
        return {
            "cellAccessRelatedInfo": {"plmn-IdentityList": [{
                "plmn-IdentityList": [_dig(info, "plmn-IdentityList", 0) or {}],
                "trackingAreaCode": _pycrate_bits(_dig(info, "trackingAreaCode")),
                "cellIdentity": _pycrate_bits(_dig(info, "cellIdentity")),
            }]},
            "servingCellConfigCommon": {
                "downlinkConfigCommon": {"frequencyInfoDL": {
                    "frequencyBandList": fdl.get("frequencyBandList") or [],
                    "scs-SpecificCarrierList": fdl.get("scs-SpecificCarrierList") or [],
                }},
                "ss-PBCH-BlockPower": scc.get("ss-PBCH-BlockPower"),
            },
        }
    return None


def ts_utc_to_ms(ts):
    """cellscout 'ts_utc' ISO-8601 string ('2026-07-19T19:03:53Z') → epoch ms.
    Python < 3.11 fromisoformat() rejects the trailing 'Z', so map it to +00:00
    first. Returns None if missing/unparseable."""
    if not isinstance(ts, str):
        return None
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def sensor_id(rec):
    """Sensor identity: 'site/host/sdr' from the cellscout record."""
    return "/".join(str(rec.get(k)) for k in ("site", "host", "sdr"))


# --- gNB-ID / sector split ---------------------------------------------------
# NR packs a 36-bit NCI (SIB1 cellIdentity) as [ gNB-ID | sector-ID ]. The split
# point is operator-configurable (22-32 bits) and is NOT broadcast, so we assume
# a default and override per PLMN as carriers are confirmed.
#
# NOTE: 24 bits (24-bit gNB / 12-bit sector) is the common default; treat every
# result as unconfirmed until checked. Confirm a carrier on CellMapper's map or
# the CellInfo/HiCellTek NR tools, then add a (mcc, mnc) row below. Cheap sanity
# check: a correct length makes the sector-ID a small number (a gNB has only a
# few sectors) — e.g. a T-Mobile NCI yields sector 3 at 24 bits.
GNB_ID_LEN_DEFAULT = 24
GNB_ID_LEN_BY_PLMN = {
    # Inferred from NCIs captured in one area, picking the split whose sector
    # IDs stay small and structured across all of an operator's NCIs.
    (310, 260): 24,  # T-Mobile US — 24 gives sectors {3,21,302,303,313} (decimal
                     # carrier+sector pattern) and same-tower cells share a gNB-ID;
                     # 22 gives 4117/8195. Good confidence.
    (310, 410): 26,  # AT&T — 24 gives sectors ~3097-3099; >=26 gives {25,26,27,76}.
                     # 26 vs 28 indistinguishable in that capture (sector bits 10-11
                     # all zero); 26 = minimum consistent length. To confirm.
    (311, 480): 22,  # Verizon — 22 bits per online sources; only 1 NCI in
                     # that capture (gnb 799168 / sector 1431 at 22 —
                     # large sectors are expected in VzW's 14-bit sector space).
}


def split_nci(nci, mcc, mnc):
    """Split a 36-bit NCI into (gnb_id, sector_id) using the per-PLMN gNB-ID
    length, or GNB_ID_LEN_DEFAULT for unlisted operators."""
    gnb_bits = GNB_ID_LEN_BY_PLMN.get((mcc, mnc), GNB_ID_LEN_DEFAULT)
    sector_bits = 36 - gnb_bits
    return nci >> sector_bits, nci & ((1 << sector_bits) - 1)


# --- field extraction from the decoded SIB1 --------------------------------
# Small standards tables (partial — extend as needed; unknown → None).
# NR band → duplex mode (TS 38.101-1); FR1-common subset.
BAND_DUPLEX = {
    1: "FDD", 2: "FDD", 3: "FDD", 5: "FDD", 7: "FDD", 8: "FDD", 12: "FDD",
    13: "FDD", 14: "FDD", 18: "FDD", 20: "FDD", 24: "FDD", 25: "FDD", 26: "FDD",
    28: "FDD", 30: "FDD", 65: "FDD", 66: "FDD", 70: "FDD", 71: "FDD", 74: "FDD",
    34: "TDD", 38: "TDD", 39: "TDD", 40: "TDD", 41: "TDD", 48: "TDD", 50: "TDD",
    51: "TDD", 77: "TDD", 78: "TDD", 79: "TDD", 90: "TDD",
    75: "SDL", 76: "SDL",
    80: "SUL", 81: "SUL", 82: "SUL", 83: "SUL", 84: "SUL", 86: "SUL",
}
# (scs kHz, N_RB) → channel bandwidth MHz (TS 38.101-1 Table 5.3.2-1), FR1.
NR_RB_TO_MHZ = {
    15: {25: 5, 52: 10, 79: 15, 106: 20, 133: 25, 160: 30, 216: 40, 270: 50},
    30: {11: 5, 24: 10, 38: 15, 51: 20, 65: 25, 78: 30, 106: 40, 133: 50,
         162: 60, 189: 70, 217: 80, 245: 90, 273: 100},
    60: {11: 10, 18: 15, 24: 20, 31: 25, 38: 30, 51: 40, 65: 50, 79: 60,
         93: 70, 107: 80, 121: 90, 135: 100},
}


def _dig(d, *keys):
    """Safe nested lookup through dicts (str keys) and lists (int indices)."""
    for k in keys:
        if isinstance(d, dict):
            d = d.get(k)
        elif isinstance(d, list) and isinstance(k, int) and 0 <= k < len(d):
            d = d[k]
        else:
            return None
        if d is None:
            return None
    return d


def _plmn_to_int(digits):
    """MCC/MNC digit array [3,1,0] → 310. (Loses a leading-zero MNC — fine for
    the majors; revisit if a 2-digit-with-leading-zero MNC shows up.)"""
    return int("".join(map(str, digits))) if digits else None


def _bits_to_int(s):
    """ASN.1 bit-string ('0101…') → int; None if not a bit-string."""
    return int(s, 2) if isinstance(s, str) and s and set(s) <= {"0", "1"} else None


def _scs_khz(s):
    """srsRAN SCS enum 'kHz15' → 15."""
    if isinstance(s, str) and s.startswith("kHz"):
        try:
            return int(s[3:])
        except ValueError:
            return None
    return None


def scm_record(rec, sib1):
    """Build an SCM record from one cellscout line `rec` and its decoded SIB1
    dict `sib1`. Field names are NR-specific where the LTE names would be
    ambiguous (nci, gnb_id, ss_pbch_block_power_dbm). Missing/undecodable fields come out as None
    rather than raising."""
    # PLMN + cell identity. Note srsRAN's double-nested `plmn-IdentityList`:
    # cellAccessRelatedInfo.plmn-IdentityList[0] is a PLMN-IdentityInfo, whose own
    # plmn-IdentityList[0] holds the actual {mcc, mnc}; tac/NCI sit on the info.
    info = _dig(sib1, "cellAccessRelatedInfo", "plmn-IdentityList", 0)
    plmn = _dig(info, "plmn-IdentityList", 0)
    mcc = _plmn_to_int(_dig(plmn, "mcc"))
    mnc = _plmn_to_int(_dig(plmn, "mnc"))
    tac = _bits_to_int(_dig(info, "trackingAreaCode"))
    nci = _bits_to_int(_dig(info, "cellIdentity"))

    # DL frequency info.
    fdl = _dig(sib1, "servingCellConfigCommon", "downlinkConfigCommon", "frequencyInfoDL")
    band = _dig(fdl, "frequencyBandList", 0, "freqBandIndicatorNR")
    nprb = _dig(fdl, "scs-SpecificCarrierList", 0, "carrierBandwidth")
    scs = _scs_khz(_dig(fdl, "scs-SpecificCarrierList", 0, "subcarrierSpacing"))
    ss_pbch_power = _dig(sib1, "servingCellConfigCommon", "ss-PBCH-BlockPower")

    # Derived.
    gnb_id, sector_id = (None, None)
    if nci is not None and mcc is not None and mnc is not None:
        gnb_id, sector_id = split_nci(nci, mcc, mnc)

    freq = rec.get("center_freq_hz")  # cellscout writes this as a float
    # measurement_time_ms is the export time (now), unless --cellscout-time.
    measured_ms = ts_utc_to_ms(rec.get("ts_utc")) if _CELLSCOUT_TIME else int(time.time() * 1000)
    return {
        # provenance
        "sensor_id": sensor_id(rec),
        "runid": rec.get("runid"),
        "measurement_time_ms": measured_ms,
        # identity
        "mcc": mcc, "mnc": mnc, "tac": tac,
        "nci": nci, "gnb_id": gnb_id, "sector_id": sector_id,  # see split_nci()
        "pci": rec.get("pci"),
        # radio / spectrum
        "center_freq_hz": int(freq) if freq is not None else None,
        "band": band, "duplex": BAND_DUPLEX.get(band),
        "nprb": nprb, "scs_khz": scs,
        "bandwidth_mhz": NR_RB_TO_MHZ.get(scs, {}).get(nprb),
        "ss_pbch_block_power_dbm": ss_pbch_power,
        # measured by cellscout (not from the SIB1)
        "snr_db": rec.get("snr_db"),
    }


# --- geolocation (opt-in) --------------------------------------------------

def load_api_key(path):
    """Read the Google API key from `path` (a one-line file kept outside the
    repository). Returns the key string; the key is never logged."""
    with open(os.path.expanduser(path)) as f:
        return f.read().strip()


def geolocate(mcc, mnc, nci, api_key, timeout=10):
    """Look up a cell's location via the Google Geolocation API (5G NR). Returns
    {'lat','lng','accuracy'} or None. Best-effort: Google's NR coverage is
    spotty and considerIp=false means an unknown cell returns an error (not a
    guess) — so None is a normal, common outcome. Neither the key nor the request
    URL is ever printed."""
    if None in (mcc, mnc, nci):
        return None
    body = json.dumps({
        "considerIp": False,
        "radioType": "nr",
        "cellTowers": [{
            "newRadioCellId": nci,          # the full 36-bit NCI, not the gNB-ID
            "mobileCountryCode": mcc,
            "mobileNetworkCode": mnc,
        }],
    }).encode()
    req = urllib.request.Request(
        f"{GEOLOCATE_URL}?key={api_key}", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        note = "cell not found" if e.code == 404 else "error"
        log(f"geolocate: HTTP {e.code} ({note}) for nci={nci}")
        return None
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        log(f"geolocate: {e}")
        return None
    loc = data.get("location", {})
    return {"lat": loc.get("lat"), "lng": loc.get("lng"),
            "accuracy": data.get("accuracy")}


# --- input handling ----------------------------------------------------------

def parse_line(line, lineno=None):
    """Parse one JSONL line into a record dict, or None if blank/malformed."""
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        where = f" {lineno}" if lineno is not None else ""
        log(f"warning: skipping malformed line{where}")
        return None


def scan(path):
    """Non-live: process every record already in the file, then exit."""
    try:
        f = open(path)
    except OSError as e:
        print(f"error: cannot open {path}: {e}", file=sys.stderr)
        return 1
    seen = emitted = 0
    with f:
        for lineno, line in enumerate(f, 1):
            rec = parse_line(line, lineno)
            if rec is None:
                continue
            seen += 1
            if process_record(rec):
                emitted += 1
    log(f"{emitted} SCM records from {seen} cellscout lines")
    return 0


def follow(path, from_start=False):
    """Live: skip to the end (or, with from_start, keep what's already there),
    then print new records as they are appended. Waits for the file to appear."""
    while True:
        try:
            f = open(path)
            break
        except FileNotFoundError:
            time.sleep(0.2)
        except OSError as e:
            print(f"error: cannot open {path}: {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 0

    with f:
        if not from_start:
            f.seek(0, 2)  # skip to end — only report records that arrive from now on
        log(f"following {path} (Ctrl-C to stop)...")
        buf = ""
        try:
            while True:
                where = f.tell()
                line = f.readline()
                if not line:
                    time.sleep(0.2)
                    f.seek(where)  # rewind over a not-yet-complete read; retry
                    continue
                buf += line
                if not buf.endswith("\n"):
                    continue  # partial line (writer mid-flush); wait for the rest
                rec = parse_line(buf)
                buf = ""
                if rec is not None:
                    process_record(rec)
        except KeyboardInterrupt:
            return 0


def main():
    ap = argparse.ArgumentParser(
        description="Export cellscout cells.jsonl as SCM records (one JSON line "
                    "per NR cell with a decoded SIB1; LTE lines are ignored).")
    ap.add_argument("file", nargs="?", default=DEFAULT_FILE,
                    help=f"cellscout cells JSONL file (default: {DEFAULT_FILE})")
    ap.add_argument("--cellscout-time", action="store_true",
                    help="set measurement_time_ms from cellscout's ts_utc (when the cell "
                         "was seen); by default it's the time the record is exported")
    ap.add_argument("--live", action="store_true",
                    help="skip to end and follow new records (like tail -f); "
                         "waits for FILE to appear")
    ap.add_argument("--from-start", action="store_true",
                    help="with --live, process the records already in FILE first")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print diagnostics to stderr (default: silent)")
    ap.add_argument("--geolocate", action="store_true",
                    help="add lat/lng via Google Geolocation API (networked; needs a key)")
    ap.add_argument("--api-key-file",
                    default=os.environ.get("CELLSCOUT_GAPI_KEY_FILE", DEFAULT_API_KEY_FILE),
                    help=f"file holding the Google API key "
                         f"(default: {DEFAULT_API_KEY_FILE}, or env CELLSCOUT_GAPI_KEY_FILE)")
    ap.add_argument("--upload", action="store_true",
                    help="also POST each record to the endpoint in the config file, "
                         "one record per request (implies --geolocate)")
    ap.add_argument("--config", metavar="PATH",
                    help='upload config, JSON: {"url": ..., "dedup_minutes": N} '
                         f"(default: {DEFAULT_CONFIG})")
    ap.add_argument("-d", "--dedup-window", type=float, metavar="MINUTES",
                    help="with --upload, only upload a cell if its last upload to this "
                         "endpoint is at least MINUTES older (default: the config's "
                         f"dedup_minutes, else {DEFAULT_DEDUP_MINUTES}; 0 uploads every time)")
    ap.add_argument("--db", default=DEFAULT_DB, metavar="PATH",
                    help=f"upload database, updated on every upload (default: {DEFAULT_DB})")
    ap.add_argument("--dump", action="store_true",
                    help="print the records last uploaded (to the --config endpoint if "
                         "given, else to every endpoint) as JSONL and exit")
    args = ap.parse_args()

    global _GEO_API_KEY, _UPLOADER, _VERBOSE, _CELLSCOUT_TIME
    _VERBOSE = args.verbose
    _CELLSCOUT_TIME = args.cellscout_time
    config_path = args.config or DEFAULT_CONFIG

    cfg = None
    if args.upload or (args.dump and args.config):
        try:
            cfg = load_config(config_path)
        except FileNotFoundError:
            print(f"error: --{'upload' if args.upload else 'dump'} needs a config file, "
                  f"and {config_path} doesn't exist. Create it as JSON: "
                  '{"url": "<ingest endpoint>", "dedup_minutes": 15}', file=sys.stderr)
            return 1
        except (OSError, ValueError) as e:
            print(f"error: bad config file {config_path}: {e}", file=sys.stderr)
            return 1
    db = None
    if args.upload or args.dump:
        try:
            db = UploadDb(args.db)
        except (OSError, ValueError) as e:
            print(f"error: cannot read upload database {args.db}: {e}", file=sys.stderr)
            return 1
    if args.dump:
        db.dump(cfg["url"] if cfg else None)
        return 0

    if args.upload:
        window = args.dedup_window
        if window is None:
            window = cfg.get("dedup_minutes", DEFAULT_DEDUP_MINUTES)
        if window < 0:
            print("error: --dedup-window must be >= 0", file=sys.stderr)
            return 1
        _UPLOADER = Uploader(cfg["url"], window, db, cfg.get("extra_fields", []))

    if args.geolocate or args.upload:
        try:
            _GEO_API_KEY = load_api_key(args.api_key_file)
        except OSError as e:
            flag = "--upload (which geolocates)" if args.upload else "--geolocate"
            print(f"error: {flag} needs an API key file: {e}", file=sys.stderr)
            return 1

    if args.live:
        return follow(args.file, args.from_start)
    status = scan(args.file)
    if _UPLOADER:
        log(f"upload: {_UPLOADER.uploaded} uploaded, {_UPLOADER.failed} failed, "
            f"{_UPLOADER.skipped} skipped")
        if _UPLOADER.failed:
            status = status or 1
    return status


if __name__ == "__main__":
    sys.exit(main())
