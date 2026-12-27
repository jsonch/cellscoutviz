# Input Data Formats

`nrscopeviz` consumes CSV logs from **NR-Scope** (Monitor mode) and JSONL logs from **cellscout** (Scan mode). All files are tail-read as they grow during live operation or replayed in real time via `src/replay.py` and `src/replay_jsonl.py`.

---

## Monitor Mode (NR-Scope CSV Logs)

### 1. DCI Log (`monitor.csv`)
Logs decoded 5G NR Downlink Control Information (DCI) messages per slot. The first row is a CSV header. Key columns used by the visualizer include:

| Column | Description |
| --- | --- |
| `timestamp` | Capture timestamp in Unix epoch seconds (float). |
| `system_frame_index` | 5G NR System Frame Number (SFN, 0–1023, 10 ms per frame). |
| `slot_index` | Slot index within the frame (e.g., 0–9 for 15 kHz SCS, 0–19 for 30 kHz SCS). |
| `rnti` | Radio Network Temporary Identifier of the UE (temporary per connection). |
| `rnti_type` | RNTI type (e.g., `C-RNTI` for user data, `SI-RNTI` for system information). |
| `dci_format` | DCI format (`1_0` / `1_1` for downlink, `0_0` / `0_1` for uplink). |
| `k` | Scheduling offset in slots (K0 for downlink, K2 for uplink). |
| `mapping` | PDSCH/PUSCH mapping type (`A` or `B`). |
| `time_start`, `time_length` | Starting OFDM symbol and symbol duration within the 14-symbol slot. |
| `frequency_start`, `frequency_length` | Starting resource block (RB) and RB allocation length. |
| `nof_layers` | Number of MIMO layers. |
| `modulation`, `mcs_index`, `mcs_table` | Modulation scheme (`QPSK`, `16QAM`, `64QAM`, `256QAM`), MCS index, and table. |
| `transport_block_size` | Scheduled transport block size (TBS) in bits. |
| `code_rate` | Effective channel code rate. |
| `redundancy_version`, `new_data_indicator`, `harq_id` | HARQ process ID, NDI bit, and RV for tracking retransmissions. |
| `nof_re`, `nof_bits` | Number of scheduled resource elements and coded bits. |
| `rsrp_dBfs`, `epre_dBfs`, `corr`, `is_retx`, `prb_bitmap_hex` | Optional extended NR-Scope columns (signal metrics, retransmission flag, and PRB bitmap). |

### 2. RACH Log (`monitor_rach.csv`)
Logs UE Random Access Channel (RACH) completions:

```csv
timestamp,system_frame_index,slot_index,rnti
```

### 3. SSB Track Log (`ssb_track.csv` or `monitor_ssb.csv`, optional)
Logs each SSB decode attempt (typically every 20 ms). Keeps the Monitor clock advancing even when there is no UE traffic or when the cell goes off the air:

```csv
timestamp,phase,sfn,subframe,ssb_idx,crc_ok,rsrp_dB,epre_dB,n0_dB,snr_dB,cfo_hz,delay_us
```

(`monitor_ssb.csv` column names `system_frame_index` and `pbch_crc` are also accepted in place of `sfn` and `crc_ok`.)

---

## Scan Mode (`cellscout` JSONL Logs)

### 1. Detected Cells (`cells.jsonl`)
One JSON object per line in `ts_utc` order, representing a detected NR cell:
- Core fields: `ts_utc` (ISO-8601 UTC), `rat` (`"NR"`), `band`, `center_freq_hz`, `pci`, `snr_db`, `mib_ok`, `sib1_ok`, `mcc`, `mnc`, `mno`, `bw_mhz`, `nof_prb`, `duplex`, `sfn`, `site`, `host`, `sdr`, `runid`.
- `sib1_json`: JSON string of the decoded SIB1 (parsed by `src/cellscout_scm_exporter.py` to build SCM records).
- `bcch_undecoded_hex`: Optional list of hex-encoded BCCH payloads; decoded automatically if `pycrate` is installed.

### 2. Band-Scan Candidates (`sdr_candidates.jsonl`, optional)
One JSON object per line in `ts_utc` order recording each frequency checked during the sweep (`ts_utc`, `center_freq_hz`, `rat`, `gscn_or_earfcn`, `pss_peak`, `snr_db`, `tier`). Drives the animated Band Scan cursor.

### 3. Cell Locations Cache (`cell_locations.json`, optional)
JSON map of `"<mcc>-<mnc>-<nci>"` keys to `{ "lat", "lng", "accuracy", "checked_at" }`:

```json
{
  "cells": {
    "310-260-3686404098": {
      "lat": 40.3485,
      "lng": -74.6592,
      "accuracy": 220.0,
      "checked_at": 1781532000.0
    }
  }
}
```

Runtime lookups are cached in `cache/cell_locations.json`. Bundled read-only `cell_locations.json` files placed inside `data/scan/<trace>/` are loaded automatically as fallbacks.
