# Sample Datasets (Synthetic Data Only)

> **Note:** Every file in this `data/` directory is **100% synthetic data** generated for demonstration, development, and testing of `nrscopeviz`. None of the files contain real over-the-air cellular captures, real user/UE traffic, or real base station survey measurements. All RNTIs, PCIs, TACs, NCIs, timestamps, and cell coordinates are fictional and deterministically generated.

## Included Synthetic Traces

### 1. Monitor Mode — `data/monitor/sample_synthetic/`
Simulates a 90-second single-cell 5G NR capture from NR-Scope:
- `monitor.csv` — ~17,100 synthetic DCI scheduling grants (`1_1` downlink, `0_1` uplink, plus periodic `SI-RNTI` broadcasts) across 9 synthetic UEs with varied traffic profiles (steady downlink streaming, bursty web traffic, uplink-heavy sessions), slow channel-quality drift, and simulated HARQ retransmissions.
- `monitor_rach.csv` — 9 synthetic RACH completion events corresponding to UE arrivals and a post-outage reconnect.
- `ssb_track.csv` — 4,500 synthetic SSB decode records at 20 ms cadence (50 Hz), including a brief 4-second simulated outage (`t = 62..66 s`) where PBCH CRC fails and SNR drops to the noise floor so the **Cell Status** pane transitions `ON AIR` -> `OFF AIR` -> `ON AIR`.
- `label.txt` — Display label shown in Monitor's Source menu (`Synthetic Cell (Demo)`).

### 2. Scan Mode — `data/scan/sample_synthetic/`
Simulates a 60-second multi-band 5G NR sweep from `cellscout` across US NR bands (`n71`, `n12`, `n5`, `n2`, `n66`, `n41`, `n77`):
- `sdr_candidates.jsonl` — 400 synthetic candidate frequency checks driving the **Band Scan** cursor.
- `cells.jsonl` — 15 synthetic detected NR cells (13 with full synthetic SIB1 JSON payloads across standard US PLMN codes, plus 2 MIB-only cells without SIB1 so both decoded and undecoded counts/unknown operator bars are exercised).
- `cell_locations.json` — Bundled fictional coordinates around Princeton, NJ (`40.343° N, -74.655° W`) for the 13 synthetic SIB1 cells so the Scan map renders out of the box without requiring a Google Geolocation API key.
- `label.txt` — Display label shown in Scan's Source menu (`Princeton, NJ - Synthetic`).

## Regenerating the Synthetic Data

You can regenerate all files above deterministically from the repository root:

```bash
python3 scripts/generate_synthetic_data.py
```

## Adding Your Own Recorded Traces

Both Source menus automatically discover trace folders placed under `data/`:
- **Monitor traces**: create `data/monitor/<name>/` containing `monitor.csv`, `monitor_rach.csv`, an optional `ssb_track.csv` (or `monitor_ssb.csv`), and an optional one-line `label.txt`.
- **Scan traces**: create `data/scan/<name>/` containing one `*cells*.jsonl`, one `*candidates*.jsonl`, an optional `label.txt`, and an optional `cell_locations.json`.
