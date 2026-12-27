#!/usr/bin/env python3
"""Generate 100% synthetic sample datasets for nrscopeviz (Monitor & Scan modes).

Outputs:
  data/monitor/sample_synthetic/
    - label.txt
    - monitor.csv        (synthetic NR-Scope DCI log)
    - monitor_rach.csv   (synthetic NR-Scope RACH log)
    - ssb_track.csv      (synthetic NR-Scope SSB tracking log)
  data/scan/sample_synthetic/
    - label.txt
    - cells.jsonl            (synthetic cellscout detected cells)
    - sdr_candidates.jsonl   (synthetic cellscout frequency sweep candidates)
    - cell_locations.json    (synthetic Princeton-area coordinates for the cells)

All identifiers (RNTIs, PCIs, TACs, NCIs, coordinates, timestamps) are synthetic
and deterministic (seeded RNG). Run from the repository root:

    python3 scripts/generate_synthetic_data.py
"""

import json
import math
import os
import random
from datetime import datetime, timedelta, timezone

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONITOR_DIR = os.path.join(REPO_DIR, "data", "monitor", "sample_synthetic")
SCAN_DIR = os.path.join(REPO_DIR, "data", "scan", "sample_synthetic")

# Base synthetic epoch: 2026-06-15 14:00:00 UTC
BASE_EPOCH = datetime(2026, 6, 15, 14, 0, 0, tzinfo=timezone.utc).timestamp()

DCI_HEADER = (
    "timestamp,system_frame_index,slot_index,rnti,rnti_type,dci_format,k,mapping,"
    "time_start,time_length,frequency_start,frequency_length,nof_dmrs_cdm_groups,"
    "beta_dmrs,nof_layers,n_scid,tb_scaling_field,modulation,mcs_index,"
    "transport_block_size,code_rate,redundancy_version,new_data_indicator,nof_re,"
    "nof_bits,mcs_table,xoverhead,harq_id,downlink_assignment_index,tpc,"
    "pucch_resource,harq_feedback,bwp,ports,carrier_index,rsrp_dBfs,epre_dBfs,"
    "corr,is_retx,prb_bitmap_hex,tci,tb2_mcs,tb2_tbs\n"
)

# Simplified 5G NR 64QAM MCS table subset: mcs -> (modulation, qm, code_rate)
MCS_TABLE = {
    2: ("QPSK", 2, 0.1885),
    5: ("QPSK", 2, 0.3701),
    8: ("QPSK", 2, 0.5137),
    11: ("16QAM", 4, 0.3691),
    14: ("16QAM", 4, 0.5400),
    17: ("64QAM", 6, 0.4277),
    20: ("64QAM", 6, 0.5537),
    22: ("64QAM", 6, 0.6504),
    24: ("64QAM", 6, 0.7539),
    26: ("64QAM", 6, 0.8525),
    27: ("64QAM", 6, 0.8896),
}


def prb_bitmap_hex(start_rb: int, length_rb: int, total_prb: int = 273) -> str:
    n_bytes = (total_prb + 7) // 8
    buf = bytearray(n_bytes)
    for rb in range(max(0, start_rb), min(total_prb, start_rb + length_rb)):
        buf[rb // 8] |= 1 << (rb % 8)
    return buf.hex()


def generate_monitor(rng: random.Random, duration_s: float = 90.0) -> None:
    os.makedirs(MONITOR_DIR, exist_ok=True)
    with open(os.path.join(MONITOR_DIR, "label.txt"), "w") as f:
        f.write("Synthetic Cell (Demo)\n")

    # Outage window so Cell Status shows ON AIR -> OFF AIR -> ON AIR
    outage_start, outage_end = 62.0, 66.0

    # Synthetic UEs: (rnti, start_t, end_t, profile, mcs_choices)
    # RNTIs are chosen so polar angles (theta = rnti / 65535 * 8*pi, i.e. 4 turns
    # over 65535) are well distributed around the full 360-degree quality plot.
    ues = [
        (2150, 0.5, 88.0, "dl_stream", [17, 20, 22, 24, 26, 27]),
        (20420, 2.0, 86.0, "dl_stream", [14, 17, 20, 22, 24, 26]),
        (38610, 5.0, 82.0, "web_burst", [11, 14, 17, 20, 22]),
        (56900, 8.0, 58.0, "ul_heavy", [11, 14, 17, 20, 22]),
        (9340, 14.0, 48.0, "web_burst", [8, 11, 14, 17, 20]),
        (27850, 24.0, 88.0, "ul_heavy", [14, 17, 20, 22, 24]),
        (46120, 36.0, 78.0, "dl_stream", [14, 17, 20, 22, 24]),
        (64310, 48.0, 89.0, "web_burst", [5, 8, 11, 14, 17]),
    ]

    rach_rows = []
    for rnti, start_t, _end_t, _prof, _mcs in ues:
        ts = BASE_EPOCH + start_t
        sfn = int(start_t * 100) % 1024
        slot = int((start_t * 2000) % 20)
        rach_rows.append((ts, sfn, slot, rnti))
    # One reconnect after the outage
    rach_rows.append((BASE_EPOCH + outage_end + 1.2, int((outage_end + 1.2) * 100) % 1024, 4, 33150))
    ues.append((33150, outage_end + 1.3, 89.0, "web_burst", [14, 17, 20, 22]))
    rach_rows.sort(key=lambda r: r[0])

    with open(os.path.join(MONITOR_DIR, "monitor_rach.csv"), "w") as f:
        f.write("timestamp,system_frame_index,slot_index,rnti\n")
        for ts, sfn, slot, rnti in rach_rows:
            f.write(f"{ts:.6f},{sfn},{slot},{rnti}\n")

    # SSB track: one entry every 20 ms (50 Hz)
    with open(os.path.join(MONITOR_DIR, "ssb_track.csv"), "w") as f:
        f.write("timestamp,phase,sfn,subframe,ssb_idx,crc_ok,rsrp_dB,epre_dB,n0_dB,snr_dB,cfo_hz,delay_us\n")
        n_ssb = int(duration_s / 0.02)
        for i in range(n_ssb):
            t = i * 0.02
            ts = BASE_EPOCH + t
            sfn = (i * 2) % 1024
            if outage_start <= t < outage_end:
                snr = -21.2 + rng.gauss(0.0, 0.35)
                n0 = -21.0 + rng.gauss(0.0, 0.2)
                rsrp = n0 + snr
                f.write(
                    f"{ts:.4f},track,{sfn},0,0,0,{rsrp:.6f},{rsrp+1.2:.6f},"
                    f"{n0:.6f},{snr:.6f},{rng.gauss(0, 15):.6f},0.000000\n"
                )
            else:
                # Smoothly varying SNR around ~15.5 dB
                snr = 15.5 + 1.8 * math.sin(t / 14.0) + rng.gauss(0.0, 0.45)
                n0 = -21.3 + rng.gauss(0.0, 0.15)
                rsrp = n0 + snr - 1.5
                epre = rsrp + 1.8
                f.write(
                    f"{ts:.4f},track,{sfn},0,0,1,{rsrp:.6f},{epre:.6f},"
                    f"{n0:.6f},{snr:.6f},{18.0 + rng.gauss(0, 3.0):.6f},{-42.0 + rng.gauss(0, 1.5):.6f}\n"
                )

    # DCI grants: step in 20 ms ticks (50 Hz) so the file stays compact (~4 MB)
    # while filling every 200 ms rate bucket and 30 s window smoothly.
    dci_rows = []
    harq_state = {rnti: [0] * 16 for rnti, *_ in ues}

    n_ticks = int(duration_s / 0.02)
    for tick in range(n_ticks):
        t = tick * 0.02
        if outage_start <= t < outage_end:
            continue
        sfn = (tick * 2) % 1024

        # Periodic SI-RNTI broadcast every 160 ms
        if tick % 8 == 0:
            ts = BASE_EPOCH + t + 0.001
            dci_rows.append(
                f"{ts:.6f},{sfn},2,65535,SI-RNTI,1_0,0,A,1,13,20,24,2,1.412538,1,0,0,"
                f"QPSK,2,984,0.188500,0,0,2880,5760,64qam,0,0,0,0,0,0,0,0,0,"
                f"-12.400000,-10.200000,0.880000,0,{prb_bitmap_hex(20, 24)},0,0,0\n"
            )

        for rnti, start_t, end_t, prof, mcs_choices in ues:
            if not (start_t <= t <= end_t):
                continue

            # Determine how many grants in this 10 ms frame
            grants = []
            if prof == "dl_stream":
                wave = 0.65 + 0.35 * math.sin(t * 0.45 + (rnti % 7))
                if rng.random() < 0.80 * wave:
                    grants.append(("1_1", rng.randint(40, 110), 2))
                if rng.random() < 0.45 * wave:
                    grants.append(("1_1", rng.randint(30, 80), 2))
                if rng.random() < 0.12:
                    grants.append(("0_1", rng.randint(4, 14), 1))
            elif prof == "web_burst":
                # On-off bursts every ~10 seconds
                in_burst = ((t + (rnti % 5) * 2.1) % 10.0) < 3.5
                if in_burst and rng.random() < 0.55:
                    grants.append(("1_1", rng.randint(20, 75), 1))
                if rng.random() < (0.25 if in_burst else 0.05):
                    grants.append(("0_1", rng.randint(4, 20), 1))
            elif prof == "ul_heavy":
                if rng.random() < 0.65:
                    grants.append(("0_1", rng.randint(24, 72), 1))
                if rng.random() < 0.18:
                    grants.append(("1_1", rng.randint(8, 28), 1))

            for idx, (dci_fmt, freq_len, layers) in enumerate(grants):
                slot = (idx * 5 + rng.randint(0, 4)) % 20
                ts = BASE_EPOCH + t + slot * 0.0005
                # Slow per-UE channel quality drift so polar radii move organically.
                drift = 0.5 + 0.5 * math.sin(t * 0.18 + (rnti % 13))
                mcs_idx_pos = int(round(drift * (len(mcs_choices) - 1)))
                mcs_idx_pos = max(0, min(len(mcs_choices) - 1, mcs_idx_pos + rng.choice((-1, 0, 0, 1))))
                mcs = mcs_choices[mcs_idx_pos]
                mod, qm, cr = MCS_TABLE[mcs]
                time_start = 1 if dci_fmt == "1_1" else 0
                time_len = 13 if dci_fmt == "1_1" else 14
                freq_start = rng.randint(0, max(0, 273 - freq_len))
                nof_re = freq_len * 12 * (time_len - 2)
                nof_bits = nof_re * qm * layers
                tbs = int(round((nof_bits * cr) / 8.0)) * 8
                harq_id = rng.randint(0, 15)
                # Occasional short fading/retransmit bursts (~1.5 s every ~18 s per UE)
                # plus ~5% baseline retransmissions. NR-Scope signals retx with code_rate=0.
                in_fade = ((t + (rnti % 11) * 1.7) % 18.0) < 1.4
                is_retx = 1 if rng.random() < (0.65 if in_fade else 0.05) else 0
                if not is_retx:
                    harq_state[rnti][harq_id] ^= 1
                ndi = harq_state[rnti][harq_id]
                rv = 2 if is_retx else 0
                out_mcs = 30 if is_retx else mcs
                out_cr = 0.0 if is_retx else cr
                k_val = 0 if dci_fmt == "1_1" else 4
                rsrp = -14.0 + rng.gauss(0.0, 1.2) if dci_fmt == "1_1" else 0.0
                epre = rsrp + 2.1 if dci_fmt == "1_1" else 0.0
                corr = 0.85 + rng.uniform(-0.08, 0.08) if dci_fmt == "1_1" else 0.0
                dci_rows.append(
                    f"{ts:.6f},{sfn},{slot},{rnti},C-RNTI,{dci_fmt},{k_val},A,"
                    f"{time_start},{time_len},{freq_start},{freq_len},2,1.412538,{layers},0,0,"
                    f"{mod},{out_mcs},{tbs},{out_cr:.6f},{rv},{ndi},{nof_re},{nof_bits},64qam,0,"
                    f"{harq_id},1,1,0,4,0,0,0,{rsrp:.6f},{epre:.6f},{corr:.6f},{is_retx},"
                    f"{prb_bitmap_hex(freq_start, freq_len)},0,0,0\n"
                )

    with open(os.path.join(MONITOR_DIR, "monitor.csv"), "w") as f:
        f.write(DCI_HEADER)
        f.writelines(dci_rows)

    print(
        f"Monitor synthetic trace: {len(dci_rows)} DCIs, {len(rach_rows)} RACHs, "
        f"{int(duration_s / 0.02)} SSBs -> {MONITOR_DIR}"
    )


def _make_sib1_json(
    mcc: int,
    mnc: int,
    tac: int,
    nci: int,
    band: int,
    scs_khz: int,
    nprb: int,
    ss_pbch_power: int,
) -> str:
    mcc_digits = [int(d) for d in f"{mcc:03d}"]
    mnc_digits = [int(d) for d in f"{mnc:03d}"]
    sib1 = {
        "cellSelectionInfo": {"q-RxLevMin": -62, "q-QualMin": -18},
        "cellAccessRelatedInfo": {
            "plmn-IdentityList": [
                {
                    "plmn-IdentityList": [{"mcc": mcc_digits, "mnc": mnc_digits}],
                    "trackingAreaCode": f"{tac:024b}",
                    "cellIdentity": f"{nci:036b}",
                    "cellReservedForOperatorUse": "notReserved",
                }
            ]
        },
        "servingCellConfigCommon": {
            "downlinkConfigCommon": {
                "frequencyInfoDL": {
                    "frequencyBandList": [{"freqBandIndicatorNR": band}],
                    "offsetToPointA": 12,
                    "scs-SpecificCarrierList": [
                        {
                            "offsetToCarrier": 0,
                            "subcarrierSpacing": f"kHz{scs_khz}",
                            "carrierBandwidth": nprb,
                        }
                    ],
                },
                "initialDownlinkBWP": {
                    "genericParameters": {
                        "locationAndBandwidth": 13750,
                        "subcarrierSpacing": f"kHz{scs_khz}",
                    }
                },
            },
            "ssb-PeriodicityServingCell": "ms20",
            "ss-PBCH-BlockPower": ss_pbch_power,
        },
    }
    return json.dumps(sib1, indent=2)


def generate_scan(rng: random.Random) -> None:
    os.makedirs(SCAN_DIR, exist_ok=True)
    with open(os.path.join(SCAN_DIR, "label.txt"), "w") as f:
        f.write("Princeton, NJ - Synthetic\n")

    # Band sweep plan matching ScanProgressPane.BANDS:
    # (band_num, low_mhz, high_mhz, n_steps, duplex)
    sweep_bands = [
        (71, 619.0, 650.0, 40, "FDD"),
        (12, 731.0, 744.0, 22, "FDD"),
        (5, 871.0, 892.0, 32, "FDD"),
        (2, 1932.0, 1993.0, 60, "FDD"),
        (66, 2112.0, 2198.0, 65, "FDD"),
        (41, 2500.0, 2685.0, 85, "TDD"),
        (77, 3350.0, 3980.0, 96, "TDD"),
    ]

    # Synthetic cells positioned around Princeton, NJ (40.3430, -74.6550)
    # (band, freq_mhz, pci, snr_db, carrier_tuple_or_None, scs_khz, nprb, bw_mhz, duplex, lat, lng, acc)
    synthetic_cells = [
        (71, 627.55, 104, 14.2, (310, 260, "T-Mobile"), 15, 79, 15, "FDD", 40.3485, -74.6592, 220.0),
        (71, 639.05, 218, 9.6, (310, 260, "T-Mobile"), 15, 106, 20, "FDD", 40.3362, -74.6481, 310.0),
        (12, 737.45, 311, 11.4, (310, 410, "AT&T"), 15, 52, 10, "FDD", 40.3510, -74.6445, 260.0),
        (5, 879.95, 142, 16.8, (310, 410, "AT&T"), 15, 52, 10, "FDD", 40.3418, -74.6615, 180.0),
        (5, 886.45, 405, 12.1, (311, 480, "Verizon"), 15, 52, 10, "FDD", 40.3460, -74.6402, 240.0),
        (2, 1955.05, 512, 13.5, (310, 260, "T-Mobile"), 15, 106, 20, "FDD", 40.3442, -74.6510, 195.0),
        (2, 1970.45, 227, 8.9, (311, 480, "Verizon"), 15, 52, 10, "FDD", 40.3340, -74.6570, 290.0),
        (2, 1970.45, 228, 3.1, None, 15, 0, 10, "FDD", None, None, None),  # MIB-only on shared freq
        (66, 2135.05, 608, 15.1, (310, 410, "AT&T"), 15, 106, 20, "FDD", 40.3532, -74.6558, 210.0),
        (66, 2165.45, 719, 10.7, (311, 480, "Verizon"), 15, 79, 15, "FDD", 40.3395, -74.6680, 275.0),
        (41, 2549.95, 118, 19.4, (310, 260, "T-Mobile"), 30, 273, 100, "TDD", 40.3452, -74.6545, 140.0),
        (41, 2622.55, 119, 17.6, (310, 260, "T-Mobile"), 30, 217, 80, "TDD", 40.3498, -74.6635, 165.0),
        (77, 3520.08, 804, 12.8, (310, 410, "AT&T"), 30, 217, 80, "TDD", 40.3378, -74.6520, 230.0),
        (77, 3740.16, 912, 14.9, (311, 480, "Verizon"), 30, 273, 100, "TDD", 40.3472, -74.6478, 185.0),
        (77, 3860.16, 915, 1.8, None, 30, 0, 60, "TDD", None, None, None),  # MIB-only
    ]

    t0 = datetime(2026, 6, 15, 14, 0, 0, tzinfo=timezone.utc)
    total_steps = sum(s[3] for s in sweep_bands)
    sweep_duration_s = 60.0
    dt = sweep_duration_s / total_steps

    candidates = []
    cells_out = []
    locations = {}

    step_idx = 0
    cell_seq = 1
    for band, low_mhz, high_mhz, n_steps, _duplex in sweep_bands:
        band_cells = [c for c in synthetic_cells if c[0] == band]
        emitted_in_band = set()
        for j in range(n_steps):
            frac = j / max(1, n_steps - 1)
            freq_mhz = low_mhz + frac * (high_mhz - low_mhz)
            ts_str = (t0 + timedelta(seconds=step_idx * dt)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            candidates.append(
                {
                    "runid": "synthetic_sweep",
                    "site": "princeton-synthetic",
                    "host": "demo-host",
                    "sdr": "synthetic-sdr-0",
                    "rat": "NR",
                    "gscn_or_earfcn": 1000 + step_idx,
                    "center_freq_hz": round(freq_mhz * 1e6),
                    "energy_dbfs": round(-48.0 + rng.gauss(0, 4.0), 2),
                    "pss_peak": round(25000.0 + rng.uniform(0, 18000.0), 1),
                    "warm": False,
                    "mib_ok": False,
                    "pbch_corr": round(rng.uniform(0.12, 0.25), 5),
                    "snr_db": 0.0,
                    "gain_db": 55.0,
                    "digital_backoff_db": 0.0,
                    "clipped": False,
                    "tier": "pss_only",
                    "ts_utc": ts_str,
                }
            )
            # Emit any cells whose frequency we just passed
            for idx_c, c in enumerate(band_cells):
                if idx_c in emitted_in_band:
                    continue
                if freq_mhz >= c[1] or j == n_steps - 1:
                    emitted_in_band.add(idx_c)
                    (
                        c_band,
                        c_freq_mhz,
                        pci,
                        snr_db,
                        carrier,
                        scs_khz,
                        nprb,
                        bw_mhz,
                        duplex,
                        lat,
                        lng,
                        acc,
                    ) = c
                    c_ts = (t0 + timedelta(seconds=step_idx * dt + 0.05 * (idx_c + 1))).strftime(
                        "%Y-%m-%dT%H:%M:%S.%f"
                    )[:-3] + "Z"
                    if carrier is not None:
                        mcc, mnc, mno = carrier
                        tac = 100000 + cell_seq * 13
                        nci = (900000 + cell_seq) * 4096 + (cell_seq % 3 + 1)
                        ss_pwr = -12 if c_band >= 41 else -24
                        sib1_str = _make_sib1_json(mcc, mnc, tac, nci, c_band, scs_khz, nprb, ss_pwr)
                        rec = {
                            "runid": "synthetic_sweep",
                            "site": "princeton-synthetic",
                            "host": "demo-host",
                            "sdr": "synthetic-sdr-0",
                            "rat": "NR",
                            "band": c_band,
                            "arfcn_or_gscn": 1000 + step_idx,
                            "center_freq_hz": round(c_freq_mhz * 1e6),
                            "pci": pci,
                            "pbch_corr_or_rsrq": round(min(0.99, 0.78 + snr_db * 0.01), 5),
                            "snr_db": snr_db,
                            "mno_hint": mno,
                            "bw_mhz": bw_mhz,
                            "bw_occupied_mhz": round(bw_mhz * 0.94, 2),
                            "coreset0_idx": 10,
                            "ss0_idx": 0,
                            "scs_common": 1 if scs_khz == 30 else 0,
                            "mib_ok": True,
                            "sa_nsa": "SA",
                            "sa_nsa_evidence": "sib1",
                            "confidence": 1.0,
                            "gain_db": 55.0,
                            "nof_tx_ports": 2,
                            "nof_prb": nprb,
                            "sfn": (step_idx * 7) % 1024,
                            "cp_type": 0,
                            "duplex": duplex,
                            "digital_backoff_db": 0.0,
                            "clipped": False,
                            "nr_arfcns": [],
                            "sib1_ok": True,
                            "mcc": mcc,
                            "mnc": mnc,
                            "plmn": f"{mcc}-{mnc}",
                            "plmns": f"{mcc}-{mnc}",
                            "num_plmns": 1,
                            "mno": mno,
                            "cell_barred": False,
                            "intra_freq_resel": True,
                            "ims_emergency": True,
                            "q_rx_lev_min": -62,
                            "offset_to_point_a": 12,
                            "cell_id": nci,
                            "tac": tac,
                            "sib1_json": sib1_str,
                            "bcch_undecoded_hex": [],
                            "ts_utc": c_ts,
                        }
                        locations[f"{mcc}-{mnc}-{nci}"] = {
                            "lat": lat,
                            "lng": lng,
                            "accuracy": acc,
                            "checked_at": BASE_EPOCH,
                        }
                        cell_seq += 1
                    else:
                        rec = {
                            "runid": "synthetic_sweep",
                            "site": "princeton-synthetic",
                            "host": "demo-host",
                            "sdr": "synthetic-sdr-0",
                            "rat": "NR",
                            "band": c_band,
                            "arfcn_or_gscn": 1000 + step_idx,
                            "center_freq_hz": round(c_freq_mhz * 1e6),
                            "pci": pci,
                            "pbch_corr_or_rsrq": 0.74,
                            "snr_db": snr_db,
                            "mno_hint": "unknown",
                            "bw_mhz": bw_mhz,
                            "bw_occupied_mhz": 0.0,
                            "coreset0_idx": 9,
                            "ss0_idx": 0,
                            "scs_common": 1 if scs_khz == 30 else 0,
                            "mib_ok": True,
                            "sa_nsa": "SA",
                            "sa_nsa_evidence": "k_ssb",
                            "confidence": 0.6,
                            "gain_db": 55.0,
                            "nof_tx_ports": 0,
                            "nof_prb": 0,
                            "sfn": (step_idx * 7) % 1024,
                            "cp_type": 0,
                            "duplex": duplex,
                            "digital_backoff_db": 0.0,
                            "clipped": False,
                            "nr_arfcns": [],
                            "sib1_ok": False,
                            "mcc": None,
                            "mnc": None,
                            "plmn": "",
                            "plmns": "",
                            "num_plmns": 0,
                            "mno": "",
                            "cell_barred": False,
                            "intra_freq_resel": False,
                            "ims_emergency": False,
                            "q_rx_lev_min": None,
                            "offset_to_point_a": -1,
                            "cell_id": 0,
                            "tac": 0,
                            "sib1_json": None,
                            "bcch_undecoded_hex": [],
                            "ts_utc": c_ts,
                        }
                    cells_out.append(rec)
            step_idx += 1

    with open(os.path.join(SCAN_DIR, "sdr_candidates.jsonl"), "w") as f:
        for row in candidates:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(SCAN_DIR, "cells.jsonl"), "w") as f:
        for row in cells_out:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(SCAN_DIR, "cell_locations.json"), "w") as f:
        json.dump({"cells": locations}, f, indent=2, sort_keys=True)
        f.write("\n")

    print(
        f"Scan synthetic trace: {len(cells_out)} cells ({len(locations)} located), "
        f"{len(candidates)} candidates -> {SCAN_DIR}"
    )


def main() -> None:
    rng = random.Random(42)
    generate_monitor(rng)
    generate_scan(rng)


if __name__ == "__main__":
    main()
