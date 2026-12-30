#!/usr/bin/env python3
"""
Queue Quick Aero baselines (Priority -2 FIRST!), full 360-deg yaw scans, and
speed curves (20/50/85 + 120/150 mph!) for Batch 4 Porsche vehicles:
  1. 2021 Porsche Panamera (971)
  2. 2022 Porsche Macan GTS
  3. RWB Porsche 911 Widebody (Bi-Plane Wing & Canards)
  4. 1964 Porsche 904 Carrera GTS
  5. 1967 Porsche 910 Bergspyder
  6. 1973 Porsche 911 Carrera 2.7 RS (Factory Ducktail)
"""
from __future__ import annotations

import json
import urllib.request

API = "http://127.0.0.1:8080/api/runs"

VEHICLES = [
    ("porsche_panamera", "2021 Porsche Panamera (971)"),
    ("porsche_macan_gts", "2022 Porsche Macan GTS"),
    ("porsche_911_rwb", "RWB Porsche 911 Widebody"),
    ("porsche_904_gts", "1964 Porsche 904 Carrera GTS"),
    ("porsche_910_1967", "1967 Porsche 910 Bergspyder"),
    ("porsche_911_rs_1973", "1973 Porsche 911 Carrera 2.7 RS (Ducktail)"),
]

YAW_SCAN_DEGS = [10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 135.0, 180.0]


def get_existing_keys() -> set[tuple]:
    with urllib.request.urlopen(API, timeout=15) as r:
        runs = json.loads(r.read().decode())
    keys = set()
    for run in runs:
        if run.get("status") in ("cancelled", "failed"):
            continue
        cfg = run.get("config") or {}
        pids = tuple(sorted(run.get("part_ids") or []))
        keys.add((
            pids,
            run.get("preset"),
            round(float(cfg.get("speed_mph", 70)), 1),
            round(float(cfg.get("yaw_deg", 0)), 1),
        ))
    return keys


def submit(name: str, part_ids: list[str], speed_mph: float, yaw_deg: float, prio: int, desc: str = "") -> str:
    payload = {
        "name": name,
        "description": desc,
        "preset": "quick_aero",
        "part_ids": part_ids,
        "config": {
            "speed_mph": float(speed_mph),
            "yaw_deg": float(yaw_deg),
            "queue_priority": int(prio),
            "stance": {"lift_in": 0.0, "tire_size": "stock"},
        },
    }
    req = urllib.request.Request(
        API,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode()).get("id", "?")


def main() -> None:
    existing = get_existing_keys()
    jobs = []

    for vid, title in VEHICLES:
        jobs.append((
            f"{title} — Stock Baseline (Quick Aero, 70 mph)",
            [vid], 70.0, 0.0, -2,
            f"70 mph / 0 deg Quick Aero stock baseline for {title}.",
        ))

    for vid, title in VEHICLES:
        for yaw in YAW_SCAN_DEGS:
            y_lbl = "180° Tailwind" if abs(yaw - 180) < 0.5 else (f"+{int(yaw)}° Broadside" if abs(yaw - 90) < 0.5 else f"+{int(yaw)}° Crosswind")
            jobs.append((
                f"{title} — 360° Scan {y_lbl} (Quick Aero, 70 mph)",
                [vid], 70.0, yaw, -1,
                f"Quick Aero 360-degree wind-angle scan ({yaw:+.0f} deg) at 70 mph.",
            ))

    for vid, title in VEHICLES:
        speeds = [20.0, 50.0, 85.0, 120.0]
        if vid in ("porsche_904_gts", "porsche_910_1967", "porsche_911_rwb"):
            speeds.append(150.0)
        for spd in speeds:
            jobs.append((
                f"{title} — {int(spd)} mph Speed Curve (Quick Aero)",
                [vid], spd, 0.0, -1,
                f"Quick Aero speed curve point at {spd:.0f} mph / 0 deg.",
            ))

    added = 0
    skipped = 0
    for name, pids, spd, yaw, prio, desc in jobs:
        k = (tuple(sorted(pids)), "quick_aero", round(spd, 1), round(yaw, 1))
        if k in existing:
            skipped += 1
            continue
        rid = submit(name, pids, spd, yaw, prio, desc)
        existing.add(k)
        added += 1
        if added <= 10 or added % 15 == 0:
            print(f"  + [{added:3d}] {rid} (P{prio}) {name}", flush=True)
    print(f"DONE: Queued {added} Batch 4 Quick Aero runs ({skipped} already existed).", flush=True)


if __name__ == "__main__":
    main()
