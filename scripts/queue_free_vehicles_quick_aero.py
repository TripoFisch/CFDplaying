#!/usr/bin/env python3
"""
Queue Quick Aero baselines (70 mph / 0 deg FIRST!), full 360-deg yaw scans,
speed curves (20/50/85 + 88 mph DeLorean + 120 mph Porsches), and procedural
mod comparisons for all 9 verified factory-accurate new vehicles on local cfd-compute.

Uses queue_priority = -2 for the 9 baselines and -1 for 360/speed/mods so Quick Aero
automatically runs ahead of the remaining Detailed 2x drafting/platoon backlog.
"""
from __future__ import annotations

import json
import urllib.request

API = "http://127.0.0.1:8080/api/runs"

VEHICLES = [
    ("sprinter_2006", "2006 Mercedes-Benz Sprinter 2500 High Roof"),
    ("porsche_356a_coupe", "1956 Porsche 356A Coupe"),
    ("porsche_356b", "1961 Porsche 356B T5 Coupe"),
    ("porsche_356c", "1964 Porsche 356C (T6) Coupe"),
    ("porsche_356_racing", "1956 Porsche 356 Outlaw Racing Speedster"),
    ("porsche_911", "1973 Porsche 911 Carrera Coupe"),
    ("delorean_dmc12", "1981 DeLorean DMC-12"),
    ("rav4_2018", "2018 Toyota RAV4"),
    ("veloster_2020", "2020 Hyundai Veloster"),
]

# Full 360° Quick Aero yaw sweep (symmetric vehicles -> 0° + positive sweep covers full 360° polar!)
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
        res = json.loads(resp.read().decode())
        return res.get("id", "?")


def main() -> None:
    existing = get_existing_keys()
    jobs: list[tuple[str, list[str], float, float, int, str]] = []

    # 1. PRIORITY -2: Straight-on 70 mph / 0 deg Quick Aero baseline for ALL 9 vehicles FIRST!
    for vid, title in VEHICLES:
        jobs.append((
            f"{title} — Stock Baseline (Quick Aero, 70 mph)",
            [vid], 70.0, 0.0, -2,
            f"70 mph / 0 deg Quick Aero stock baseline for {title}.",
        ))

    # 2. PRIORITY -1: Full 360° Yaw Scan @ 70 mph for ALL 9 vehicles
    for vid, title in VEHICLES:
        for yaw in YAW_SCAN_DEGS:
            y_lbl = "180° Tailwind" if abs(yaw - 180) < 0.5 else (f"+{int(yaw)}° Broadside" if abs(yaw - 90) < 0.5 else f"+{int(yaw)}° Crosswind")
            jobs.append((
                f"{title} — 360° Scan {y_lbl} (Quick Aero, 70 mph)",
                [vid], 70.0, yaw, -1,
                f"Quick Aero 360-degree wind-angle calibration ({yaw:+.0f} deg) at 70 mph.",
            ))

    # 3. PRIORITY -1: Speed Curves (20, 50, 85 mph for all + 88 mph DeLorean + 120 mph Porsches!)
    for vid, title in VEHICLES:
        speeds = [20.0, 50.0, 85.0]
        if vid == "delorean_dmc12":
            speeds.append(88.0)
        if vid.startswith("porsche_"):
            speeds.append(120.0)
        for spd in speeds:
            tag = "Mandatory 88 mph!" if abs(spd - 88.0) < 0.1 else f"{int(spd)} mph Speed Curve"
            jobs.append((
                f"{title} — {tag} (Quick Aero)",
                [vid], spd, 0.0, -1,
                f"Quick Aero highway speed curve point at {spd:.0f} mph / 0 deg.",
            ))

    # 4. PRIORITY -1: Procedural Accessory & Aero-Argument Mods!
    mod_jobs = [
        # Sprinter Vanlife Aero Lab (calm + +20 deg crosswind on top blowover setups)
        ("2006 Sprinter — Low-Profile Roof Rack + 400W Solar (Quick Aero, 70 mph)",
         ["sprinter_2006", "sprinter_roof_solar"], 70.0, 0.0),
        ("2006 Sprinter — Rooftop RV AC Unit (Quick Aero, 70 mph)",
         ["sprinter_2006", "sprinter_rooftop_ac"], 70.0, 0.0),
        ("2006 Sprinter — Rooftop RV AC Unit (+20° Crosswind, Quick Aero, 70 mph)",
         ["sprinter_2006", "sprinter_rooftop_ac"], 70.0, 20.0),
        ("2006 Sprinter — Maxxfan Deluxe Vent Open Hood (Quick Aero, 70 mph)",
         ["sprinter_2006", "sprinter_maxxfan_open"], 70.0, 0.0),
        ("2006 Sprinter — Side Roll-Out Awning Fiamma F80s (Quick Aero, 70 mph)",
         ["sprinter_2006", "sprinter_awning"], 70.0, 0.0),
        ("2006 Sprinter — Rear Door Ladder + 31\" Spare Tire (Quick Aero, 70 mph)",
         ["sprinter_2006", "sprinter_rear_ladder_tire"], 70.0, 0.0),
        ("2006 Sprinter — Full Vanlife Overland Build (All 5 Mods, Quick Aero, 70 mph)",
         ["sprinter_2006", "sprinter_roof_solar", "sprinter_rooftop_ac", "sprinter_maxxfan_open", "sprinter_awning", "sprinter_rear_ladder_tire"], 70.0, 0.0),
        ("2006 Sprinter — Full Vanlife Overland Build (+20° Crosswind, Quick Aero, 70 mph)",
         ["sprinter_2006", "sprinter_roof_solar", "sprinter_rooftop_ac", "sprinter_maxxfan_open", "sprinter_awning", "sprinter_rear_ladder_tire"], 70.0, 20.0),
        # Porsche 356B Touring Mod
        ("1961 Porsche 356B T5 Coupe — Chrome Decklid Luggage Rack + Suitcase (Quick Aero, 70 mph)",
         ["porsche_356b", "p356b_luggage_rack"], 70.0, 0.0),
        # Porsche 911 Downforce Evolution (Stock -> 1973 RS Ducktail -> GT3 Wing & Splitter)
        ("1973 Porsche 911 — Carrera RS 2.7 Ducktail Spoiler (Quick Aero, 70 mph)",
         ["porsche_911", "p911_ducktail"], 70.0, 0.0),
        ("1973 Porsche 911 — Carrera RS 2.7 Ducktail Spoiler (Quick Aero, 120 mph)",
         ["porsche_911", "p911_ducktail"], 120.0, 0.0),
        ("1973 Porsche 911 — GT3 Swan-Neck Wing + Front Splitter (Quick Aero, 70 mph)",
         ["porsche_911", "p911_gt3_aero"], 70.0, 0.0),
        ("1973 Porsche 911 — GT3 Swan-Neck Wing + Front Splitter (Quick Aero, 120 mph)",
         ["porsche_911", "p911_gt3_aero"], 120.0, 0.0),
        # DeLorean Back to the Future 70 & 88 mph!
        ("1981 DeLorean DMC-12 — BTTF Twin Reactor Vents & Flux Deck (Quick Aero, 70 mph)",
         ["delorean_dmc12", "dmc_bttf_vents"], 70.0, 0.0),
        ("1981 DeLorean DMC-12 — BTTF Twin Reactor Vents & Flux Deck (Quick Aero, 88 mph)",
         ["delorean_dmc12", "dmc_bttf_vents"], 88.0, 0.0),
        # RAV4 Rooftop Cargo Box (calm & +20 deg crosswind)
        ("2018 Toyota RAV4 — Roof Crossbars + Thule Cargo Box (Quick Aero, 70 mph)",
         ["rav4_2018", "rav4_roof_box"], 70.0, 0.0),
        ("2018 Toyota RAV4 — Roof Crossbars + Thule Cargo Box (+20° Crosswind, Quick Aero, 70 mph)",
         ["rav4_2018", "rav4_roof_box"], 70.0, 20.0),
    ]
    for name, pids, spd, yaw in mod_jobs:
        jobs.append((name, pids, spd, yaw, -1, f"Procedural mod comparison: {name}"))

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
        if added <= 12 or added % 20 == 0:
            print(f"  + [{added:3d}] {rid} (P{prio}) {name}", flush=True)
    print(f"DONE: Queued {added} Quick Aero runs ({skipped} already existed).", flush=True)


if __name__ == "__main__":
    main()
