#!/usr/bin/env python3
"""Queue full 360-degree multi-speed Quick Aero calibration sweeps on local cfd-compute
for all 13 newly added vehicles (Civic 1991, Wrangler 2022, Forester 2017, Raptor 2022,
Silverado 2022, Gladiator 2020, Bronco 1987, F-150 1987, F-350 Dually 1987,
Cherokee XJ 1984, El Camino 1974, Plymouth Suburban 1958, Plymouth Wagon 1950).

Ordering:
  Phase 1: 70 mph / Calm 0° baseline for ALL 13 vehicles first (so every car lights up
           in Boxfish with 3D streamers, slices, Cd/CdA, and MPG baseline right away!).
  Phase 2: Remaining 360° polar points per vehicle (70 mph +10/+20/+30/+45°,
           50 mph 0/+45/+90/+135/180°, 20 mph 0/+90/180°).

SAFETY: Run ONLY after 0 truckcfd-cpu-* RunPod pods remain running so all runs stay 100% local.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

DB_PATH = "/srv/cfd/cfd_studio.db"

VEHICLES: list[tuple[str, str, str]] = [
    ("civic1991",     "civic_1991",     "1991 Honda Civic Sedan (EF) — Stock"),
    ("wrangler2022",  "wrangler_2022",  "2022 Jeep Wrangler 2-Door (JL) — Stock"),
    ("forester2017",  "forester_2017",  "2017 Subaru Forester (SJ) — Stock"),
    ("raptor2022",    "raptor_2022",    "2022 Ford F-150 Raptor — Stock"),
    ("silverado2022", "silverado_2022", "2022 Chevrolet Silverado 1500 — Stock"),
    ("gladiator2020", "gladiator_2020", "2020 Jeep Gladiator (JT) — Stock"),
    ("bronco1987",    "bronco_1987",    "1987 Ford Bronco — Stock"),
    ("f150_1987",     "f150_1987",      "1987 Ford F-150 SuperCab — Stock"),
    ("f350_1987",     "f350_1987",      "1987 Ford F-350 Crew Cab Dually — Stock"),
    ("cherokee1984",  "cherokee_1984",  "1984 Jeep Cherokee XJ 2-Door — Stock"),
    ("elcamino1974",  "elcamino_1974",  "1974 Chevrolet El Camino — Stock"),
    ("plymouth1958",  "plymouth_1958",  "1958 Plymouth Sport Suburban — Stock"),
    ("plymouth1950",  "plymouth_1950",  "1950 Plymouth Suburban Wagon — Stock"),
]

# Full 360-degree multi-speed Quick Aero polar (13 points per vehicle)
BASELINE_POINT = (70, 0.0, "Calm 0deg")
POLAR_POINTS: list[tuple[int, float, str]] = [
    (70, 10.0,  "Crosswind +10deg (12mph gust)"),
    (70, 20.0,  "Crosswind +20deg (25mph gust)"),
    (70, 30.0,  "Crosswind +30deg (36mph gust)"),
    (70, 45.0,  "Extreme Gust +45deg"),
    (50, 0.0,   "Calm 0deg Calibration"),
    (50, 45.0,  "Extreme Gust +45deg"),
    (50, 90.0,  "Broadside +90deg"),
    (50, 135.0, "Rear-Quarter Tailwind +135deg"),
    (50, 180.0, "Pure Tailwind 180deg"),
    (20, 0.0,   "Calm 0deg Calibration"),
    (20, 90.0,  "Broadside +90deg Calibration"),
    (20, 180.0, "Pure Tailwind 180deg Calibration"),
]


def main() -> None:
    db = sqlite3.connect(DB_PATH)
    now = datetime.now(timezone.utc).isoformat()
    existing = {
        r[0]
        for r in db.execute(
            "SELECT name FROM runs WHERE status IN ('completed', 'queued', 'meshing', 'solving', 'postprocessing')"
        )
    }

    plan: list[tuple[str, str, str, int, float, str]] = []
    # Phase 1: 70 mph / 0° stock baseline for EVERY vehicle first!
    for base_pid, vid, label in VEHICLES:
        plan.append((base_pid, vid, label, *BASELINE_POINT))
    # Phase 2: Complete 360° polar sweep vehicle by vehicle
    for base_pid, vid, label in VEHICLES:
        for spd, yaw, desc in POLAR_POINTS:
            plan.append((base_pid, vid, label, spd, yaw, desc))

    inserted = 0
    for base_pid, vid, label, spd, yaw, desc in plan:
        run_name = f"{label} — {desc} (Quick Aero, {spd} mph)"
        if run_name in existing:
            continue
        rid = uuid.uuid4().hex[:10]
        cfg = {
            "speed_mph": float(spd),
            "yaw_deg": float(yaw),
            "cores": 16,
            "preset": "quick_aero",
            "vehicle_id": vid,
            "stance": {"lift_in": 0.0, "tire_size": "stock"},
        }
        db.execute(
            """
            INSERT INTO runs
                (id, name, preset, status, progress_pct, stage_message,
                 part_ids_json, config_json, metrics_json, case_dir, created_at)
            VALUES (?, ?, 'quick_aero', 'queued', 0.0, 'Queued (local Quick Aero 360° sweep)',
                    ?, ?, '{}', '', ?)
            """,
            (rid, run_name, json.dumps([base_pid]), json.dumps(cfg), now),
        )
        inserted += 1
    db.commit()
    print(f"Queued {inserted} local Quick Aero 360° runs across {len(VEHICLES)} vehicles (13 baselines first, then full 360° polars)!")


if __name__ == "__main__":
    main()
