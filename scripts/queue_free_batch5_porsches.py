#!/usr/bin/env python3
"""Queue Quick Aero (70 mph baseline FIRST, then 360° scan & 20–200 mph speed curves)
and Detailed 2x (70 mph, 150–200 mph, +20° crosswind) for Batch 5 Verified Porsches:
1971 917K, 1975 930 Turbo, 1988 959, 2015 918 Spyder."""
import json
import urllib.request

API = "http://127.0.0.1:8080/api/runs"

CARS = [
    ("porsche_917k_1971", "1971 Porsche 917K (Gulf Le Mans)", [20, 50, 85, 120, 150, 200], 200),
    ("porsche_930_turbo_1975", "1975 Porsche 911 (930) Turbo (Whale Tail)", [20, 50, 85, 120, 150], 150),
    ("porsche_959_1988", "1988 Porsche 959", [20, 50, 85, 120, 150, 200], 200),
    ("porsche_918_spyder_2015", "2015 Porsche 918 Spyder", [20, 50, 85, 120, 150, 200], 200),
]

YAWS = [
    (10.0, "+10° Crosswind"),
    (20.0, "+20° Crosswind"),
    (30.0, "+30° Crosswind"),
    (45.0, "+45° Crosswind"),
    (60.0, "+60° Crosswind"),
    (90.0, "+90° Broadside"),
    (135.0, "+135° Rear-Quarter"),
    (180.0, "180° Tailwind"),
]


def submit(name: str, part_id: str, preset: str, speed_mph: float, yaw_deg: float, prio: int):
    payload = {
        "name": name,
        "preset": preset,
        "part_ids": [part_id],
        "speed_mph": float(speed_mph),
        "yaw_deg": float(yaw_deg),
        "n_cores": 30,
        "queue_priority": prio,
    }
    req = urllib.request.Request(
        API,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8")).get("id")


def main():
    n_qa = 0
    n_2x = 0
    # 1. Priority -2: 70 mph / 0° Quick Aero baselines FIRST!
    for pid, label, _, _ in CARS:
        submit(f"{label} — Stock 0° Calm (Quick Aero, 70 mph)", pid, "quick_aero", 70.0, 0.0, -2)
        n_qa += 1
    # 2. Priority -1: Full 360° yaw scan + speed curves (Quick Aero)
    for pid, label, speeds, _ in CARS:
        for yaw, ylbl in YAWS:
            submit(f"{label} — 360° Scan {ylbl} (Quick Aero, 70 mph)", pid, "quick_aero", 70.0, yaw, -1)
            n_qa += 1
        for spd in speeds:
            submit(f"{label} — {spd} mph Speed Curve (Quick Aero)", pid, "quick_aero", float(spd), 0.0, -1)
            n_qa += 1
    # 3. Priority 0: Detailed 2x (70 mph calm, high-speed 150/200 mph, +20° crosswind)
    for pid, label, _, hi_spd in CARS:
        submit(f"{label} — Stock 0° Calm (Detailed 2x, 70 mph)", pid, "eng_aero", 70.0, 0.0, 0)
        submit(f"{label} — {hi_spd} mph High-Speed (Detailed 2x, {hi_spd} mph)", pid, "eng_aero", float(hi_spd), 0.0, 0)
        submit(f"{label} — +20° Crosswind (Detailed 2x, 70 mph)", pid, "eng_aero", 70.0, 20.0, 0)
        n_2x += 3
    print(f"Queued Batch 5 Porsches: {n_qa} Quick Aero + {n_2x} Detailed 2x = {n_qa + n_2x} total runs!")


if __name__ == "__main__":
    main()
