#!/usr/bin/env python3
"""Queue Quick Aero ONLY (70 mph / 0° baseline FIRST for all 41 cars, then full 360° yaw scan)
for all 41 verified Batch 6 Louisdioramas vehicles!
Idempotent: skips any (part_id, speed_mph, yaw_deg, preset) already queued/running/completed."""
import json
import sqlite3
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8080/api/runs"
DB_PATH = Path("/srv/cfd/cfd_studio.db")
MANIFEST_PATH = Path("/tmp/batch6_qa/batch6_manifest.json")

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


def existing_keys() -> set[tuple]:
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        "SELECT preset, part_ids_json, config_json FROM runs WHERE status IN ('completed', 'running', 'queued')"
    ).fetchall()
    conn.close()
    seen = set()
    for preset, pids_j, cfg_j in rows:
        try:
            pids = tuple(sorted(json.loads(pids_j or "[]")))
            cfg = json.loads(cfg_j or "{}")
            spd = round(float(cfg.get("speed_mph", 70.0)), 1)
            yaw = round(float(cfg.get("yaw_deg", 0.0)), 1)
            seen.add((preset, pids, spd, yaw))
        except Exception:
            pass
    return seen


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
    manifest = json.loads(MANIFEST_PATH.read_text())
    seen = existing_keys()
    n_base = 0
    n_yaw = 0
    n_skip = 0

    # 1. All 41 baselines (70 mph / 0° calm) first at queue_priority = -1 (Quick Aero ahead of 2x!)
    for vid, spec in manifest.items():
        label = spec["name"]
        k = ("quick_aero", (vid,), 70.0, 0.0)
        if k in seen:
            n_skip += 1
            continue
        submit(f"{label} — Stock 0° Calm (Quick Aero, 70 mph)", vid, "quick_aero", 70.0, 0.0, -1)
        seen.add(k)
        n_base += 1

    # 2. Full 360° yaw scan (Quick Aero, 70 mph) right after baselines, still ahead of 2x (queue_priority = -1)
    for vid, spec in manifest.items():
        label = spec["name"]
        for yaw, ylbl in YAWS:
            k = ("quick_aero", (vid,), 70.0, round(yaw, 1))
            if k in seen:
                n_skip += 1
                continue
            submit(f"{label} — 360° Scan {ylbl} (Quick Aero, 70 mph)", vid, "quick_aero", 70.0, yaw, -1)
            seen.add(k)
            n_yaw += 1

    print(f"Queued Batch 6 Quick Aero: {n_base} baselines + {n_yaw} 360° yaw scans = {n_base + n_yaw} new runs (skipped {n_skip} existing)!")


if __name__ == "__main__":
    main()
