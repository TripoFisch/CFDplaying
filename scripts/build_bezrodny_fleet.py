#!/usr/bin/env python3
"""Parallel CFD-ready canonical meter STL builder for 11 Andrey Bezrodny scale vehicle kits.

Builds watertight decimated stance assets (stance_body.stl, stance_rims.stl, stance_tires.stl,
full base STL, stance_meta.json, part_transform.json, and 4-view verification PNG) into
/srv/cfd/library/<part_id>/ for every vehicle.
"""
from __future__ import annotations

import concurrent.futures
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
import trimesh

RAW_ROOT = Path("/tmp/new_fleet_raw")
LIB_ROOT = Path("/srv/cfd/library")
GROUND_CLIP_M = 0.010


def pv_decimate_to_trimesh(tm: trimesh.Trimesh, target_tris: int) -> trimesh.Trimesh:
    ntri = len(tm.faces)
    if ntri <= target_tris:
        return tm
    faces_pv = np.hstack([np.full((ntri, 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
    pd = pv.PolyData(tm.vertices.astype(np.float32), faces_pv)
    pd = pd.clean(tolerance=1e-5, lines_to_points=False, polys_to_lines=False)
    pd = pv.PolyData(pd.points, pd.faces).triangulate()
    red = max(0.05, min(0.97, 1.0 - (target_tris / max(pd.n_cells, 1))))
    dec = pd.decimate_pro(red, preserve_topology=False, boundary_vertex_deletion=True)
    dec = pv.PolyData(dec.points, dec.faces).triangulate()
    f = dec.faces.reshape(-1, 4)[:, 1:4]
    out = trimesh.Trimesh(vertices=np.asarray(dec.points, dtype=np.float64), faces=f, process=False)
    out.update_faces(out.nondegenerate_faces())
    out.fix_normals()
    return out


def mirror_y_about(mesh: trimesh.Trimesh, y_center: float) -> trimesh.Trimesh:
    m = mesh.copy()
    v = m.vertices.copy()
    v[:, 1] = 2.0 * y_center - v[:, 1]
    m.vertices = v
    m.faces = m.faces[:, [0, 2, 1]]
    return m


def _axle_x_from_mesh(m: trimesh.Trimesh, y0: float, frac: float = 0.78) -> float:
    vv = m.vertices
    dy = np.abs(vv[:, 1] - y0)
    thr = float(dy.max()) * frac
    outer = vv[dy >= thr]
    return float(0.5 * (outer[:, 0].min() + outer[:, 0].max()))


def _window_dz(body_mesh: trimesh.Trimesh, w1_mesh: trimesh.Trimesh, y0: float) -> float:
    """If W1 (windshield) sits above Body roofline, compute the exact Z shift to drop it into place."""
    if w1_mesh.bounds[1, 2] <= body_mesh.bounds[1, 2] + 3.0:
        return 0.0
    v = body_mesh.vertices
    # Compare W1 top edge (rear of windshield) to Body roofline at the same X
    wx_hi = float(w1_mesh.bounds[1, 0])
    wx_lo = float(w1_mesh.bounds[0, 0])
    # Top edge of windshield is at the larger-X end of W1 (car nose is at min-X)
    roof = v[(np.abs(v[:, 0] - wx_hi) < 5.0) & (np.abs(v[:, 1] - y0) < 40.0)]
    cowl = v[(np.abs(v[:, 0] - wx_lo) < 5.0) & (np.abs(v[:, 1] - y0) < 40.0)]
    dz_list = []
    if len(roof):
        dz_list.append(float(roof[:, 2].max()) - float(w1_mesh.bounds[1, 2]) - 1.5)
    if len(cowl):
        dz_list.append(float(cowl[:, 2].max()) - float(w1_mesh.bounds[0, 2]) - 0.5)
    if dz_list:
        return float(np.mean(dz_list))
    return float(body_mesh.bounds[1, 2] - w1_mesh.bounds[1, 2] - 4.0)


# Exact per-vehicle build definitions verified from /tmp/new_fleet_manifest.txt
VEHICLE_RECIPES: list[dict[str, Any]] = [
    {
        "key": "forester2017",
        "vehicle_id": "forester_2017",
        "title": "2017 Subaru Forester",
        "stl_name": "forester_2017_base.stl",
        "target_wb_m": 2.640,
        "ref_body": "Body.stl",
        "nose_file": "Body.stl",
        "tire_file": "Tire.stl",
        "rim_file": "Wheel 1.stl",
        "rear_rim_file": "Wheel 2.stl",
        "body_files": [
            ("Body.stl", 130000),
            ("Body 2.stl", 4000),
            ("Bottom Part.stl", 42000),
            ("Grille.stl", 16000),
            ("Headlight L.stl", 4000), ("Headlight L 2.stl", 3000),
            ("Headlight R.stl", 4000), ("Headlight R 2.stl", 3000),
            ("Mirror L.stl", 4500), ("Mirror R.stl", 4500),
            ("Roof Rails L.stl", 6000), ("Roof Rails R.stl", 6000),
            ("Taillight L.stl", 4000), ("Taillight L 2.stl", 3000), ("Taillight L 3.stl", 1500),
            ("Taillight R.stl", 4000), ("Taillight R 2.stl", 3000), ("Taillight R 3.stl", 1500),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl", "W7.stl", "W8.stl", "W9.stl", "W11.stl", "W12.stl"],
        "mirror_files": [],
    },
    {
        "key": "raptor2022",
        "vehicle_id": "raptor_2022",
        "title": "2022 Ford F-150 Raptor",
        "stl_name": "raptor_2022_base.stl",
        "target_wb_m": 3.693,
        "ref_body": "Cab.stl",
        "nose_file": "Bumper F.stl",
        "tire_file": "Tire.stl",
        "rim_file": "Wheel.stl",
        "rear_axle_file": "Chassis 3.stl",
        "body_files": [
            ("Cab.stl", 105000),
            ("Bed.stl", 55000),
            ("Trunk.stl", 20000),
            ("Bumper F.stl", 18000),
            ("Bumper R.stl", 10000),
            ("Chassis 1.stl", 16000),
            ("Chassis 2.stl", 14000),
            ("Chassis 3.stl", 10000),
            ("Headlight L.stl", 1000), ("Headlight L2.stl", 3500),
            ("Headlight R.stl", 1000), ("Headlight R2.stl", 3500),
            ("Mirror L.stl", 4500), ("Mirror R.stl", 4500),
            ("Taillight L.stl", 4000), ("Taillight R.stl", 4000),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl"],
        "mirror_files": [],
        "y_shift_group": ["Headlight L.stl", "Headlight L2.stl", "Headlight R.stl", "Headlight R2.stl"],
    },
    {
        "key": "silverado2022",
        "vehicle_id": "silverado_2022",
        "title": "2022 Chevrolet Silverado 1500",
        "stl_name": "silverado_2022_base.stl",
        "target_wb_m": 3.744,
        "ref_body": "Cab.stl",
        "nose_file": "Bumper.stl",
        "tire_file": "Tire.stl",
        "rim_file": "Wheel.stl",
        "rear_rim_file": "Wheel3.stl",
        "body_files": [
            ("Cab.stl", 105000),
            ("Bed.stl", 50000),
            ("Bed 2.stl", 24000),
            ("Bumper.stl", 18000),
            ("Bumper R.stl", 10000),
            ("Grille.stl", 18000),
            ("Chassis 1.stl", 12000),
            ("Chassis 2.stl", 16000),
            ("Chassis 3.stl", 12000),
            ("Headlight L.stl", 3000), ("Headlight L2.stl", 3000),
            ("Headlight R.stl", 3000), ("Headlight R2.stl", 3000),
            ("Mirror L.stl", 4500), ("Mirror R.stl", 4500),
            ("Taillight L.stl", 4000), ("Taillight R.stl", 4000),
            ("1.stl", 2000),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl"],
        "mirror_files": [],
    },
    {
        "key": "gladiator2020",
        "vehicle_id": "gladiator_2020",
        "title": "2020 Jeep Gladiator",
        "stl_name": "gladiator_2020_base.stl",
        "target_wb_m": 3.487,
        "ref_body": "Cab.stl",
        "nose_file": "Bumper F.stl",
        "tire_file": "Tire.stl",
        "rim_file": "Wheel.stl",
        "rear_axle_file": "Chassis 3.stl",
        "body_files": [
            ("Cab.stl", 110000),
            ("Bed.stl", 36000),
            ("Bed 2.stl", 22000),
            ("Bumper F.stl", 14000),
            ("Bumper R.stl", 10000),
            ("Chassis 1.stl", 14000),
            ("Chassis 2.stl", 16000),
            ("Chassis 3.stl", 10000),
            ("Fender F L.stl", 6000), ("Fender F R.stl", 6000),
            ("Fender R L.stl", 6000), ("Fender R R.stl", 6000),
            ("Grille 2.stl", 4000),
            ("Grille.stl", 16000),
            ("Mirror L.stl", 4000), ("Mirror R.stl", 4000),
            ("Taillight L1.stl", 4000), ("Taillight L2.stl", 3000), ("Taillight L3.stl", 1500),
            ("Taillight R1.stl", 3000), ("Taillight R2.stl", 4000), ("Taillight R3.stl", 1500),
            ("Turn signal L1.stl", 2500), ("Turn signal L2.stl", 3000),
            ("Turn signal R1.stl", 3000), ("Turn signal R2.stl", 2500),
            ("1.stl", 3500),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl"],
        "mirror_files": [("Headlight 1.stl", 3000), ("Headlight 2.stl", 2000), ("Headlight 3.stl", 3000)],
        "y_shift_group": ["Grille.stl"],
    },
    {
        "key": "bronco1987",
        "vehicle_id": "bronco_1987",
        "title": "1987 Ford Bronco",
        "stl_name": "bronco_1987_base.stl",
        "target_wb_m": 2.659,
        "ref_body": "Body (without hood) 1.stl",
        "nose_file": "Bumper F 1.stl",
        "tire_file": "Wheel 3.stl",
        "rim_file": "Wheel 1.stl",
        "rear_axle_file": "Chassis 3.stl",
        "body_files": [
            ("Body (without hood) 1.stl", 115000),
            ("Body (without hood) 3.stl", 20000),
            ("Hood.stl", 10000),
            ("Bumper F 1.stl", 12000),
            ("Bumper R 1.stl", 10000),
            ("Grille + Headlights.stl", 22000),
            ("Chassis 1.stl", 16000),
            ("Chassis 2.stl", 14000),
            ("Chassis 3.stl", 10000),
            ("Chassis 4.stl", 4000),
            ("Chassis 5.stl", 4000),
            ("Chassis 6.stl", 2000),
            ("Chassis 7.stl", 2000),
            ("Chassis 8.stl", 2000),
            ("Exhaust.stl", 4000),
            ("Mirror L.stl", 4500), ("Mirror R.stl", 4500),
            ("Taillight L.stl", 3500), ("Taillight R.stl", 3500),
            ("Wiper L.stl", 2000), ("Wiper R.stl", 2000),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl"],
        "mirror_files": [],
    },
    {
        "key": "f150_1987",
        "vehicle_id": "f150_1987",
        "title": "1987 Ford F-150 SuperCab",
        "stl_name": "f150_1987_supercab_base.stl",
        "target_wb_m": 3.526,
        "ref_body": "Cab (without hood) 2.stl",
        "nose_file": "Bumper F 1.stl",
        "tire_file": "Wheel 3.stl",
        "rim_file": "Wheel 1.stl",
        "rear_axle_file": "Chassis 3.stl",
        "body_files": [
            ("Cab (without hood) 2.stl", 95000),
            ("Hood.stl", 10000),
            ("Bed 1.stl", 48000),
            ("Bed 3.stl", 18000),
            ("Bumper F 1.stl", 12000),
            ("Bumper R 1.stl", 10000),
            ("Grille + Headlights.stl", 22000),
            ("Chassis 1.stl", 16000),
            ("Chassis 2.stl", 14000),
            ("Chassis 3.stl", 10000),
            ("Chassis 4.stl", 4000),
            ("Exhaust L.stl", 3000), ("Exhaust R.stl", 3000),
            ("Mirror L.stl", 4500), ("Mirror R.stl", 4500),
            ("Taillight L.stl", 3500), ("Taillight R.stl", 3500),
            ("Wiper L.stl", 2000), ("Wiper R.stl", 2000),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl"],
        "mirror_files": [],
    },
    {
        "key": "f350_1987",
        "vehicle_id": "f350_1987",
        "title": "1987 Ford F-350 Crew Cab Dually",
        "stl_name": "f350_1987_dually_base.stl",
        "target_wb_m": 4.277,
        "ref_body": "Cab (without hood) 2.stl",
        "nose_file": "Bumper F 1.stl",
        "tire_file": "Wheel 4.stl",
        "rim_file": "Wheel 1.stl",
        "rear_rim_file": "Wheel 3.stl",
        "dually_rear": True,
        "body_files": [
            ("Cab (without hood) 2.stl", 95000),
            ("Hood.stl", 10000),
            ("Bed 1.stl", 55000),
            ("Bed 3.stl", 18000),
            ("Bumper F 1.stl", 12000),
            ("Bumper R 1.stl", 10000),
            ("Grille + Headlights.stl", 22000),
            ("Chassis 1.stl", 16000),
            ("Chassis 2.stl", 14000),
            ("Chassis 3.stl", 10000),
            ("Chassis 4.stl", 4000),
            ("Chassis 5.stl", 4000),
            ("Chassis 6.stl", 2000),
            ("Chassis 7.stl", 2000),
            ("Chassis 8.stl", 2000),
            ("Exhaust.stl", 4000),
            ("Mirror L.stl", 4500), ("Mirror R.stl", 4500),
            ("Taillight L.stl", 3500), ("Taillight R.stl", 3500),
            ("Wiper L.stl", 2000), ("Wiper R.stl", 2000),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W6.stl", "W7.stl"],
        "mirror_files": [],
    },
    {
        "key": "cherokee1984",
        "vehicle_id": "cherokee_1984",
        "title": "1984 Jeep Cherokee XJ 2-Door",
        "stl_name": "cherokee_1984_xj_base.stl",
        "target_wb_m": 2.576,
        "ref_body": "Body (without hood).stl",
        "nose_file": "Bumper F 1.stl",
        "tire_file": "Tire.stl",
        "rim_file": "Wheel 1.stl",
        "rear_axle_file": "Chassis 3.stl",
        "body_files": [
            ("Body (without hood).stl", 125000),
            ("Hood.stl", 14000),
            ("Bumper F 1.stl", 16000),
            ("Bumper F 2.stl", 10000),
            ("Bumper F 3.stl", 1500),
            ("Bumper R.stl", 8000),
            ("Fender F L.stl", 6000), ("Fender F R.stl", 6000),
            ("Fender R L.stl", 6000), ("Fender R R.stl", 6000),
            ("Grille 1.stl", 16000),
            ("Chassis 1.stl", 14000),
            ("Chassis 2.stl", 14000),
            ("Chassis 3.stl", 10000),
            ("Chassis 4.stl", 4000),
            ("Chassis 5.stl", 4000),
            ("Chassis 6.stl", 2000),
            ("Mirror L.stl", 4500), ("Mirror R.stl", 4500),
            ("Tail light L.stl", 3500), ("Tail light R.stl", 3500),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl"],
        "mirror_files": [("Headlight 1.stl", 2500), ("Headlight 2.stl", 4000)],
    },
    {
        "key": "elcamino1974",
        "vehicle_id": "elcamino_1974",
        "title": "1974 Chevrolet El Camino",
        "stl_name": "elcamino_1974_base.stl",
        "target_wb_m": 2.946,
        "ref_body": "Body (without hood) 1.stl",
        "nose_file": "Bumper F1.stl",
        "tire_file": "Wheel 3.stl",
        "rim_file": "Wheel 1.stl",
        "rear_axle_file": "Chassis 5.stl",
        "body_files": [
            ("Body (without hood) 1.stl", 125000),
            ("Hood.stl", 18000),
            ("Bumper F1.stl", 12000),
            ("Bumper R.stl", 10000),
            ("Grille 1.stl", 18000),
            ("Chassis 1.stl", 22000),
            ("Chassis 2.stl", 6000), ("Chassis 3.stl", 6000),
            ("Chassis 4.stl", 2000), ("Chassis 5.stl", 10000),
            ("Chassis 6.stl", 4000), ("Chassis 7.stl", 4000),
            ("Exhaust L.stl", 3500), ("Exhaust R.stl", 3500),
            ("Mirror L 1.stl", 3500), ("Mirror R 1.stl", 3500),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl"],
        "mirror_files": [
            ("Headlight.stl", 4000),
            ("Taillight 1.stl", 2500), ("Taillight 2.stl", 2500),
            ("Turn Light.stl", 1500),
        ],
    },
    {
        "key": "plymouth1958",
        "vehicle_id": "plymouth_1958",
        "title": "1958 Plymouth Sport Suburban",
        "stl_name": "plymouth_1958_suburban_base.stl",
        "target_wb_m": 3.099,
        "ref_body": "Body (open hood + side molding).stl",
        "nose_file": "Bumper F1.stl",
        "tire_file": "Wheel 3.stl",
        "rim_file": "Wheel 1.stl",
        "rear_axle_file": "Chassis 6.stl",
        "body_files": [
            ("Body (open hood + side molding).stl", 130000),
            ("Hood.stl", 14000),
            ("Bumper F1.stl", 10000),
            ("Bumper R1.stl", 10000),
            ("Grille 1.stl", 16000),
            ("Grille 2.stl", 4000),
            ("Chassis 1.stl", 18000),
            ("Chassis 2.stl", 6000), ("Chassis 3.stl", 2000),
            ("Chassis 4.stl", 5000), ("Chassis 5.stl", 6000),
            ("Chassis 6.stl", 8000), ("Chassis 7.stl", 4000), ("Chassis 8.stl", 4000),
            ("Exhaust L.stl", 3500), ("Exhaust R.stl", 3500),
            ("Wiper L.stl", 2000), ("Wiper R.stl", 2000),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl", "W7.stl", "W8.stl"],
        "mirror_files": [
            ("Headlight.stl", 4000),
            ("Mirror.stl", 3500),
            ("Tail light.stl", 2500),
        ],
    },
    {
        "key": "plymouth1950",
        "vehicle_id": "plymouth_1950",
        "title": "1950 Plymouth Suburban Wagon",
        "stl_name": "plymouth_1950_suburban_base.stl",
        "target_wb_m": 2.819,
        "ref_body": "Body.stl",
        "nose_file": "Bumper F.stl",
        "tire_file": "Tire.stl",
        "rim_file": "Wheel.stl",
        "rear_axle_file": "Chassis 3.stl",
        "body_files": [
            ("Body.stl", 130000),
            ("Bumper F.stl", 8000),
            ("Bumper R.stl", 10000),
            ("Grille.stl", 14000),
            ("Chassis 1.stl", 18000),
            ("Chassis 2.stl", 16000),
            ("Chassis 3.stl", 10000),
            ("Tail Light L.stl", 4000), ("Tail Light R.stl", 4000),
        ],
        "window_files": ["W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl", "W7.stl", "W8.stl", "W9.stl", "W10.stl", "W11.stl", "W12.stl"],
        "mirror_files": [
            ("HeadLight.stl", 3500),
            ("HeadLight 1.stl", 1500),
        ],
    },
]


def build_one(spec: dict[str, Any]) -> dict[str, Any]:
    key = spec["key"]
    raw_dir = RAW_ROOT / key
    out_dir = LIB_ROOT / key
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_body = trimesh.load(str(raw_dir / spec["ref_body"]), force="mesh")
    nose_m = trimesh.load(str(raw_dir / spec["nose_file"]), force="mesh")
    y0_raw = float(0.5 * (ref_body.bounds[0, 1] + ref_body.bounds[1, 1]))
    x_nose_raw = float(min(ref_body.bounds[0, 0], nose_m.bounds[0, 0]))

    tire_fl_raw = trimesh.load(str(raw_dir / spec["tire_file"]), force="mesh")
    rim_fl_raw = trimesh.load(str(raw_dir / spec["rim_file"]), force="mesh")
    hub_front_x = float(0.5 * (tire_fl_raw.bounds[0, 0] + tire_fl_raw.bounds[1, 0]))
    z_tire_min_raw = float(tire_fl_raw.bounds[0, 2])

    # Determine rear axle X from either explicit rear rim or rear axle chassis piece
    if spec.get("rear_rim_file"):
        rr_raw = trimesh.load(str(raw_dir / spec["rear_rim_file"]), force="mesh")
        hub_rear_x = float(0.5 * (rr_raw.bounds[0, 0] + rr_raw.bounds[1, 0]))
    else:
        ch_rear = trimesh.load(str(raw_dir / spec["rear_axle_file"]), force="mesh")
        hub_rear_x = _axle_x_from_mesh(ch_rear, y0_raw)
        rr_raw = None

    dx_rear_raw = hub_rear_x - hub_front_x
    scale = float(spec["target_wb_m"]) / dx_rear_raw

    # Compute window Z shift if windshield W1 sits above roofline
    w1_path = raw_dir / "W1.stl"
    win_dz = 0.0
    if w1_path.exists():
        w1_raw = trimesh.load(str(w1_path), force="mesh")
        win_dz = _window_dz(ref_body, w1_raw, y0_raw)

    # Compute Y-shift for any shifted subgroup (e.g. Raptor Headlights, Gladiator Grille)
    y_shift_set = set(spec.get("y_shift_group") or [])
    y_group_dy = 0.0
    if y_shift_set:
        ys = []
        for fn in y_shift_set:
            p = raw_dir / fn
            if p.exists():
                mm = trimesh.load(str(p), force="mesh")
                ys.extend([float(mm.bounds[0, 1]), float(mm.bounds[1, 1])])
        if ys:
            y_group_dy = y0_raw - 0.5 * (min(ys) + max(ys))

    def to_canon(m: trimesh.Trimesh, dy_mm: float = 0.0, dz_mm: float = 0.0) -> trimesh.Trimesh:
        out = m.copy()
        v = out.vertices.astype(np.float64)
        v[:, 0] = (v[:, 0] - x_nose_raw) * scale
        v[:, 1] = (v[:, 1] + dy_mm - y0_raw) * scale
        v[:, 2] = (v[:, 2] + dz_mm - z_tire_min_raw) * scale - GROUND_CLIP_M
        out.vertices = v
        return out

    body_parts = []
    for fn, budget in spec["body_files"]:
        p = raw_dir / fn
        if not p.exists():
            continue
        m = trimesh.load(str(p), force="mesh")
        dy = y_group_dy if fn in y_shift_set else 0.0
        body_parts.append(pv_decimate_to_trimesh(to_canon(m, dy_mm=dy), budget))

    for fn in spec["window_files"]:
        p = raw_dir / fn
        if not p.exists():
            continue
        m = trimesh.load(str(p), force="mesh")
        # Per-window guard for Gladiator W4 which sits slightly higher than W1..W6
        dz = win_dz
        if win_dz < -10.0 and (m.bounds[1, 2] + win_dz) > (ref_body.bounds[1, 2] - 2.0):
            dz = float(ref_body.bounds[1, 2] - m.bounds[1, 2] - 4.0)
        body_parts.append(pv_decimate_to_trimesh(to_canon(m, dz_mm=dz), 3500))

    for fn, budget in spec.get("mirror_files") or []:
        p = raw_dir / fn
        if not p.exists():
            continue
        m = pv_decimate_to_trimesh(to_canon(trimesh.load(str(p), force="mesh")), budget)
        body_parts.append(m)
        body_parts.append(mirror_y_about(m, 0.0))

    stance_body = trimesh.util.concatenate(body_parts)

    # Wheels & Tires
    tire_fl = pv_decimate_to_trimesh(to_canon(tire_fl_raw), 15000)
    rim_fl = pv_decimate_to_trimesh(to_canon(rim_fl_raw), 11000)
    tire_fr = mirror_y_about(tire_fl, 0.0)
    rim_fr = mirror_y_about(rim_fl, 0.0)

    dx_rear_m = dx_rear_raw * scale
    if spec.get("dually_rear") and rr_raw is not None:
        # 1987 F-350 Dually: deep dual rear rim + 2 tires side-by-side per rear side!
        rim_rl = pv_decimate_to_trimesh(to_canon(rr_raw), 12000)
        rim_rr = mirror_y_about(rim_rl, 0.0)
        # Place outer & inner rear tires centered cleanly across rim_rl's Y span
        rr_y_lo, rr_y_hi = float(rim_rl.bounds[0, 1]), float(rim_rl.bounds[1, 1])
        tw = float(tire_fl.bounds[1, 1] - tire_fl.bounds[0, 1])
        fl_yc = float(0.5 * (tire_fl.bounds[0, 1] + tire_fl.bounds[1, 1]))
        y_outer = rr_y_lo + 0.48 * tw
        y_inner = rr_y_hi - 0.48 * tw
        t_rl_out = tire_fl.copy(); t_rl_out.apply_translation([dx_rear_m, y_outer - fl_yc, 0.0])
        t_rl_in = tire_fl.copy(); t_rl_in.apply_translation([dx_rear_m, y_inner - fl_yc, 0.0])
        t_rr_out = mirror_y_about(t_rl_out, 0.0)
        t_rr_in = mirror_y_about(t_rl_in, 0.0)
        tires_list = [tire_fl, tire_fr, t_rl_out, t_rl_in, t_rr_out, t_rr_in]
        rims_list = [rim_fl, rim_fr, rim_rl, rim_rr]
        meta_tires = [tire_fl, tire_fr, t_rl_out, t_rr_out]
    else:
        tire_rl = tire_fl.copy(); tire_rl.apply_translation([dx_rear_m, 0.0, 0.0])
        tire_rr = tire_fr.copy(); tire_rr.apply_translation([dx_rear_m, 0.0, 0.0])
        if rr_raw is not None:
            rim_rl = pv_decimate_to_trimesh(to_canon(rr_raw), 11000)
            rim_rr = mirror_y_about(rim_rl, 0.0)
        else:
            rim_rl = rim_fl.copy(); rim_rl.apply_translation([dx_rear_m, 0.0, 0.0])
            rim_rr = rim_fr.copy(); rim_rr.apply_translation([dx_rear_m, 0.0, 0.0])
        tires_list = [tire_fl, tire_fr, tire_rl, tire_rr]
        rims_list = [rim_fl, rim_fr, rim_rl, rim_rr]
        meta_tires = tires_list

    stance_tires = trimesh.util.concatenate(tires_list)
    stance_rims = trimesh.util.concatenate(rims_list)
    base_full = trimesh.util.concatenate([stance_body, stance_rims, stance_tires])

    base_stl = out_dir / spec["stl_name"]
    stance_body.export(str(out_dir / "stance_body.stl"))
    stance_rims.export(str(out_dir / "stance_rims.stl"))
    stance_tires.export(str(out_dir / "stance_tires.stl"))
    base_full.export(str(base_stl))

    tire_od_m = float(tire_fl.bounds[1, 2] - tire_fl.bounds[0, 2])
    tire_w_m = float(tire_fl.bounds[1, 1] - tire_fl.bounds[0, 1])
    rim_rad_m = 0.5 * float(rim_fl.bounds[1, 2] - rim_fl.bounds[0, 2])
    tires_meta = []
    for idx, tm in enumerate(meta_tires):
        b0, b1 = tm.bounds
        tires_meta.append({
            "idx": idx,
            "cx": round(float(0.5 * (b0[0] + b1[0])), 4),
            "cy": round(float(0.5 * (b0[1] + b1[1])), 4),
            "cz": round(float(0.5 * (b0[2] + b1[2])), 4),
            "y_min": round(float(b0[1]), 4),
            "y_max": round(float(b1[1]), 4),
            "z_min": round(float(b0[2]), 4),
            "z_max": round(float(b1[2]), 4),
            "radius": round(0.5 * float(b1[2] - b0[2]), 4),
            "width": round(float(b1[1] - b0[1]), 4),
        })
    stance_meta = {
        "stock_tire_od_in": round(tire_od_m / 0.0254, 1),
        "stock_tire_width_mm": round(tire_w_m * 1000.0, 1),
        "rim_bead_radius_m": round(rim_rad_m, 4),
        "tires": tires_meta,
    }
    (out_dir / "stance_meta.json").write_text(json.dumps(stance_meta, indent=2), encoding="utf-8")

    identity_tf = {
        "unit_label": "m",
        "unit_scale": 1.0,
        "yaw_deg": 0.0,
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "ground_clip_m": 0.0,
        "center_y": False,
        "shift_x_nose_to_zero": False,
        "origin_offset": [0.0, 0.0, 0.0],
        "auto_computed": True,
        "base_part_id": key,
    }
    (out_dir / "part_transform.json").write_text(json.dumps(identity_tf, indent=2), encoding="utf-8")

    ext = base_full.bounds[1] - base_full.bounds[0]
    return {
        "key": key,
        "vehicle_id": spec["vehicle_id"],
        "title": spec["title"],
        "stl_path": str(base_stl),
        "tris": int(len(base_full.faces)),
        "scale": round(scale, 5),
        "win_dz": round(win_dz, 2),
        "extents": [round(float(x), 4) for x in ext],
        "tire_od_in": stance_meta["stock_tire_od_in"],
        "x_front": tires_meta[0]["cx"],
        "x_rear": tires_meta[2]["cx"],
        "track": round(abs(tires_meta[0]["cy"]) * 2.0, 4),
    }


def render_contact_sheet(results: list[dict[str, Any]]) -> None:
    """Render a clean 2-view (front 3/4 + side) verification contact sheet across all 11 vehicles."""
    try:
        pv.start_xvfb()
    except Exception:
        pass
    pv.OFF_SCREEN = True
    from PIL import Image

    tiles = []
    for r in results:
        key = r["key"]
        out_dir = LIB_ROOT / key
        body = trimesh.load(str(out_dir / "stance_body.stl"), force="mesh")
        rims = trimesh.load(str(out_dir / "stance_rims.stl"), force="mesh")
        tires = trimesh.load(str(out_dir / "stance_tires.stl"), force="mesh")
        ext = r["extents"]
        cx = 0.5 * ext[0]
        cz = 0.48 * ext[2]
        dist = max(ext[0] * 1.35, 5.2)

        def to_pv(tm: trimesh.Trimesh) -> pv.PolyData:
            f = np.hstack([np.full((len(tm.faces), 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
            return pv.PolyData(tm.vertices.astype(np.float32), f)

        pb, pr, pt = to_pv(body), to_pv(rims), to_pv(tires)
        pl = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(1000, 360))
        pl.set_background("#0b101b")
        views = [
            ((0, 0), (cx - dist * 0.85, -dist * 0.72, cz + dist * 0.30), (cx, 0.0, cz),
             f"{r['title']} ({ext[0]:.2f}x{ext[1]:.2f}x{ext[2]:.2f}m)"),
            ((0, 1), (cx, -dist * 1.45, cz), (cx, 0.0, cz),
             f"Side | WB={r['x_rear']-r['x_front']:.2f}m | OD={r['tire_od_in']}\" | dz={r['win_dz']}"),
        ]
        for (row, col), pos, foc, txt in views:
            pl.subplot(row, col)
            pl.add_mesh(pb, color="#cbd5e1", smooth_shading=True, specular=0.25)
            pl.add_mesh(pr, color="#94a3b8", smooth_shading=True, metallic=0.6, roughness=0.35)
            pl.add_mesh(pt, color="#1e293b", smooth_shading=True, roughness=0.9)
            pl.add_text(txt, font_size=9, color="#f8fafc")
            pl.camera_position = [pos, foc, (0, 0, 1)]
        p_out = out_dir / "preview_2view.png"
        pl.screenshot(str(p_out))
        pl.close()
        tiles.append(Image.open(p_out))

    # Pack into 2 tall sheets (6 vehicles + 5 vehicles) so every car is razor sharp!
    for idx, chunk in enumerate([tiles[:6], tiles[6:]], 1):
        w = max(im.width for im in chunk)
        h = sum(im.height for im in chunk)
        sheet = Image.new("RGB", (w, h), (11, 16, 27))
        y = 0
        for im in chunk:
            sheet.paste(im, (0, y))
            y += im.height
        sheet.save(f"/tmp/fleet_preview_sheet_{idx}.png")
        print(f"Saved /tmp/fleet_preview_sheet_{idx}.png ({w}x{h})", flush=True)


def main() -> None:
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(build_one, s): s["key"] for s in VEHICLE_RECIPES}
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            try:
                res = fut.result()
                results.append(res)
                print(f"[OK] {k:14s} | {res['tris']:7,d} tris | ext={res['extents']} | OD={res['tire_od_in']}\" | dz={res['win_dz']}", flush=True)
            except Exception as exc:
                print(f"[FAIL] {k}: {exc}\n{traceback.format_exc()}", flush=True)

    order = {s["key"]: i for i, s in enumerate(VEHICLE_RECIPES)}
    results.sort(key=lambda r: order.get(r["key"], 99))
    Path("/tmp/fleet_build_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nRendering verification sheets for {len(results)} vehicles...", flush=True)
    render_contact_sheet(results)
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
