#!/usr/bin/env python3
"""Assemble, align, decimate, and package the 2022 Jeep Wrangler 2-Door (JL)
into CFD-ready canonical meter STLs with separated stance assets (body, 4 rims, 4 tires).

Source model credit: https://cults3d.com/en/3d-model/game/jeep-wrangler-2door-2022
"""
from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh


# Exact scale tuned to published 2022 Jeep Wrangler 2-Door (JL) wheelbase (2.459 m / 96.8") & height (1.869 m)
SCALE = 0.00760
GROUND_CLIP_M = 0.010  # 10 mm tire contact patch flat spot on Z=0

# Body (Version 2).stl includes the body shell + wide fender flares + exterior latches/hinges/handles
BODY_FILES = [
    "Body (Version 2).stl",
    "Bumper F.stl",
    "Bumper R.stl",
    "Frame.stl",
    "Frame 1.stl",
    "Frame 2.stl",
    "Grille.stl",
    "Grille 2.stl",
    "Headlight 1.stl",
    "Headlight 5.stl",
    "Headlight 6.stl",
    "Headlight 7.stl",
    "Headlight 8.stl",
    "Mirror L.stl",
    "Mirror R.stl",
    "W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl",
]

# Single-side (Y < 0) exterior lenses that must be mirrored to +Y as well
MIRROR_LEFT_ONLY_FILES = [
    "Headlight 2.stl",
    "Headlight 3.stl",
    "Headlight 4.stl",
    "Tail Light 1.stl",
]

TIRE_FILE = "Tire.stl"
RIM_FILE = "Wheel.stl"


def extract_zip(main_zip: Path, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    needed = set(BODY_FILES + MIRROR_LEFT_ONLY_FILES + [TIRE_FILE, RIM_FILE])
    with zipfile.ZipFile(main_zip) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            bn = os.path.basename(info.filename)
            if bn in needed:
                dst = raw_dir / bn
                if not dst.exists():
                    dst.write_bytes(zf.read(info))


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-zip", required=True)
    ap.add_argument("--raw-dir", default="/tmp/wrangler_2022_raw")
    ap.add_argument("--out-base-dir", default="/srv/cfd/library/wrangler2022")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_base = Path(args.out_base_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    print("[1/4] Extracting 1:8 2022 Jeep Wrangler 2-Door STLs...", flush=True)
    extract_zip(Path(args.main_zip), raw_dir)

    bumper_f = trimesh.load(str(raw_dir / "Bumper F.stl"), force="mesh")
    y0_raw = 0.0  # Already centered on Y=0
    x_nose_raw = float(bumper_f.bounds[0, 0])

    tire_fl_raw = trimesh.load(str(raw_dir / TIRE_FILE), force="mesh")
    rim_fl_raw = trimesh.load(str(raw_dir / RIM_FILE), force="mesh")
    f1 = trimesh.load(str(raw_dir / "Frame 1.stl"), force="mesh")
    f2 = trimesh.load(str(raw_dir / "Frame 2.stl"), force="mesh")

    hub_front_x = float(0.5 * (tire_fl_raw.bounds[0, 0] + tire_fl_raw.bounds[1, 0]))
    z_tire_min_raw = float(tire_fl_raw.bounds[0, 2])

    ou2 = f2.vertices[np.abs(f2.vertices[:, 1]) > 115.0]
    hub_rear_x = float(0.5 * (ou2[:, 0].min() + ou2[:, 0].max()))
    dx_rear = hub_rear_x - hub_front_x

    print(
        f"  Alignment: y0={y0_raw:.2f}, x_nose={x_nose_raw:.2f}, z_tire_min={z_tire_min_raw:.2f}, "
        f"x_front={hub_front_x:.2f}, x_rear={hub_rear_x:.2f}, WB={(dx_rear * SCALE):.4f} m",
        flush=True,
    )

    def to_canonical_meters(m: trimesh.Trimesh) -> trimesh.Trimesh:
        out = m.copy()
        v = out.vertices.astype(np.float64)
        v[:, 0] = (v[:, 0] - x_nose_raw) * SCALE
        v[:, 1] = (v[:, 1] - y0_raw) * SCALE
        v[:, 2] = (v[:, 2] - z_tire_min_raw) * SCALE - GROUND_CLIP_M
        out.vertices = v
        return out

    print("[2/4] Decimating & assembling body, bumpers, frame, grille, and glass...", flush=True)
    budget_map = {
        "Body (Version 2).stl": 145000,
        "Bumper F.stl": 14000,
        "Bumper R.stl": 12000,
        "Frame.stl": 18000,
        "Frame 1.stl": 16000,
        "Frame 2.stl": 10000,
        "Grille.stl": 20000,
        "Grille 2.stl": 4000,
        "Headlight 1.stl": 10000,
        "Mirror L.stl": 4500,
        "Mirror R.stl": 4500,
    }
    body_parts = []
    for fn in BODY_FILES:
        p = raw_dir / fn
        if not p.exists():
            continue
        m = to_canonical_meters(trimesh.load(str(p), force="mesh"))
        m_dec = pv_decimate_to_trimesh(m, budget_map.get(fn, 3500))
        print(f"  {fn:24s}: {len(m.faces):9,d} -> {len(m_dec.faces):7,d} tris", flush=True)
        body_parts.append(m_dec)

    for fn in MIRROR_LEFT_ONLY_FILES:
        p = raw_dir / fn
        if not p.exists():
            continue
        m = to_canonical_meters(trimesh.load(str(p), force="mesh"))
        m_dec = pv_decimate_to_trimesh(m, 3500)
        m_mir = mirror_y_about(m_dec, 0.0)
        print(f"  {fn:24s}: {len(m.faces):9,d} -> {len(m_dec.faces):7,d} tris (x2 mirrored)", flush=True)
        body_parts.append(m_dec)
        body_parts.append(m_mir)

    stance_body = trimesh.util.concatenate(body_parts)
    print(f"  => stance_body: {len(stance_body.faces):,d} tris, bounds={stance_body.bounds.round(4).tolist()}", flush=True)

    print("[3/4] Building 4 Wrangler rims & tires...", flush=True)
    tire_fl = pv_decimate_to_trimesh(to_canonical_meters(tire_fl_raw), 16000)
    rim_fl = pv_decimate_to_trimesh(to_canonical_meters(rim_fl_raw), 12000)
    dx_rear_m = dx_rear * SCALE

    tire_fr = mirror_y_about(tire_fl, 0.0)
    rim_fr = mirror_y_about(rim_fl, 0.0)

    tire_rl = tire_fl.copy(); tire_rl.apply_translation([dx_rear_m, 0.0, 0.0])
    rim_rl = rim_fl.copy(); rim_rl.apply_translation([dx_rear_m, 0.0, 0.0])

    tire_rr = tire_fr.copy(); tire_rr.apply_translation([dx_rear_m, 0.0, 0.0])
    rim_rr = rim_fr.copy(); rim_rr.apply_translation([dx_rear_m, 0.0, 0.0])

    four_tires = [tire_fl, tire_fr, tire_rl, tire_rr]
    stance_tires = trimesh.util.concatenate(four_tires)
    stance_rims = trimesh.util.concatenate([rim_fl, rim_fr, rim_rl, rim_rr])
    base_full = trimesh.util.concatenate([stance_body, stance_rims, stance_tires])

    base_stl = out_base / "wrangler_2022_2door_base.stl"
    stance_body.export(str(out_base / "stance_body.stl"))
    stance_rims.export(str(out_base / "stance_rims.stl"))
    stance_tires.export(str(out_base / "stance_tires.stl"))
    base_full.export(str(base_stl))

    tire_od_m = float(tire_fl.bounds[1, 2] - tire_fl.bounds[0, 2])
    tire_w_m = float(tire_fl.bounds[1, 1] - tire_fl.bounds[0, 1])
    rim_rad_m = 0.5 * float(rim_fl.bounds[1, 2] - rim_fl.bounds[0, 2])
    tires_meta = []
    for idx, tm in enumerate(four_tires):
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
    (out_base / "stance_meta.json").write_text(json.dumps(stance_meta, indent=2), encoding="utf-8")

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
        "base_part_id": "wrangler2022",
    }
    (out_base / "part_transform.json").write_text(json.dumps(identity_tf, indent=2), encoding="utf-8")

    print("[4/4] Rendering 4-view verification image...", flush=True)
    try:
        pv.start_xvfb()
    except Exception:
        pass
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, shape=(2, 2), window_size=(1400, 960))
    pl.set_background("#0b101b")

    def to_pv(tm: trimesh.Trimesh) -> pv.PolyData:
        f = np.hstack([np.full((len(tm.faces), 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
        return pv.PolyData(tm.vertices.astype(np.float32), f)

    pv_body = to_pv(stance_body)
    pv_rims = to_pv(stance_rims)
    pv_tires = to_pv(stance_tires)

    views = [
        ((0, 0), (-3.4, -4.0, 2.1), (2.0, 0.0, 0.90), "Front 3/4 (2022 Jeep Wrangler 2-Door)"),
        ((0, 1), (7.6, -4.0, 2.1), (2.0, 0.0, 0.90), "Rear 3/4 (Hardtop & Tailgate)"),
        ((1, 0), (2.0, -7.2, 0.92), (2.0, 0.0, 0.92), "Side Profile (2.46m WB & Ground Contact)"),
        ((1, 1), (-3.4, 0.0, 0.90), (2.0, 0.0, 0.90), "Front Elevation (7-Slot Grille & Flares)"),
    ]
    for (r, c), pos, foc, title in views:
        pl.subplot(r, c)
        pl.add_mesh(pv_body, color="#cbd5e1", smooth_shading=True, specular=0.25)
        pl.add_mesh(pv_rims, color="#94a3b8", smooth_shading=True, metallic=0.6, roughness=0.35)
        pl.add_mesh(pv_tires, color="#1e293b", smooth_shading=True, roughness=0.9)
        pl.add_text(title, font_size=10, color="#f8fafc")
        pl.camera_position = [pos, foc, (0, 0, 1)]

    preview_path = out_base / "preview_4view.png"
    pl.screenshot(str(preview_path))
    pl.close()

    print("\n=== 2022 JEEP WRANGLER 2-DOOR PACKAGE READY ===")
    print(f"  Base STL:     {base_stl} ({base_stl.stat().st_size / 1e6:.2f} MB, {len(base_full.faces):,d} tris)")
    print(f"  Full bounds:  min={base_full.bounds[0].round(4).tolist()}, max={base_full.bounds[1].round(4).tolist()}")
    print(f"  Extents [m]:  {(base_full.bounds[1] - base_full.bounds[0]).round(4).tolist()}")
    print(f"  Stance meta:  OD={stance_meta['stock_tire_od_in']}\" W={stance_meta['stock_tire_width_mm']}mm")
    print(f"  Preview PNG:  {preview_path}")


if __name__ == "__main__":
    main()
