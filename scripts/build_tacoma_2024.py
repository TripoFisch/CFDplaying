#!/usr/bin/env python3
"""Assemble, align, decimate, and package the 2024 Toyota Tacoma TRD Sport (Double Cab, 5-ft Bed)
into CFD-ready canonical meter STLs with separated stance assets (body, 4 TRD Sport rims, 4 tires)
and toggleable OEM Front Chin Air Dam (1.stl).

Source model credit: https://cults3d.com/en/3d-model/game/toyota-tacoma-trd-sport-2024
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


SCALE = 0.008  # Exact 1:8 scale -> real-world meters (5.384m length = 212.0", 3.377m WB)
GROUND_CLIP_M = 0.010  # 10 mm tire contact patch flat spot on Z=0 (matches Ridgeline convention)

BODY_FILES = [
    "Cab.stl",
    "Bed 1.stl",
    "Bed 2.stl",
    "Bumper.stl",
    "Bumper 2.stl",
    "Grille 1.stl",
    "Headlight L.stl",
    "Headlight R.stl",
    "Fog light.stl",
    "Mirror L.stl",
    "Mirror R.stl",
    "Taillight L.stl",
    "Taillight R.stl",
    "Wiper L.stl",
    "Wiper R.stl",
    "W1.stl", "W2.stl", "W3.stl", "W4.stl", "W5.stl", "W6.stl", "W7.stl",
    "Chassis 1.stl", "Chassis 2.stl", "Chassis 3.stl", "Chassis 4.stl",
    "Chassis 5.stl", "Chassis 6.stl", "Chassis 7.stl", "Chassis 8.stl",
    "Chassis 9.stl", "Exhaust.stl",
]

AIR_DAM_FILE = "1.stl"
TIRE_FILE = "Wheel 3.stl"
RIM_FALLBACK_FILE = "Wheel 1.stl"
TRD_RIM_FILE = "TRD_Sport_Wheel_1_8.stl"


def extract_zips(main_zip: Path, wheel_zip: Path, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    needed = set(BODY_FILES + [AIR_DAM_FILE, TIRE_FILE, RIM_FALLBACK_FILE])
    with zipfile.ZipFile(main_zip) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            bn = os.path.basename(info.filename)
            if bn in needed:
                dst = raw_dir / bn
                if not dst.exists():
                    dst.write_bytes(zf.read(info))
    with zipfile.ZipFile(wheel_zip) as zf:
        for info in zf.infolist():
            if os.path.basename(info.filename) == "Wheel (1 8).stl":
                dst = raw_dir / TRD_RIM_FILE
                if not dst.exists():
                    dst.write_bytes(zf.read(info))


def pv_decimate_to_trimesh(tm: trimesh.Trimesh, target_tris: int) -> trimesh.Trimesh:
    ntri = len(tm.faces)
    if ntri <= target_tris:
        return tm
    faces_pv = np.hstack([np.full((ntri, 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
    pd = pv.PolyData(tm.vertices.astype(np.float32), faces_pv)
    pd = pd.clean(tolerance=1e-5, lines_to_points=False, polys_to_lines=False)
    # Strip any non-polygon lines/verts before decimate_pro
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
    m.faces = m.faces[:, [0, 2, 1]]  # Flip winding so outward normals are preserved
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-zip", required=True)
    ap.add_argument("--wheel-zip", required=True)
    ap.add_argument("--raw-dir", default="/tmp/tacoma_2024_raw")
    ap.add_argument("--out-base-dir", default="/srv/cfd/library/tacoma2024")
    ap.add_argument("--out-airdam-dir", default="/srv/cfd/library/tac24airdam")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_base = Path(args.out_base_dir)
    out_airdam = Path(args.out_airdam_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    out_airdam.mkdir(parents=True, exist_ok=True)

    print("[1/5] Extracting 1:8 Toyota Tacoma TRD Sport STLs...", flush=True)
    extract_zips(Path(args.main_zip), Path(args.wheel_zip), raw_dir)

    # Measure canonical alignment constants directly from raw 1:8 geometry
    cab = trimesh.load(str(raw_dir / "Cab.stl"), force="mesh")
    y0_raw = float(0.5 * (cab.bounds[0, 1] + cab.bounds[1, 1]))  # -3019.16 mm
    x_nose_raw = float(cab.bounds[0, 0])  # -201.0 mm

    # Front wheel hub & tire bottom
    tire_fl_raw = trimesh.load(str(raw_dir / TIRE_FILE), force="mesh")
    rim_ref_raw = trimesh.load(str(raw_dir / RIM_FALLBACK_FILE), force="mesh")
    trd_rim_raw = trimesh.load(str(raw_dir / TRD_RIM_FILE), force="mesh")

    hub_front_x = float(0.5 * (tire_fl_raw.bounds[0, 0] + tire_fl_raw.bounds[1, 0]))
    hub_front_z = float(0.5 * (tire_fl_raw.bounds[0, 2] + tire_fl_raw.bounds[1, 2]))
    z_tire_min_raw = float(tire_fl_raw.bounds[0, 2])  # lowest point of tire
    tire_y_center_raw = float(0.5 * (tire_fl_raw.bounds[0, 1] + tire_fl_raw.bounds[1, 1]))
    rim_ref_ctr = 0.5 * (rim_ref_raw.bounds[0] + rim_ref_raw.bounds[1])
    trd_rim_ctr = 0.5 * (trd_rim_raw.bounds[0] + trd_rim_raw.bounds[1])

    # Align TRD Sport rim directly onto Wheel 1's exact hub position inside the tire
    rim_fl_raw = trd_rim_raw.copy()
    rim_fl_raw.apply_translation(rim_ref_ctr - trd_rim_ctr)

    # Rear axle hub X from Chassis 4 outer axle ends
    ch4 = trimesh.load(str(raw_dir / "Chassis 4.stl"), force="mesh")
    outer_v = ch4.vertices[np.abs(ch4.vertices[:, 1] - y0_raw) > 85.0]
    hub_rear_x = float(0.5 * (outer_v[:, 0].min() + outer_v[:, 0].max()))
    hub_rear_z = hub_front_z  # Keep level on ground plane Z=0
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

    # [2/5] Decimate & assemble body + glass + chassis per-component (keeps sharp features like mirrors & grille!)
    print("[2/5] Decimating & assembling body, glass, and ladder chassis...", flush=True)
    body_parts = []
    # Assign generous triangle budgets per piece so small aero features stay razor sharp
    budget_map = {
        "Cab.stl": 95000,
        "Bed 1.stl": 48000,
        "Bed 2.stl": 18000,
        "Bumper.stl": 14000,
        "Bumper 2.stl": 5000,
        "Grille 1.stl": 22000,
        "Chassis 1.stl": 14000,
        "Chassis 2.stl": 7000,
        "Chassis 3.stl": 7000,
        "Chassis 4.stl": 14000,
        "Chassis 5.stl": 4000,
        "Chassis 6.stl": 3000,
        "Chassis 7.stl": 6000,
        "Chassis 8.stl": 4000,
        "Chassis 9.stl": 3000,
        "Exhaust.stl": 4000,
        "Mirror L.stl": 5000,
        "Mirror R.stl": 5000,
        "Taillight L.stl": 4000,
        "Taillight R.stl": 4000,
        "W1.stl": 5000,
    }
    for fn in BODY_FILES:
        p = raw_dir / fn
        if not p.exists():
            continue
        m = trimesh.load(str(p), force="mesh")
        m = to_canonical_meters(m)
        target = budget_map.get(fn, 3500)
        m_dec = pv_decimate_to_trimesh(m, target)
        print(f"  {fn:18s}: {len(m.faces):9,d} -> {len(m_dec.faces):7,d} tris", flush=True)
        body_parts.append(m_dec)

    stance_body = trimesh.util.concatenate(body_parts)
    print(f"  => stance_body: {len(stance_body.faces):,d} tris, bounds={stance_body.bounds.round(4).tolist()}", flush=True)

    # [3/5] Decimate single TRD Sport rim & tire, then place cleanly at all 4 hubs (FL, FR, RL, RR)
    print("[3/5] Building 4 TRD Sport rims & tires...", flush=True)
    tire_fl = pv_decimate_to_trimesh(to_canonical_meters(tire_fl_raw), 16000)
    rim_fl = pv_decimate_to_trimesh(to_canonical_meters(rim_fl_raw), 12000)
    print(f"  Single tire: {len(tire_fl.faces):,d} tris | Single TRD Sport rim: {len(rim_fl.faces):,d} tris", flush=True)

    dx_rear_m = dx_rear * SCALE
    # In canonical meters, FL (from raw y < y0_raw) is at -Y (Passenger Right) and mirrored is +Y (Driver Left)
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

    # [4/5] Build toggleable OEM Front Chin Air Dam (1.stl)
    print("[4/5] Building separate toggleable Toyota OEM Front Chin Air Dam (1.stl)...", flush=True)
    airdam_raw = trimesh.load(str(raw_dir / AIR_DAM_FILE), force="mesh")
    airdam = pv_decimate_to_trimesh(to_canonical_meters(airdam_raw), 10000)
    print(f"  => OEM Air Dam: {len(airdam.faces):,d} tris, bounds={airdam.bounds.round(4).tolist()}", flush=True)

    # Export binary STLs & metadata
    base_stl = out_base / "tacoma_2024_trd_sport_base.stl"
    stance_body.export(str(out_base / "stance_body.stl"))
    stance_rims.export(str(out_base / "stance_rims.stl"))
    stance_tires.export(str(out_base / "stance_tires.stl"))
    base_full.export(str(base_stl))

    airdam_stl = out_airdam / "tacoma_2024_oem_air_dam.stl"
    airdam.export(str(airdam_stl))

    # Build stance_meta.json matching Ridgeline schema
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

    # Identity canonical meters transform (no cm scaling / no 270° rotation!)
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
        "base_part_id": "tacoma2024",
    }
    (out_base / "part_transform.json").write_text(json.dumps(identity_tf, indent=2), encoding="utf-8")
    (out_airdam / "part_transform.json").write_text(json.dumps(identity_tf, indent=2), encoding="utf-8")

    # [5/5] Render 4-view verification image via PyVista (offscreen)
    print("[5/5] Rendering 4-view verification image...", flush=True)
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
    pv_dam = to_pv(airdam)

    views = [
        ((0, 0), (-3.8, -4.6, 2.2), (2.7, 0.0, 0.85), "Front 3/4 (Red = OEM Chin Air Dam)"),
        ((0, 1), (9.2, -4.6, 2.2), (2.7, 0.0, 0.85), "Rear 3/4 (5-ft Bed + TRD Sport Wheels)"),
        ((1, 0), (2.7, -8.5, 0.95), (2.7, 0.0, 0.95), "Side Profile (Exact Wheelbase & Ground Contact)"),
        ((1, 1), (-3.6, 0.0, 0.85), (2.7, 0.0, 0.85), "Front Elevation (Track & Chin Air Dam)"),
    ]
    for (r, c), pos, foc, title in views:
        pl.subplot(r, c)
        pl.add_mesh(pv_body, color="#cbd5e1", smooth_shading=True, specular=0.25)
        pl.add_mesh(pv_rims, color="#94a3b8", smooth_shading=True, metallic=0.6, roughness=0.35)
        pl.add_mesh(pv_tires, color="#1e293b", smooth_shading=True, roughness=0.9)
        pl.add_mesh(pv_dam, color="#ef4444", smooth_shading=True, specular=0.2)
        pl.add_text(title, font_size=10, color="#f8fafc")
        pl.camera_position = [pos, foc, (0, 0, 1)]

    preview_path = out_base / "preview_4view.png"
    pl.screenshot(str(preview_path))
    pl.close()

    print("\n=== 2024 TOYOTA TACOMA TRD SPORT PACKAGE READY ===")
    print(f"  Base STL:     {base_stl} ({base_stl.stat().st_size / 1e6:.2f} MB, {len(base_full.faces):,d} tris)")
    print(f"  Air Dam STL:  {airdam_stl} ({airdam_stl.stat().st_size / 1e6:.2f} MB, {len(airdam.faces):,d} tris)")
    print(f"  Full bounds:  min={base_full.bounds[0].round(4).tolist()}, max={base_full.bounds[1].round(4).tolist()}")
    print(f"  Extents [m]:  {(base_full.bounds[1] - base_full.bounds[0]).round(4).tolist()}")
    print(f"  Preview PNG:  {preview_path}")


if __name__ == "__main__":
    main()
