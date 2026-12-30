#!/usr/bin/env python3
"""
Build full-scale canonical CFD-ready STLs (meters, +X nose->tail, Y centered, Z=0 ground)
for Batch 3 free community vehicles:
  1. 1939 Porsche Type 64 (Berlin-Rome Streamliner) — Louisdioramas (Cults3D)
  2. 1956 Porsche 356A Speedster — Louisdioramas (Cults3D, factory-accurate low windshield!)
  3. 1964 Porsche 911 (Type 901/F SWB) — Louisdioramas (Cults3D)
  4. Porsche 911 GT3 RS (992/991 Track Aero) — Community GT3RS.stl (already full-scale meters!)
  5. 1957 Willys Jeep Station Wagon (IKA Estanciera) — 2s3dprinting (Cults3D)

Registers all 5 base vehicles in /srv/cfd/cfd_studio.db and renders a 5x3 visual QA sheet
(/tmp/free_batch3/batch3_qa.png).
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

RAW_ROOT = Path("/tmp/free_batch3")
LIB_ROOT = Path("/srv/cfd/library")
DB_PATH = Path("/srv/cfd/cfd_studio.db")
QA_PNG = RAW_ROOT / "batch3_qa.png"


def pv_decimate(tm: trimesh.Trimesh, target_tris: int) -> trimesh.Trimesh:
    ntri = len(tm.faces)
    if ntri <= target_tris:
        return tm
    faces_pv = np.hstack([np.full((ntri, 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
    pd = pv.PolyData(tm.vertices.astype(np.float32), faces_pv)
    pd = pd.clean(tolerance=1e-5, lines_to_points=False, polys_to_lines=False)
    pd = pv.PolyData(pd.points, pd.faces).triangulate()
    red = max(0.05, min(0.96, 1.0 - (target_tris / max(pd.n_cells, 1))))
    dec = pd.decimate_pro(red, preserve_topology=False, boundary_vertex_deletion=True)
    dec = pv.PolyData(dec.points, dec.faces).triangulate()
    f = dec.faces.reshape(-1, 4)[:, 1:4]
    out = trimesh.Trimesh(vertices=np.asarray(dec.points, dtype=np.float64), faces=f, process=True)
    out.fix_normals()
    return out


def make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    b.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
    return b


def make_axle(x_m: float, z_m: float, half_track: float, r: float = 0.04) -> trimesh.Trimesh:
    a = trimesh.creation.cylinder(radius=r, height=2.0 * half_track, sections=14)
    a.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    a.apply_translation([x_m, 0.0, z_m])
    return a


def write_part(part_id: str, stl_name: str, mesh: trimesh.Trimesh) -> dict:
    out_dir = LIB_ROOT / part_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_stl = out_dir / stl_name
    mesh.export(str(out_stl))
    meta = {
        "unit_label": "m", "unit_scale": 1.0,
        "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
        "ground_clip_m": 0.0, "center_y": False, "shift_x_nose_to_zero": False,
        "origin_offset": [0.0, 0.0, 0.0], "auto_computed": True,
    }
    (out_dir / "part_transform.json").write_text(json.dumps(meta, indent=2))
    info = {
        "part_id": part_id, "stl_path": str(out_stl),
        "tris": int(len(mesh.faces)),
        "L": round(float(mesh.extents[0]), 4),
        "W": round(float(mesh.extents[1]), 4),
        "H": round(float(mesh.extents[2]), 4),
        "bmin": [round(float(x), 4) for x in mesh.bounds[0]],
        "bmax": [round(float(x), 4) for x in mesh.bounds[1]],
    }
    print(f"  BUILT {part_id:24s}: tris={info['tris']:,} L={info['L']}m W={info['W']}m H={info['H']}m z=[{info['bmin'][2]},{info['bmax'][2]}]", flush=True)
    return info


def build_type64() -> tuple[trimesh.Trimesh, dict]:
    print("[1/5] Building 1939 Porsche Type 64 (Berlin-Rome Streamliner)...", flush=True)
    d = RAW_ROOT / "porsche-type-64-193920200810-720-8hc2qt" / "Louisdioramas" / "porsche-type-64-1939"
    body_raw = trimesh.load(str(d / "Porsche_Type_64_1939.stl"), force="mesh")
    wh_raw = trimesh.load(str(d / "Nash_Ambassador_1950_Wheel.stl"), force="mesh")
    # Raw: X=[-43.62..+43.62] (NOSE at -43.62, TAIL at +43.62), Y=[-21..+17] (W=38), Z=[4..27] (H=23)
    # Real 1939 Porsche Type 64: L=4.28 m, W=1.60 m (body), H=1.22 m, WB=2.40 m (VW KdF platform!)
    S = 4.280 / float(body_raw.extents[0])
    v = body_raw.vertices.copy()
    y_mid = 0.5 * (body_raw.bounds[0, 1] + body_raw.bounds[1, 1])
    nx = (v[:, 0] - body_raw.bounds[0, 0]) * S
    ny = (v[:, 1] - y_mid) * S
    nz = (v[:, 2] - body_raw.bounds[0, 2]) * S
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces.copy(), process=True)
    body.fix_normals()
    # Lift body to 0.14 m ground clearance -> roof ~1.27 m
    body.apply_translation([0.0, 0.0, 0.14])
    floor = make_box(0.40, 3.80, -0.68, 0.68, 0.14, 0.21)

    # 4 narrow vintage tires tucked cleanly inside enclosed Type 64 wheel spats!
    wh1 = wh_raw.copy()
    wh1.apply_translation(-wh1.centroid)
    # Raw Nash wheel: X=width (7.33), Y=dia (25.13), Z=dia (25.13) -> rotate Z 90 deg so spin axis is Y
    wh1.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 0, 1]))
    wh1.apply_scale(0.620 / float(wh1.extents[2]))
    r_w = float(wh1.extents[2]) * 0.5
    z_axle = r_w - 0.008
    wheels = []
    # Front/rear arch centers along Type 64 (WB ~2.40 m: x=0.92 and x=3.32)
    for wx in (0.92, 3.32):
        for side in (-1.0, 1.0):
            wm = wh1.copy()
            wm.apply_translation([wx, side * 0.64, z_axle])
            wheels.append(wm)
        wheels.append(make_axle(wx, z_axle, 0.58, r=0.04))

    full = trimesh.util.concatenate([body, floor] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("porsche_type64_1939", "porsche_type64_1939_base.stl", full)
    return full, info


def build_356a_speedster_louis() -> tuple[trimesh.Trimesh, dict]:
    print("[2/5] Building 1956 Porsche 356A Speedster (Louisdioramas)...", flush=True)
    d = RAW_ROOT / "porsche-356-a-speedster-195620200605-1-m8c371" / "Louisdioramas" / "porsche-356-a-speedster-1956"
    body_raw = trimesh.load(str(d / "Porsche_356_Speedster.stl"), force="mesh")
    wh_raw = trimesh.load(str(d / "Porsche_356_Wheel.stl"), force="mesh")
    # Raw: X=[-75..+75] (TAIL at -75, NOSE at +75 -> flip X!), Y=[-32.25..+32.33], Z=[4.57..46.68]
    S = 3.950 / float(body_raw.extents[0])  # factory 1956 356A Speedster length = 3.950 m
    v = body_raw.vertices.copy()
    y_mid = 0.5 * (body_raw.bounds[0, 1] + body_raw.bounds[1, 1])
    nx = (body_raw.bounds[1, 0] - v[:, 0]) * S
    ny = (v[:, 1] - y_mid) * S
    nz = (v[:, 2] - body_raw.bounds[0, 2]) * S
    # det([[-1,0,0],[0,1,0],[0,0,1]]) = -1 -> flip winding
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces[:, ::-1].copy(), process=True)
    body.fix_normals()
    body.apply_translation([0.0, 0.0, 0.14])  # real 356A Speedster roof/windshield = ~1.25 m!
    floor = make_box(0.45, 3.55, -0.66, 0.66, 0.14, 0.21)

    wh1 = pv_decimate(wh_raw, 4000)
    wh1.apply_translation(-wh1.centroid)
    wh1.apply_scale(0.625 / float(wh1.extents[0]))
    wh1.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    r_w = float(wh1.extents[2]) * 0.5
    z_axle = r_w - 0.008
    wheels = []
    # Exact 356A Speedster arch centers (WB = 2.10 m -> front 0.90 m, rear 3.00 m)
    for wx in (0.90, 3.00):
        for side in (-1.0, 1.0):
            wm = wh1.copy()
            if side > 0:
                wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            wm.apply_translation([wx, side * 0.69, z_axle])
            wheels.append(wm)
        wheels.append(make_axle(wx, z_axle, 0.61, r=0.04))

    full = trimesh.util.concatenate([body, floor] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("porsche_356a_speedster", "porsche_356a_speedster_base.stl", full)
    return full, info


def build_911_1964() -> tuple[trimesh.Trimesh, dict]:
    print("[3/5] Building 1964 Porsche 911 (Type 901/F SWB, Louisdioramas)...", flush=True)
    d = RAW_ROOT / "porsche-911-type-901-type-f-1963-7320200605-1-tmj041" / "Louisdioramas" / "porsche-911-type-901-type-f-1963-73"
    body_raw = trimesh.load(str(d / "Porsche_911_1964.stl"), force="mesh")
    wh_raw = trimesh.load(str(d / "Porsche_911_Wheel.stl"), force="mesh")
    # Raw: Y=[-250..+250] (NOSE at -250, TAIL at +250), X=[-106.39..+106.39], Z=[13.99..151.49]
    S = 4.163 / float(body_raw.extents[1])  # factory 1964 Porsche 911 SWB length = 4.163 m
    v = body_raw.vertices.copy()
    x_mid = 0.5 * (body_raw.bounds[0, 0] + body_raw.bounds[1, 0])
    nx = (v[:, 1] - body_raw.bounds[0, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - body_raw.bounds[0, 2]) * S
    # det([[0,1,0],[1,0,0],[0,0,1]]) = -1 -> flip winding
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces[:, ::-1].copy(), process=True)
    body.fix_normals()
    body = pv_decimate(body, 130000)
    body.apply_translation([0.0, 0.0, 0.16])  # roof hits ~1.31 m!
    floor = make_box(0.45, 3.70, -0.66, 0.66, 0.16, 0.23)

    wh1 = pv_decimate(wh_raw, 4000)
    wh1.apply_translation(-wh1.centroid)
    wh1.apply_scale(0.630 / float(wh1.extents[0]))
    wh1.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    r_w = float(wh1.extents[2]) * 0.5
    z_axle = r_w - 0.008
    wheels = []
    # Exact 1964 911 SWB arches (WB = 2.211 m -> front 0.90 m, rear 3.11 m)
    for wx in (0.90, 3.11):
        for side in (-1.0, 1.0):
            wm = wh1.copy()
            if side > 0:
                wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            wm.apply_translation([wx, side * 0.72, z_axle])
            wheels.append(wm)
        wheels.append(make_axle(wx, z_axle, 0.63, r=0.04))

    full = trimesh.util.concatenate([body, floor] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("porsche_911_1964", "porsche_911_1964_base.stl", full)
    return full, info


def build_gt3rs() -> tuple[trimesh.Trimesh, dict]:
    print("[4/5] Building Porsche 911 GT3 RS (Track Aero Downforce Weapon)...", flush=True)
    m = trimesh.load(str(RAW_ROOT / "GT3RS.stl"), force="mesh")
    # Raw: ALREADY meters! Y=[-2.6..+1.95] (NOSE at -2.6, WING TAIL at +1.95), X=[-0.85..+1.12] (W=1.98), Z=[-0.03..+1.29]
    v = m.vertices.copy()
    x_mid = 0.5 * (m.bounds[0, 0] + m.bounds[1, 0])
    nx = v[:, 1] - m.bounds[0, 1]
    ny = v[:, 0] - x_mid
    nz = v[:, 2] - m.bounds[0, 2] - 0.008
    # det([[0,1,0],[1,0,0],[0,0,1]]) = -1 -> flip winding
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=m.faces[:, ::-1].copy(), process=True)
    out.fix_normals()
    info = write_part("porsche_911_gt3rs", "porsche_911_gt3rs_base.stl", out)
    return out, info


def build_willys_wagon_1957() -> tuple[trimesh.Trimesh, dict]:
    print("[5/5] Building 1957 Willys Jeep Station Wagon (IKA Estanciera)...", flush=True)
    d = RAW_ROOT / "ika-estanciera-1957-66-willys-jeep-station-wagon20231230-47034-42toy8" / "2s3dprinting" / "ika-estanciera-1957-66-willys-jeep-station-wagon"
    body_raw = trimesh.load(str(d / "Estanciera-Carroceria.stl"), force="mesh")
    rim_raw = trimesh.load(str(d / "Estanciera-Llanta.stl"), force="mesh")
    tire_raw = trimesh.load(str(d / "Estanciera-Neumatico.stl"), force="mesh")

    # Raw body: X=[118.02..160.46] (W=42.44), Y=[-14.66..+89.45] (TAIL at -14.66, GRILLE NOSE at +89.45!), Z=[0..37.34]
    S = 4.480 / float(body_raw.extents[1])  # factory 1957 Willys Jeep Station Wagon length = 4.480 m
    x_mid = 0.5 * (body_raw.bounds[0, 0] + body_raw.bounds[1, 0])
    v = body_raw.vertices.copy()
    nx = (body_raw.bounds[1, 1] - v[:, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - body_raw.bounds[0, 2]) * S
    # det([[0,-1,0],[1,0,0],[0,0,1]]) = +1 -> preserve winding!
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces.copy(), process=True)
    body.fix_normals()
    body = pv_decimate(body, 145000)
    body.apply_translation([0.0, 0.0, 0.28])  # classic Willys 4x4 ground clearance -> roof ~1.88 m!
    floor = make_box(0.45, 4.10, -0.74, 0.74, 0.28, 0.36)

    # Combine authentic Willys rim + tire (spin axis raw X -> canonical Y via +90 deg around Z!)
    r_c = pv_decimate(rim_raw, 3000)
    t_c = tire_raw.copy()
    r_c.apply_translation(-r_c.centroid)
    t_c.apply_translation(-t_c.centroid)
    w_one = trimesh.util.concatenate([t_c, r_c])
    w_one.apply_scale(S)
    w_one.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 0, 1]))
    r_w = float(w_one.extents[2]) * 0.5  # ~0.383 m (30.1" vintage off-road tire!)
    z_axle = r_w - 0.008

    # Measure front & rear wheel arch centers on canonical Willys body (factory WB = 2.654 m / 104.5"!)
    # From inspect Row 2: grille nose at y=89.45, front arch at y~71 (dx=18.5*S=0.79m), rear arch at y~9 (dx=80.5*S=3.46m -> WB=2.67m!)
    wheels = []
    for wx in (0.80, 3.46):
        for side in (-1.0, 1.0):
            wm = w_one.copy()
            if side > 0:
                wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            wm.apply_translation([wx, side * 0.76, z_axle])
            wheels.append(wm)
        wheels.append(make_axle(wx, z_axle, 0.68, r=0.055))

    full = trimesh.util.concatenate([body, floor] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("willys_wagon_1957", "willys_wagon_1957_base.stl", full)
    return full, info


def register_in_db(base_records: list[dict]) -> None:
    conn = sqlite3.connect(str(DB_PATH))
    for p in base_records:
        stl_p = p["stl_path"]
        fname = os.path.basename(stl_p)
        conn.execute(
            """
            INSERT OR REPLACE INTO parts
            (id, name, slug, role, category, original_filename, raw_path, stl_path, notes, stats_json, created_at)
            VALUES (?, ?, ?, 'base', 'base', ?, ?, ?, '', ?, datetime('now'))
            """,
            (p["id"], p["name"], p["id"], fname, stl_p, stl_p, json.dumps(p["stats"])),
        )
    conn.commit()
    conn.close()
    print(f"Registered {len(base_records)} Batch 3 base vehicles in {DB_PATH}", flush=True)


def render_qa(built: list[tuple[str, trimesh.Trimesh, dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(built), 3, figsize=(16, 3.3 * len(built)), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for row, (title, m, info) in enumerate(built):
        v = m.vertices[::max(1, len(m.vertices) // 28000)]
        for col, (a, b, lbl) in enumerate([
            (v[:, 0], v[:, 2], f"{title}\nSide (L={info['L']}m, H={info['H']}m, {info['tris']:,} tris)"),
            (v[:, 0], v[:, 1], f"Top Plan (W={info['W']}m)"),
            (v[:, 1], v[:, 2], "Front View (Y vs Z)"),
        ]):
            ax = axes[row, col]
            ax.set_facecolor("#1e293b")
            ax.scatter(a, b, s=0.45, c="#38bdf8", alpha=0.65, rasterized=True)
            if col in (0, 2):
                ax.axhline(0.0, color="#f59e0b", lw=1.0, alpha=0.85)
            ax.set_aspect("equal")
            ax.tick_params(colors="#94a3b8", labelsize=7)
            ax.set_title(lbl, color="white", fontsize=8.5, loc="left")
    plt.tight_layout()
    fig.savefig(str(QA_PNG), facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"SAVED QA SHEET: {QA_PNG}", flush=True)


def main() -> None:
    built = []
    base_records = []
    specs = [
        ("porsche_type64_1939", "1939 Porsche Type 64 (Berlin-Rome)", build_type64),
        ("porsche_356a_speedster", "1956 Porsche 356A Speedster", build_356a_speedster_louis),
        ("porsche_911_1964", "1964 Porsche 911 (Type 901/F)", build_911_1964),
        ("porsche_911_gt3rs", "Porsche 911 GT3 RS", build_gt3rs),
        ("willys_wagon_1957", "1957 Willys Jeep Station Wagon (Estanciera)", build_willys_wagon_1957),
    ]
    for vid, title, fn in specs:
        m, info = fn()
        built.append((title, m, info))
        base_records.append({
            "id": vid, "name": title, "stl_path": info["stl_path"],
            "stats": {
                "vehicle_id": vid, "triangles": info["tris"],
                "bounds_min": info["bmin"], "bounds_max": info["bmax"],
                "extents": [info["L"], info["W"], info["H"]],
            },
        })
    register_in_db(base_records)
    render_qa(built)


if __name__ == "__main__":
    main()
