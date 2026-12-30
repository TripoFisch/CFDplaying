#!/usr/bin/env python3
"""
Build full-scale canonical CFD-ready STLs (meters, +X nose->tail, Y centered, Z=0 ground)
for Batch 4 free community Porsche vehicles (all 6 verified against Porsche factory specs!):
  1. 2021 Porsche Panamera (971 Sport Sedan) — Community Panamera.stl
  2. 2022 Porsche Macan GTS (Sport Crossover SUV) — Community MacanGTS.stl
  3. RWB Porsche 911 Widebody (Bi-Plane Wing & Canards) — cttdrn2 (Cults3D)
  4. 1964 Porsche 904 Carrera GTS (Mid-Engine Le Mans Icon) — Louisdioramas (Cults3D)
  5. 1967 Porsche 910 Bergspyder (Hillclimb Prototype) — Louisdioramas (Cults3D)
  6. 1973 Porsche 911 Carrera 2.7 RS (Factory Ducktail) — Louisdioramas (Cults3D)

Registers all 6 in /srv/cfd/cfd_studio.db and renders a 6x3 visual QA sheet
(/tmp/free_batch4/batch4_qa.png).
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

RAW_ROOT = Path("/tmp/free_batch4")
LIB_ROOT = Path("/srv/cfd/library")
DB_PATH = Path("/srv/cfd/cfd_studio.db")
QA_PNG = RAW_ROOT / "batch4_qa.png"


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


def build_panamera() -> tuple[trimesh.Trimesh, dict]:
    print("[1/6] Building 2021 Porsche Panamera (971 Sport Sedan)...", flush=True)
    m = trimesh.load(str(RAW_ROOT / "Panamera.stl"), force="mesh")
    # Raw: X=width [0..200.42], Y=length [-0.83..467.65] (NOSE at -0.83, TAIL at 467.65), Z=height [0..130.41]
    S = 5.049 / float(m.extents[1])  # factory 971 Porsche Panamera length = 5.049 m
    x_mid = 0.5 * (m.bounds[0, 0] + m.bounds[1, 0])
    v = m.vertices.copy()
    nx = (v[:, 1] - m.bounds[0, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - m.bounds[0, 2]) * S - 0.008
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=m.faces[:, ::-1].copy(), process=True)
    out.fix_normals()
    out = pv_decimate(out, 145000)
    info = write_part("porsche_panamera", "porsche_panamera_base.stl", out)
    return out, info


def build_macan_gts() -> tuple[trimesh.Trimesh, dict]:
    print("[2/6] Building 2022 Porsche Macan GTS...", flush=True)
    m = trimesh.load(str(RAW_ROOT / "MacanGTS.stl"), force="mesh")
    # Raw: X=width [0..67.7], Y=length [0..155.73] (NOSE at 0, TAIL at 155.73), Z=height [0..52.23]
    S = 4.726 / float(m.extents[1])  # factory Porsche Macan GTS length = 4.726 m
    x_mid = 0.5 * (m.bounds[0, 0] + m.bounds[1, 0])
    v = m.vertices.copy()
    nx = (v[:, 1] - m.bounds[0, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - m.bounds[0, 2]) * S - 0.008
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=m.faces[:, ::-1].copy(), process=True)
    out.fix_normals()
    out = pv_decimate(out, 155000)
    info = write_part("porsche_macan_gts", "porsche_macan_gts_base.stl", out)
    return out, info


def build_rwb_911() -> tuple[trimesh.Trimesh, dict]:
    print("[3/6] Building RWB Porsche 911 Widebody (Bi-Plane Wing & Canards)...", flush=True)
    d = RAW_ROOT / "cttdrn2-6e2a20211129-9271-19w3f9i" / "cttdrn2" / "cttdrn2-6e2a"
    m = trimesh.load(str(d / "rwb_911_all.stl"), force="mesh")
    # Raw: ALREADY full-scale meters! X=[-2.13..+2.13] (NOSE at -2.13, WING TAIL at +2.13), Y=[-0.94..+0.94], Z=[0.01..1.28]
    y_mid = 0.5 * (m.bounds[0, 1] + m.bounds[1, 1])
    m.apply_translation([-float(m.bounds[0, 0]), -y_mid, -float(m.bounds[0, 2]) - 0.008])
    m.fix_normals()
    info = write_part("porsche_911_rwb", "porsche_911_rwb_base.stl", m)
    return m, info


def build_904_gts() -> tuple[trimesh.Trimesh, dict]:
    print("[4/6] Building 1964 Porsche 904 Carrera GTS...", flush=True)
    d = RAW_ROOT / "porsche-904-carrera-gts-196420200605-1-3au8wu" / "Louisdioramas" / "porsche-904-carrera-gts-1964"
    body_raw = trimesh.load(str(d / "Porsche_904_Carrera_GTS.stl"), force="mesh")
    wh_raw = trimesh.load(str(d / "Porsche_911_Wheel_2.stl"), force="mesh")
    # Raw: Y=[-250..+250] (NOSE at -250, KAMM TAIL at +250), X=[-95.93..+95.93], Z=[16.51..131.56]
    S = 4.090 / float(body_raw.extents[1])  # factory 1964 Porsche 904 Carrera GTS = 4.090 m
    x_mid = 0.5 * (body_raw.bounds[0, 0] + body_raw.bounds[1, 0])
    v = body_raw.vertices.copy()
    nx = (v[:, 1] - body_raw.bounds[0, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - body_raw.bounds[0, 2]) * S
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces[:, ::-1].copy(), process=True)
    body.fix_normals()
    body.apply_translation([0.0, 0.0, 0.12])  # ultra-low 1.06 m race coupe roof!
    floor = make_box(0.42, 3.65, -0.64, 0.64, 0.12, 0.18)

    wh1 = pv_decimate(wh_raw, 4000)
    wh1.apply_translation(-wh1.centroid)
    wh1.apply_scale(0.600 / float(wh1.extents[0]))  # 23.6" 1964 race tire
    wh1.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    r_w = float(wh1.extents[2]) * 0.5
    z_axle = r_w - 0.008
    wheels = []
    # Factory 904 GTS WB = 2.300 m -> front 0.96 m, rear 3.26 m!
    for wx in (0.96, 3.26):
        for side in (-1.0, 1.0):
            wm = wh1.copy()
            if side > 0:
                wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            wm.apply_translation([wx, side * 0.66, z_axle])
            wheels.append(wm)
        wheels.append(make_axle(wx, z_axle, 0.58, r=0.04))

    full = trimesh.util.concatenate([body, floor] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("porsche_904_gts", "porsche_904_gts_base.stl", full)
    return full, info


def build_910_bergspyder() -> tuple[trimesh.Trimesh, dict]:
    print("[5/6] Building 1967 Porsche 910 Bergspyder (Hillclimb Prototype)...", flush=True)
    d = RAW_ROOT / "porsche-910-bergspyder-196720200605-1-1cvielo" / "Louisdioramas" / "porsche-910-bergspyder-1967"
    body_raw = trimesh.load(str(d / "Porsche_910_Bergspyder_1967.stl"), force="mesh")
    wh_raw = trimesh.load(str(d / "Porsche_910_Wheel.stl"), force="mesh")
    # Raw: Y=[-250..+250] (TAIL at -250, POINTED NOSE at +250 -> flip Y!), X=[-109.91..+109.91], Z=[18.2..117.64]
    S = 4.113 / float(body_raw.extents[1])  # factory 1967 Porsche 910 Bergspyder = 4.113 m
    x_mid = 0.5 * (body_raw.bounds[0, 0] + body_raw.bounds[1, 0])
    v = body_raw.vertices.copy()
    nx = (body_raw.bounds[1, 1] - v[:, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - body_raw.bounds[0, 2]) * S
    # det([[0,-1,0],[1,0,0],[0,0,1]]) = +1 -> preserve winding!
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces.copy(), process=True)
    body.fix_normals()
    body.apply_translation([0.0, 0.0, 0.10])  # ultra-low 0.91 m hillclimb prototype!
    floor = make_box(0.45, 3.65, -0.70, 0.70, 0.10, 0.16)

    # Raw Porsche_910_Wheel: X=width (255), Y=dia (571.6), Z=dia (571.6) -> rotate Z 90 deg so spin axis is Y
    wh1 = wh_raw.copy()
    wh1.apply_translation(-wh1.centroid)
    wh1.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 0, 1]))
    wh1.apply_scale(0.560 / float(wh1.extents[2]))  # 13" Porsche 910 magnesium race wheels (~22" OD)
    r_w = float(wh1.extents[2]) * 0.5
    z_axle = r_w - 0.008
    wheels = []
    # Factory 910 WB = 2.300 m -> front 0.95 m, rear 3.25 m!
    for wx, y_tr in [(0.95, 0.72), (3.25, 0.74)]:
        for side in (-1.0, 1.0):
            wm = wh1.copy()
            if side > 0:
                wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            wm.apply_translation([wx, side * y_tr, z_axle])
            wheels.append(wm)
        wheels.append(make_axle(wx, z_axle, y_tr - 0.08, r=0.04))

    full = trimesh.util.concatenate([body, floor] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("porsche_910_1967", "porsche_910_1967_base.stl", full)
    return full, info


def build_911_rs_1973() -> tuple[trimesh.Trimesh, dict]:
    print("[6/6] Building 1973 Porsche 911 Carrera 2.7 RS (Factory Ducktail, Louisdioramas)...", flush=True)
    d = RAW_ROOT / "porsche-911-2-7-rs-197320200605-1-10b0d5q" / "Louisdioramas" / "porsche-911-2-7-rs-1973"
    body_raw = trimesh.load(str(d / "Porsche_911_2.7_RS_1973.stl"), force="mesh")
    wh_raw = trimesh.load(str(d / "Porsche_911_Wheel_1.stl"), force="mesh")
    # Raw: X=[-250..+250] (NOSE at -250, DUCKTAIL at +250), Y=[-98.23..+98.23], Z=[12.55..148.98]
    S = 4.147 / float(body_raw.extents[0])  # factory 1973 911 Carrera 2.7 RS = 4.147 m
    y_mid = 0.5 * (body_raw.bounds[0, 1] + body_raw.bounds[1, 1])
    v = body_raw.vertices.copy()
    nx = (v[:, 0] - body_raw.bounds[0, 0]) * S
    ny = (v[:, 1] - y_mid) * S
    nz = (v[:, 2] - body_raw.bounds[0, 2]) * S
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces.copy(), process=True)
    body.fix_normals()
    body.apply_translation([0.0, 0.0, 0.16])  # roof ~1.30 m!
    floor = make_box(0.45, 3.70, -0.66, 0.66, 0.16, 0.23)

    wh1 = wh_raw.copy()
    wh1.apply_translation(-wh1.centroid)
    wh1.apply_scale(0.625 / float(wh1.extents[0]))
    wh1.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    r_w = float(wh1.extents[2]) * 0.5
    z_axle = r_w - 0.008
    wheels = []
    # Factory 1973 911 LWB = 2.271 m -> front 0.88 m, rear 3.15 m!
    for wx in (0.88, 3.15):
        for side in (-1.0, 1.0):
            wm = wh1.copy()
            if side > 0:
                wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            wm.apply_translation([wx, side * 0.69, z_axle])
            wheels.append(wm)
        wheels.append(make_axle(wx, z_axle, 0.60, r=0.04))

    full = trimesh.util.concatenate([body, floor] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("porsche_911_rs_1973", "porsche_911_rs_1973_base.stl", full)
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
    print(f"Registered {len(base_records)} Batch 4 base vehicles in {DB_PATH}", flush=True)


def render_qa(built: list[tuple[str, trimesh.Trimesh, dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(built), 3, figsize=(16, 3.2 * len(built)), dpi=130)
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
        ("porsche_panamera", "2021 Porsche Panamera (971)", build_panamera),
        ("porsche_macan_gts", "2022 Porsche Macan GTS", build_macan_gts),
        ("porsche_911_rwb", "RWB Porsche 911 Widebody", build_rwb_911),
        ("porsche_904_gts", "1964 Porsche 904 Carrera GTS", build_904_gts),
        ("porsche_910_1967", "1967 Porsche 910 Bergspyder", build_910_bergspyder),
        ("porsche_911_rs_1973", "1973 Porsche 911 Carrera 2.7 RS (Ducktail)", build_911_rs_1973),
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
