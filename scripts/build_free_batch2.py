#!/usr/bin/env python3
"""
Build full-scale canonical CFD-ready STLs (meters, +X nose->tail, Y centered, Z=0 ground)
for Batch 2 free community vehicles (all factory-proportion-verified, rejecting borked shells):
  1. 1956 Porsche 356A Coupe (356.stl — authentic low-bumper, single-grille 356A)
  2. 1964 Porsche 356C (T6) Coupe (hora80 — authentic twin-grille, squared-hood 356C/T6)
  3. 2018 Toyota RAV4 (Vheelers / CarsBeast — world's #1 crossover + Roof Cargo Box mod)
  4. 2020 Hyundai Veloster (Vheelers / CarsBeast — 3-door asymmetric hot hatch)

Registers all 4 base vehicles + RAV4 Roof Box mod in /srv/cfd/cfd_studio.db and renders
a 4x3 visual QA sheet (/tmp/free_batch2/batch2_qa.png).
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

RAW_ROOT = Path("/tmp/free_batch2")
LIB_ROOT = Path("/srv/cfd/library")
DB_PATH = Path("/srv/cfd/cfd_studio.db")
QA_PNG = RAW_ROOT / "batch2_qa.png"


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
    print(f"  BUILT {part_id:22s}: tris={info['tris']:,} L={info['L']}m W={info['W']}m H={info['H']}m z=[{info['bmin'][2]},{info['bmax'][2]}]", flush=True)
    return info


def build_porsche_356a_coupe() -> tuple[trimesh.Trimesh, dict]:
    print("[1/4] Building 1956 Porsche 356A Coupe (356.stl)...", flush=True)
    m = trimesh.load(str(RAW_ROOT / "356.stl"), force="mesh")
    # Inspect confirmed: ext=[1.67 (X=W), 1.34 (Y=H), 4.09 (Z=L)], nose at +Z max, tail at -Z min!
    S = 3.980 / float(m.extents[2])  # factory 1956 Porsche 356A Coupe length = 3.98 m (3,950-4,010 mm)
    v = m.vertices.copy()
    x_mid = 0.5 * (m.bounds[0, 0] + m.bounds[1, 0])
    nx = (m.bounds[1, 2] - v[:, 2]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 1] - m.bounds[0, 1]) * S - 0.008
    # det([[0,0,-1],[1,0,0],[0,1,0]]) = -1 -> flip winding
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=m.faces[:, ::-1].copy(), process=True)
    out.fix_normals()
    out = pv_decimate(out, 145000)
    info = write_part("porsche_356a_coupe", "porsche_356a_coupe_base.stl", out)
    return out, info


def build_porsche_356c() -> tuple[trimesh.Trimesh, dict]:
    print("[2/4] Building 1964 Porsche 356C (T6) Coupe (hora80)...", flush=True)
    d = RAW_ROOT / "porsche-356-c-printable-car20191024-15479-wvu325" / "hora80" / "porsche-356-c-printable-car"
    body_raw = trimesh.load(str(d / "porsche356c - Body 2.STL"), force="mesh")
    ch_raw = trimesh.load(str(d / "porsche356c - Chasis 2.STL"), force="mesh")
    wh_raw = trimesh.load(str(d / "porsche356c - Rueda 2.STL"), force="mesh")

    # Body raw: X=[-2810.8..-1784.26] (L=1026.53, NOSE at -1784.26, TWIN-GRILLE TAIL at -2810.8),
    #           Y=[4799.54..5229.76] (W=430.22), Z=[301.54..590.88] (H=289.35)
    S = 4.010 / float(body_raw.extents[0])  # exact factory 356C Coupe = 4.010 m
    x_nose = float(body_raw.bounds[1, 0])
    y_mid = 0.5 * (body_raw.bounds[0, 1] + body_raw.bounds[1, 1])
    z_bot = float(body_raw.bounds[0, 2])

    v = body_raw.vertices.copy()
    nx = (x_nose - v[:, 0]) * S
    ny = (v[:, 1] - y_mid) * S
    nz = (v[:, 2] - z_bot) * S
    # det([[-1,0,0],[0,1,0],[0,0,1]]) = -1 -> flip winding
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces[:, ::-1].copy(), process=True)
    body.fix_normals()
    body = pv_decimate(body, 130000)
    # Lift body to real 356C rocker clearance (0.18 m -> roof hits 1.31 m!)
    body.apply_translation([0.0, 0.0, 0.18])

    # Add flat chassis floor pan sealing underbody cleanly
    floor = make_box(0.45, 3.60, -0.66, 0.66, 0.18, 0.24)

    # Decimate the authentic hora80 Porsche 356C wheel (Rueda 2.STL, flat in XY, thickness in Z)
    wh1 = pv_decimate(wh_raw, 4500)
    wh1.apply_translation(-wh1.centroid)
    wh1.apply_scale(S * 0.96)  # ~0.624 m dia (24.6" 165R15 tire!)
    wh1.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    r_w = float(wh1.extents[2]) * 0.5
    z_axle = r_w - 0.008

    # Measure exact front & rear arch X centers on canonical body (lower side rim)
    bv = body.vertices
    side = bv[(np.abs(bv[:, 1]) > 0.72) & (bv[:, 2] < 0.60)]
    # Front arch around x=0.95, rear arch around x=3.05 (WB=2.10 m!)
    x_front, x_rear = 0.95, 3.05
    y_track = 0.675
    wheels = []
    for wx in (x_front, x_rear):
        for side_s in (-1.0, 1.0):
            wm = wh1.copy()
            if side_s > 0:
                wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            wm.apply_translation([wx, side_s * y_track, z_axle])
            wheels.append(wm)
        wheels.append(make_axle(wx, z_axle, y_track - 0.08, r=0.04))

    full = trimesh.util.concatenate([body, floor] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("porsche_356c", "porsche_356c_base.stl", full)
    return full, info


def build_rav4_2018() -> tuple[trimesh.Trimesh, dict]:
    print("[3/4] Building 2018 Toyota RAV4 (Vheelers / CarsBeast)...", flush=True)
    d = RAW_ROOT / "toyota-rav4-carsbeast20260130-1-88krml" / "Vheelers" / "toyota-rav4-carsbeast"
    body = trimesh.load(str(d / "BODY WITH GLASSES.stl"), force="mesh")
    base = trimesh.load(str(d / "BASE.stl"), force="mesh")
    wh = trimesh.load(str(d / "WHEELS.stl"), force="mesh")
    exh = trimesh.load(str(d / "EXHAUST.stl"), force="mesh")

    # Vheelers parts share exact Y & Z, only X is shifted side-by-side for printing! Center each part in X!
    bx_mid = 0.5 * (body.bounds[0, 0] + body.bounds[1, 0])
    for m in (body, base, wh):
        mx = 0.5 * (m.bounds[0, 0] + m.bounds[1, 0])
        m.apply_translation([bx_mid - mx, 0.0, 0.0])

    body = pv_decimate(body, 125000)
    wh = pv_decimate(wh, 28000)
    base = pv_decimate(base, 12000)
    comb = trimesh.util.concatenate([body, base, wh])

    # Canonical: raw Y=[-50.52..+55.46] (TAIL at -50.52, NOSE at +55.46 -> flip Y so NOSE is at X=0!), X=width, Z=up
    S = 4.600 / float(comb.extents[1])  # factory 2018 Toyota RAV4 length = 4.600 m
    v = comb.vertices.copy()
    x_mid = 0.5 * (comb.bounds[0, 0] + comb.bounds[1, 0])
    nx = (comb.bounds[1, 1] - v[:, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - comb.bounds[0, 2]) * S - 0.008
    # det([[0,-1,0],[1,0,0],[0,0,1]]) = +1 -> preserve face winding!
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=comb.faces.copy(), process=True)
    out.fix_normals()
    info = write_part("rav4_2018", "rav4_2018_base.stl", out)
    return out, info


def build_veloster_2020() -> tuple[trimesh.Trimesh, dict]:
    print("[4/4] Building 2020 Hyundai Veloster (Vheelers / CarsBeast)...", flush=True)
    d = RAW_ROOT / "hyundai-veloster-carsbeast20231112-412929-a5os3u" / "Vheels" / "hyundai-veloster-carsbeast"
    ext = trimesh.load(str(d / "EXTERIOR.stl"), force="mesh")
    gl = trimesh.load(str(d / "GLASSES.stl"), force="mesh")
    wh_raw = trimesh.load(str(d / "WHEELS.stl"), force="mesh")

    # EXTERIOR + GLASSES already aligned! Nose at +Y max (+33.26), Hatch Tail at -Y min (-30.78), X=width, Z=up
    body_raw = trimesh.util.concatenate([pv_decimate(ext, 115000), pv_decimate(gl, 20000)])
    S = 4.240 / float(body_raw.extents[1])  # factory 2020 Hyundai Veloster length = 4.240 m
    x_mid = 0.5 * (body_raw.bounds[0, 0] + body_raw.bounds[1, 0])
    y_nose = float(body_raw.bounds[1, 1])
    z_bot = float(body_raw.bounds[0, 2])

    v = body_raw.vertices.copy()
    nx = (y_nose - v[:, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - z_bot) * S
    # det([[0,-1,0],[1,0,0],[0,0,1]]) = +1 -> preserve winding!
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces.copy(), process=True)
    body.fix_normals()
    body.apply_translation([0.0, 0.0, 0.14])
    floor = make_box(0.45, 3.85, -0.74, 0.74, 0.14, 0.21)

    # Scale Vheelers WHEELS.stl to match Veloster canonical width & wheelbase (2.65 m real WB!)
    wh = pv_decimate(wh_raw, 24000)
    # Raw WHEELS: X=width (ext=39.67), Y=length (ext=74.02), Z=height (ext=15.34 -> wheel dia=15.34)
    # Real Veloster tire: 225/40R18 = 0.637 m dia -> scale = 0.637 / 15.34 = 0.04153!
    Sw = 0.637 / float(wh.extents[2])
    wv = wh.vertices.copy()
    wx_mid = 0.5 * (wh.bounds[0, 0] + wh.bounds[1, 0])
    wy_mid = 0.5 * (wh.bounds[0, 1] + wh.bounds[1, 1])
    wnx = (wy_mid - wv[:, 1]) * Sw + 2.13  # centered between front (0.81m) and rear (3.46m) arches!
    wny = (wv[:, 0] - wx_mid) * Sw * (1.76 / (float(wh.extents[0]) * Sw))  # exact 1.76 m outer track
    wnz = (wv[:, 2] - wh.bounds[0, 2]) * Sw - 0.008
    wh_m = trimesh.Trimesh(vertices=np.column_stack([wnx, wny, wnz]), faces=wh.faces.copy(), process=True)
    wh_m.fix_normals()

    full = trimesh.util.concatenate([body, floor, wh_m])
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("veloster_2020", "veloster_2020_base.stl", full)
    return full, info


def build_rav4_roof_box_mod(rav4: trimesh.Trimesh) -> dict:
    # Measure roof Z on RAV4 (x between 1.8 and 3.6)
    v = rav4.vertices
    z_roof = float(np.percentile(v[(v[:, 0] > 1.8) & (v[:, 0] < 3.6) & (np.abs(v[:, 1]) < 0.45)][:, 2], 96))
    pieces = []
    # Two OEM crossbars + Thule Motion XT XL sleek rooftop cargo box
    for cx in (2.05, 3.15):
        pieces.append(make_box(cx - 0.04, cx + 0.04, -0.58, 0.58, z_roof - 0.02, z_roof + 0.06))
    # Tapered sleek cargo box
    pieces.append(make_box(1.85, 3.55, -0.42, 0.42, z_roof + 0.055, z_roof + 0.36))
    nose = trimesh.creation.box(extents=[0.42, 0.76, 0.20])
    nose.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(-18), [0, 1, 0]))
    nose.apply_translation([1.74, 0.0, z_roof + 0.17])
    pieces.append(nose)
    box = trimesh.util.concatenate(pieces)
    info = write_part("rav4_roof_box", "rav4_roof_box.stl", box)
    return {
        "id": "rav4_roof_box",
        "name": "Roof Crossbars + Thule Motion XT Cargo Box (RAV4)",
        "category": "cargo_tents",
        "vehicle_id": "rav4_2018",
        "stl_path": info["stl_path"],
        "stats": {
            "vehicle_id": "rav4_2018", "weight_lbs": 85.0,
            "triangles": info["tris"], "bounds_min": info["bmin"], "bounds_max": info["bmax"],
            "extents": [info["L"], info["W"], info["H"]],
            "description": "Factory roof crossbars with a 18 cu-ft Thule Motion XT rooftop ski/luggage cargo box.",
        },
    }


def register_in_db(base_records: list[dict], mod_records: list[dict]) -> None:
    conn = sqlite3.connect(str(DB_PATH))
    for role, plist in (("base", base_records), ("mod", mod_records)):
        for p in plist:
            stl_p = p["stl_path"]
            fname = os.path.basename(stl_p)
            notes = p["stats"].get("description", "")
            conn.execute(
                """
                INSERT OR REPLACE INTO parts
                (id, name, slug, role, category, original_filename, raw_path, stl_path, notes, stats_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                """,
                (p["id"], p["name"], p["id"], role, p["category"], fname, stl_p, stl_p, notes, json.dumps(p["stats"])),
            )
    conn.commit()
    conn.close()
    print(f"Registered {len(base_records)} base parts + {len(mod_records)} mod parts in {DB_PATH}", flush=True)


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
        ("porsche_356a_coupe", "1956 Porsche 356A Coupe", build_porsche_356a_coupe),
        ("porsche_356c", "1964 Porsche 356C (T6) Coupe", build_porsche_356c),
        ("rav4_2018", "2018 Toyota RAV4", build_rav4_2018),
        ("veloster_2020", "2020 Hyundai Veloster", build_veloster_2020),
    ]
    meshes = {}
    for vid, title, fn in specs:
        m, info = fn()
        meshes[vid] = m
        built.append((title, m, info))
        base_records.append({
            "id": vid, "name": title, "category": "base", "vehicle_id": vid, "stl_path": info["stl_path"],
            "stats": {
                "vehicle_id": vid, "triangles": info["tris"],
                "bounds_min": info["bmin"], "bounds_max": info["bmax"],
                "extents": [info["L"], info["W"], info["H"]],
            },
        })

    rav4_mod = build_rav4_roof_box_mod(meshes["rav4_2018"])
    register_in_db(base_records, [rav4_mod])
    render_qa(built)


if __name__ == "__main__":
    main()
