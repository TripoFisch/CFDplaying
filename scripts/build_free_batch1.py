#!/usr/bin/env python3
"""
Build full-scale canonical CFD-ready STLs (meters, +X nose->tail, Y centered, Z=0 ground)
for the 5 free community-sourced Printables vehicles:
  1. 2006 Mercedes-Benz Sprinter 2500 (158" WB High Roof) — Joce GRZ (CC BY-NC 4.0)
  2. 1961 Porsche 356B Coupe — Bazzar701 (CC BY-NC-ND 4.0, unedited shape)
  3. 1956 Porsche 356 Speedster Racing — Mirco Slepko (CC BY-NC 4.0)
  4. Porsche 911 Carrera Coupe — NaceBelehar (CC BY-NC 4.0)
  5. 1981 DeLorean DMC-12 — The Kit Card Guy / stunner2211 (CC BY-NC-SA 4.0)

Also renders a 5x3 visual QA contact sheet (/tmp/free_batch1/batch1_qa.png) so every
mesh can be verified free of sprue artifacts, properly oriented, and cleanly grounded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

RAW_ROOT = Path("/tmp/free_batch1")
LIB_ROOT = Path("/srv/cfd/library")
QA_PNG = RAW_ROOT / "batch1_qa.png"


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


def make_wheel_mesh(radius_m: float, width_m: float, segments: int = 36) -> trimesh.Trimesh:
    """Clean solid cylinder-with-beveled-shoulder tire+rim centered at origin, spin axis along Y."""
    # Build revolved profile along Y so it looks crisp in Three.js and meshes smoothly in OpenFOAM
    r_out = radius_m
    r_sh = radius_m * 0.93
    r_rim = radius_m * 0.62
    hw = width_m * 0.5
    hw_in = hw * 0.78
    # Simple solid cylinder + slightly recessed rim dish on outer/inner faces via trimesh union
    tire = trimesh.creation.cylinder(radius=r_out, height=width_m * 0.86, sections=segments)
    # Rotate cylinder from Z-axis to Y-axis
    R = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
    tire.apply_transform(R)
    sh = trimesh.creation.cylinder(radius=r_sh, height=width_m, sections=segments)
    sh.apply_transform(R)
    hub = trimesh.creation.cylinder(radius=r_rim, height=width_m * 1.01, sections=segments)
    hub.apply_transform(R)
    return trimesh.util.concatenate([tire, sh, hub])


def make_axle_tube(x_m: float, z_m: float, half_track_m: float, radius_m: float = 0.045) -> trimesh.Trimesh:
    ax = trimesh.creation.cylinder(radius=radius_m, height=2.0 * half_track_m, sections=16)
    ax.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    ax.apply_translation([x_m, 0.0, z_m])
    return ax


def write_part(part_id: str, stl_name: str, mesh: trimesh.Trimesh) -> dict:
    out_dir = LIB_ROOT / part_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_stl = out_dir / stl_name
    mesh.export(str(out_stl))
    meta = {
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
    }
    (out_dir / "part_transform.json").write_text(json.dumps(meta, indent=2))
    info = {
        "part_id": part_id,
        "stl_path": str(out_stl),
        "tris": int(len(mesh.faces)),
        "L": round(float(mesh.extents[0]), 4),
        "W": round(float(mesh.extents[1]), 4),
        "H": round(float(mesh.extents[2]), 4),
        "bmin": [round(float(x), 4) for x in mesh.bounds[0]],
        "bmax": [round(float(x), 4) for x in mesh.bounds[1]],
    }
    print(f"  BUILT {part_id}: tris={info['tris']:,} L={info['L']}m W={info['W']}m H={info['H']}m z=[{info['bmin'][2]},{info['bmax'][2]}]", flush=True)
    return info


def build_sprinter_2006() -> tuple[trimesh.Trimesh, dict]:
    print("[1/5] Building 2006 Mercedes-Benz Sprinter 2500 (158\" WB High Roof)...", flush=True)
    d = RAW_ROOT / "mercedes-benz-sprinter-van-187-scale-model_files"
    parts = []
    for fn in ["sprinter_mmu_body_color.stl", "sprinter_mmu_black.stl", "sprinter_mmu_red.stl", "sprinter_mmu_white.stl"]:
        m = trimesh.load(str(d / fn), force="mesh")
        c = m.triangles_center
        keep = np.where(c[:, 1] > -1.0)[0]
        if len(keep):
            parts.append(m.submesh([keep], append=True))
    body_raw = trimesh.util.concatenate(parts)

    # Canonical transform: raw X=width (mid=11.554), Y=nose(0)->tail(75.46), Z=bottom(0)->roof(26.79)
    S = 6.590 / 75.46  # exact 2006 T1N 158" WB High Roof length (6.590 m)
    v = body_raw.vertices.copy()
    nx = v[:, 1] * S
    ny = (v[:, 0] - 11.554) * S
    nz = v[:, 2] * S
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_raw.faces[:, ::-1].copy(), process=True)
    body.fix_normals()

    # Lift body to realistic Sprinter 2500 sill clearance (0.21 m) so roof hits ~2.55 m
    body.apply_translation([0.0, 0.0, 0.21])

    # Extract 1 actual Sprinter wheel from sprinter_wheels.stl and seat 4 upright wheels into arches!
    w_all = trimesh.load(str(d / "sprinter_wheels.stl"), force="mesh")
    wc = w_all.triangles_center
    w1 = w_all.submesh([np.where((wc[:, 0] < 9.2) & (wc[:, 1] < -12.0))[0]], append=True)
    # Center wheel at origin, scale to meters (dia ~0.742 m, width ~0.219 m), rotate spin axis Z -> Y
    w1.apply_translation(-w1.centroid)
    w1.apply_scale(S)
    w1.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    w_rad = float(w1.extents[2]) * 0.5  # ~0.371 m

    x_front = 12.10 * S  # ~1.057 m
    x_rear = 59.86 * S   # ~5.228 m
    y_track = 0.855      # outer tire face at ~0.965 m (flush inside 1.003 m half-width body)
    z_axle = w_rad - 0.010  # 10 mm contact patch flat at Z=0

    wheels = []
    for wx in (x_front, x_rear):
        for side in (-1.0, 1.0):
            wm = w1.copy()
            if side > 0:
                # flip outer face outward on +Y side
                wm.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            wm.apply_translation([wx, side * y_track, z_axle])
            wheels.append(wm)
        wheels.append(make_axle_tube(wx, z_axle, y_track - 0.06, radius_m=0.055))

    full = trimesh.util.concatenate([body] + wheels)
    # Normalize X nose=0, Z min=-0.008 (clean tire patch contact)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("sprinter_2006", "sprinter_2006_base.stl", full)
    return full, info


def build_porsche_356b() -> tuple[trimesh.Trimesh, dict]:
    print("[2/5] Building 1961 Porsche 356B Coupe (Bazzar701)...", flush=True)
    m = trimesh.load(str(RAW_ROOT / "356_tiny_coupe" / "porsche356.stl"), force="mesh")
    # Raw: X=width [0..18.0], Y=length [0..43.39] (nose at 0, tail at 43.39), Z=height [0..14.22]
    S = 4.010 / float(m.extents[1])  # real 1961 Porsche 356B Coupe length = 4.010 m
    y_mid = 0.5 * (m.bounds[0, 0] + m.bounds[1, 0])
    v = m.vertices.copy()
    nx = (v[:, 1] - m.bounds[0, 1]) * S
    ny = (v[:, 0] - y_mid) * S
    nz = (v[:, 2] - m.bounds[0, 2]) * S - 0.008
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=m.faces[:, ::-1].copy(), process=True)
    out.fix_normals()
    out = pv_decimate(out, 140000)
    info = write_part("porsche_356b", "porsche_356b_base.stl", out)
    return out, info


def build_porsche_356a_speedster() -> tuple[trimesh.Trimesh, dict]:
    print("[3b/6] Building 1956 Porsche 356A Speedster (Michael Dasaro / Tini1)...", flush=True)
    m = trimesh.load(str(RAW_ROOT / "356_pip_speedster" / "porsche356done.stl"), force="mesh")
    # Raw from p356_compare: ext=[94.04 (L), 33.91 (H), 41.69 (W)] -> L_axis=0 [-65.73..28.31], H_axis=1 [-11.93..21.99], W_axis=2 [0..41.69]
    # Look at p356_compare.png Row 3: windshield is left of center (around x=-35), nose is at x=-65.73, tail at x=+28.31!
    S = 3.950 / float(m.extents[0])  # real 1956 356A Speedster length = 3.950 m
    w_mid = 0.5 * (m.bounds[0, 2] + m.bounds[1, 2])
    v = m.vertices.copy()
    nx = (v[:, 0] - m.bounds[0, 0]) * S
    ny = (v[:, 2] - w_mid) * S
    nz = (v[:, 1] - m.bounds[0, 1]) * S - 0.008
    # det([[1,0,0],[0,0,1],[0,1,0]]) = -1 -> flip winding
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=m.faces[:, ::-1].copy(), process=True)
    out.fix_normals()
    out = pv_decimate(out, 110000)
    info = write_part("porsche_356a_speedster", "porsche_356a_speedster_base.stl", out)
    return out, info


def build_porsche_356_racing() -> tuple[trimesh.Trimesh, dict]:
    print("[3/5] Building 1956 Porsche 356 Speedster Racing (Mirco Slepko)...", flush=True)
    m = trimesh.load(str(RAW_ROOT / "356_racing" / "model.stl"), force="mesh")
    # Raw: X=width [-285.16..279.06], Y=length [-562.51..537.14] (nose at -562.51, rear wing at +537.14), Z=height [0..329.16]
    S = 3.950 / float(m.extents[1])
    x_mid = 0.5 * (m.bounds[0, 0] + m.bounds[1, 0])
    v = m.vertices.copy()
    nx = (v[:, 1] - m.bounds[0, 1]) * S
    ny = (v[:, 0] - x_mid) * S
    nz = (v[:, 2] - m.bounds[0, 2]) * S - 0.008
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=m.faces[:, ::-1].copy(), process=True)
    out.fix_normals()
    out = pv_decimate(out, 150000)
    info = write_part("porsche_356_racing", "porsche_356_racing_base.stl", out)
    return out, info


def build_porsche_911() -> tuple[trimesh.Trimesh, dict]:
    print("[4/5] Building Porsche 911 Carrera Coupe (NaceBelehar, sprue-snipped + 4 wheels)...", flush=True)
    d = RAW_ROOT / "porsche-911-kit-card-model_files"
    raw = trimesh.load(str(d / "car-body.stl"), force="mesh")
    # Raw coords: X=down (0=roof, 54.51=bottom sprue plane), Y=length (nose~12, tail~200), Z=width (mid=43.53)
    # Strip the outer kit-card perimeter sprue frame & tabs cleanly:
    # Keep triangles where NOT (x > 49.0 and (y < 14.0 or y > 199.0 or z < 8.5 or z > 78.5))
    # Also strip any triangles outside the car's clean outer hull box y in [11, 202], z in [6.5, 80.5]
    c = raw.triangles_center
    in_frame_perimeter = (c[:, 0] > 48.0) & ((c[:, 1] < 15.0) | (c[:, 1] > 198.0) | (c[:, 2] < 9.5) | (c[:, 2] > 77.5))
    outside_hull = (c[:, 1] < 10.5) | (c[:, 1] > 202.5) | (c[:, 2] < 6.0) | (c[:, 2] > 81.0)
    keep = np.where(~(in_frame_perimeter | outside_hull))[0]
    body_clean = raw.submesh([keep], append=True)
    # Keep only the largest connected body component (drops floating sprue stubs)
    comps = sorted(body_clean.split(only_watertight=False), key=lambda m: -len(m.faces))
    body_clean = comps[0]

    # Map to canonical meters: X = Y (nose->tail), Y = Z - mid, Z = max_x - X (up!)
    # det([[0,1,0],[0,0,1],[-1,0,0]]) = -1 -> flip winding
    L_raw = float(body_clean.extents[1])
    S = 4.250 / L_raw  # real 964/993 911 length = 4.250 m
    y_min_raw = float(body_clean.bounds[0, 1])
    z_mid_raw = 0.5 * (body_clean.bounds[0, 2] + body_clean.bounds[1, 2])
    x_bot_raw = float(body_clean.bounds[1, 0])

    v = body_clean.vertices.copy()
    nx = (v[:, 1] - y_min_raw) * S
    ny = (v[:, 2] - z_mid_raw) * S
    nz = (x_bot_raw - v[:, 0]) * S
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_clean.faces[:, ::-1].copy(), process=True)
    body.fix_normals()

    # Lift body to 911 ground clearance (~0.13 m) and add flat underbody belly pan to close any bottom cut
    body.apply_translation([0.0, 0.0, 0.13])
    belly = trimesh.creation.box(extents=[3.65, 1.38, 0.06])
    belly.apply_translation([2.12, 0.0, 0.16])

    # Exact front & rear wheel arch centers (raw y~52.5 front, y~156.0 rear -> WB ~2.27 m, real 911 WB = 2.272 m!)
    x_front = (52.5 - y_min_raw) * S
    x_rear = (156.0 - y_min_raw) * S
    r_wheel = 0.315  # 24.8" 911 Carrera tire (205/55R16 / 225/50R16)
    z_axle = r_wheel - 0.008
    half_W = float(body.extents[1]) * 0.5

    wheels = []
    for wx, w_tire, y_in in [(x_front, 0.215, half_W - 0.115), (x_rear, 0.245, half_W - 0.125)]:
        for side in (-1.0, 1.0):
            wm = make_wheel_mesh(r_wheel, w_tire, segments=40)
            wm.apply_translation([wx, side * y_in, z_axle])
            wheels.append(wm)
        wheels.append(make_axle_tube(wx, z_axle, y_in - 0.08, radius_m=0.04))

    full = trimesh.util.concatenate([body, belly] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("porsche_911", "porsche_911_base.stl", full)
    return full, info


def build_delorean_dmc12() -> tuple[trimesh.Trimesh, dict]:
    print("[5/5] Building 1981 DeLorean DMC-12 (The Kit Card Guy / stunner2211)...", flush=True)
    d = RAW_ROOT / "delorean-dmc-12-kit-card-known-from-back-to-the-future-model_files"
    raw = trimesh.load(str(d / "delorean-dmc-12-kit-card-body-and-rims.stl"), force="mesh")
    # Raw coords: X=width (body 234..299, rims/exhausts > 301), Y=length (nose -73.8 -> tail +73.8), Z=up (0..33.72)
    c = raw.triangles_center
    # Remove rims/sprue plate (x > 300.2), left/front/rear outer sprue rails (z < 2.4 near perimeter),
    # and breakaway axle supports under wheel wells (y in [-55,-36] or [33,54], z < 4.5)
    in_body_xy = (c[:, 0] > 233.5) & (c[:, 0] < 300.0) & (c[:, 1] > -74.0) & (c[:, 1] < 74.0)
    sprue_rail = (c[:, 2] < 2.6) & ((c[:, 0] < 239.0) | (c[:, 0] > 294.0) | (c[:, 1] < -70.5) | (c[:, 1] > 70.5))
    axle_supp = (c[:, 2] < 4.5) & (((c[:, 1] > -56.0) & (c[:, 1] < -35.0)) | ((c[:, 1] > 32.0) & (c[:, 1] < 55.0)))
    keep = np.where(in_body_xy & (~sprue_rail) & (~axle_supp))[0]
    body_clean = raw.submesh([keep], append=True)
    comps = sorted(body_clean.split(only_watertight=False), key=lambda m: -len(m.faces))
    body_clean = comps[0]

    # Map to canonical meters: X = Y (nose->tail), Y = X - mid, Z = Z (up)
    # det([[0,1,0],[1,0,0],[0,0,1]]) = -1 -> flip winding
    L_raw = float(body_clean.extents[1])
    S = 4.216 / L_raw  # real 1981 DeLorean DMC-12 length = 4.216 m
    y_min_raw = float(body_clean.bounds[0, 1])
    x_mid_raw = 0.5 * (body_clean.bounds[0, 0] + body_clean.bounds[1, 0])
    z_min_raw = float(body_clean.bounds[0, 2])

    v = body_clean.vertices.copy()
    nx = (v[:, 1] - y_min_raw) * S
    ny = (v[:, 0] - x_mid_raw) * S
    nz = (v[:, 2] - z_min_raw) * S
    body = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=body_clean.faces[:, ::-1].copy(), process=True)
    body.fix_normals()

    # Lift body to real DeLorean 14.5 cm ground clearance -> roof hits ~1.14 m!
    body.apply_translation([0.0, 0.0, 0.145])
    # Subtle flat underbody pan sealing bottom
    belly = trimesh.creation.box(extents=[3.70, 1.48, 0.05])
    belly.apply_translation([2.10, 0.0, 0.175])

    # Authentic staggered DeLorean tires! Front 195/60R14 (0.590 m dia, R=0.295 m), Rear 235/60R15 (0.663 m dia, R=0.331 m)
    x_front = (-45.8 - y_min_raw) * S
    x_rear = (43.9 - y_min_raw) * S
    half_W = 0.90  # DeLorean body width 1.857 m (excl. mirrors) -> half-width ~0.928 m

    wheels = []
    for wx, r_w, w_t, y_in in [
        (x_front, 0.295, 0.195, half_W - 0.105),
        (x_rear,  0.325, 0.235, half_W - 0.120),
    ]:
        z_axle = r_w - 0.008
        for side in (-1.0, 1.0):
            wm = make_wheel_mesh(r_w, w_t, segments=40)
            wm.apply_translation([wx, side * y_in, z_axle])
            wheels.append(wm)
        wheels.append(make_axle_tube(wx, z_axle, y_in - 0.07, radius_m=0.04))

    full = trimesh.util.concatenate([body, belly] + wheels)
    full.apply_translation([-float(full.bounds[0, 0]), 0.0, -float(full.bounds[0, 2]) - 0.008])
    info = write_part("delorean_dmc12", "delorean_dmc12_base.stl", full)
    return full, info


def render_qa_sheet(built: list[tuple[str, trimesh.Trimesh, dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(built), 3, figsize=(16, 3.3 * len(built)), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for row, (title, m, info) in enumerate(built):
        v = m.vertices
        step = max(1, len(v) // 28000)
        vs = v[::step]
        views = [
            (vs[:, 0], vs[:, 2], f"{title}\nSide (L={info['L']}m, H={info['H']}m, {info['tris']:,} tris)"),
            (vs[:, 0], vs[:, 1], f"Top Plan (W={info['W']}m)"),
            (vs[:, 1], vs[:, 2], "Front View (Y vs Z)"),
        ]
        for col, (a, b, lbl) in enumerate(views):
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
    for title, fn in [
        ("2006 Mercedes-Benz Sprinter 2500 High Roof", build_sprinter_2006),
        ("1956 Porsche 356A Speedster", build_porsche_356a_speedster),
        ("1961 Porsche 356B T5 Coupe", build_porsche_356b),
        ("1956 Porsche 356 Outlaw Racing Speedster", build_porsche_356_racing),
        ("1973 Porsche 911 Carrera Coupe", build_porsche_911),
        ("1981 DeLorean DMC-12", build_delorean_dmc12),
    ]:
        m, info = fn()
        built.append((title, m, info))
    render_qa_sheet(built)


if __name__ == "__main__":
    main()
