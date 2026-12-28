#!/usr/bin/env python3
"""Build canonical meter STLs for the 6 Vheelers vehicles (5 Class 8 semi tractors +
2008 Caterham Superlight Seven R500) AND standardized US DOT 53-ft Dry Van Semi-Trailers
tailored to each tractor's exact fifth-wheel position, plus visual QA contact sheets.

Runs on cfd-compute (/opt/cfd-studio/.venv/bin/python).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import trimesh

RAW_ROOT = Path("/tmp/vheelers_raw")
LIB_ROOT = Path("/srv/cfd/library")
QA_DIR = Path("/tmp/vheelers_qa")
GROUND_CLIP_M = 0.012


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


def load_stl(path: Path) -> trimesh.Trimesh:
    m = trimesh.load(str(path), force="mesh")
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate([g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)])
    return m


def align_x_to(mesh: trimesh.Trimesh, target_x_center: float) -> trimesh.Trimesh:
    m = mesh.copy()
    xc = 0.5 * (m.bounds[0, 0] + m.bounds[1, 0])
    m.apply_translation([target_x_center - xc, 0.0, 0.0])
    return m


def vheelers_to_canonical(
    meshes: list[trimesh.Trimesh],
    scale: float,
    nose_is_pos_y: bool = True,
) -> trimesh.Trimesh:
    """Convert Vheelers (X=width, Y=length, Z=height) -> Boxfish canonical (X=0 nose -> +X tail, Y=0 centered, Z=0 ground)."""
    comb = trimesh.util.concatenate(meshes)
    v = comb.vertices.copy()
    if nose_is_pos_y:
        # Nose at +Y -> X_new = -Y; right-handed: Y_new = +X, Z_new = +Z
        # Wait: det([[0,-1,0],[1,0,0],[0,0,1]]) = +1 (proper rotation +90 deg about Z!)
        v_new = np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])
    else:
        # Nose at -Y -> X_new = +Y, Y_new = -X, Z_new = +Z (proper rotation -90 deg about Z!)
        v_new = np.column_stack([v[:, 1], -v[:, 0], v[:, 2]])
    v_new *= scale
    # Shift nose to X=0, width centered at Y=0, tires planted at Z=-GROUND_CLIP_M
    x_min = float(v_new[:, 0].min())
    y_mid = 0.5 * (float(v_new[:, 1].min()) + float(v_new[:, 1].max()))
    z_min = float(v_new[:, 2].min())
    v_new[:, 0] -= x_min
    v_new[:, 1] -= y_mid
    v_new[:, 2] -= (z_min + GROUND_CLIP_M)
    out = trimesh.Trimesh(vertices=v_new, faces=comb.faces.copy(), process=False)
    out.update_faces(out.nondegenerate_faces())
    out.fix_normals()
    return out


def make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    ext = [x1 - x0, y1 - y0, z1 - z0]
    m = trimesh.creation.box(extents=ext)
    m.apply_translation([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
    return m


def make_wheel_cyl(cx: float, cy: float, cz: float, radius: float, width: float) -> trimesh.Trimesh:
    c = trimesh.creation.cylinder(radius=radius, height=width, sections=28)
    # Default cylinder axis is Z; rotate 90 deg about X so axis is Y
    R = trimesh.transformations.rotation_matrix(math.radians(90.0), [1, 0, 0])
    c.apply_transform(R)
    c.apply_translation([cx, cy, cz])
    return c


def build_53ft_dry_van_trailer(
    x_front: float,
    z_floor: float = 1.24,
    length_m: float = 16.154,   # 53 ft exact
    width_m: float = 2.591,     # 102 in exact
    top_z_m: float = 4.115,     # 13'6" exact US DOT legal height
    lg_x_override: float | None = None,
) -> tuple[trimesh.Trimesh, dict[str, float]]:
    """Build a crisp, watertight, smoothly subdivided US DOT 53-ft Dry Van Semi-Trailer."""
    parts: list[trimesh.Trimesh] = []
    hw = 0.5 * width_m
    x_rear = x_front + length_m

    # 1. Main trailer body shell subdivided cleanly (~0.45m tris for smooth 3D Cp/drag shading!)
    box_main = make_box(x_front, x_rear, -hw, hw, z_floor, top_z_m)
    v_sub, f_sub = trimesh.remesh.subdivide_to_size(box_main.vertices, box_main.faces, max_edge=0.55)
    parts.append(trimesh.Trimesh(vertices=v_sub, faces=f_sub, process=False))
    # Subtle side bottom rub rails & top header rails
    parts.append(make_box(x_front + 0.05, x_rear - 0.05, -hw - 0.025, -hw + 0.01, z_floor - 0.06, z_floor + 0.14))
    parts.append(make_box(x_front + 0.05, x_rear - 0.05, hw - 0.01, hw + 0.025, z_floor - 0.06, z_floor + 0.14))
    # Longitudinal underbody I-beam rails
    for ys in (-0.52, 0.52):
        parts.append(make_box(x_front + 0.30, x_rear - 0.30, ys - 0.06, ys + 0.06, z_floor - 0.22, z_floor))

    # 2. Front kingpin upper coupler plate (sits right on tractor fifth wheel)
    kp_x = x_front + 1.05
    parts.append(make_box(x_front + 0.10, kp_x + 0.70, -0.58, 0.58, z_floor - 0.14, z_floor))

    # 3. Crank-down landing gear legs + cross brace + sand shoes (stowed cleanly behind tractor rear tires!)
    lg_x = lg_x_override if lg_x_override is not None else (x_front + 3.05)
    for ys in (-0.82, 0.82):
        parts.append(make_box(lg_x - 0.09, lg_x + 0.09, ys - 0.09, ys + 0.09, 0.38, z_floor))
        parts.append(make_box(lg_x - 0.16, lg_x + 0.16, ys - 0.14, ys + 0.14, 0.34, 0.40))
    parts.append(make_box(lg_x - 0.04, lg_x + 0.04, -0.82, 0.82, 0.56, 0.64))

    # 4. Rear sliding tandem bogie (2 axles, 8 dual 11R22.5 tires, R = 0.525m, planted at Z=-GROUND_CLIP_M)
    r_tire = 0.525
    cz_axle = r_tire - GROUND_CLIP_M
    ax2_x = x_rear - 1.55
    ax1_x = ax2_x - 1.27  # 50 in tandem spacing
    # Subframe slider rails & suspension hangers
    for ys in (-0.52, 0.52):
        parts.append(make_box(ax1_x - 0.85, ax2_x + 0.75, ys - 0.09, ys + 0.09, cz_axle + 0.12, z_floor))
    for ax in (ax1_x, ax2_x):
        # Axle tube
        parts.append(make_wheel_cyl(ax, 0.0, cz_axle, 0.085, width_m - 0.48))
        # Dual tires on each side (8 tires total on trailer!)
        for sign in (-1.0, 1.0):
            parts.append(make_wheel_cyl(ax, sign * (hw - 0.165), cz_axle, r_tire, 0.28))
            parts.append(make_wheel_cyl(ax, sign * (hw - 0.485), cz_axle, r_tire, 0.28))

    # 5. Rear mud flaps behind rear tandem tires
    mf_x = ax2_x + 0.68
    for sign in (-1.0, 1.0):
        parts.append(make_box(mf_x - 0.02, mf_x + 0.02, sign * (hw - 0.62) if sign > 0 else sign * (hw - 0.04),
                              sign * (hw - 0.04) if sign > 0 else sign * (hw - 0.62), 0.18, z_floor - 0.12))

    # 6. Rear DOT ICC Underride Guard Bumper
    icc_x = x_rear - 0.12
    parts.append(make_box(icc_x - 0.07, icc_x + 0.07, -hw + 0.08, hw - 0.08, 0.44, 0.56))
    for ys in (-0.68, 0.68):
        parts.append(make_box(icc_x - 0.06, icc_x + 0.06, ys - 0.06, ys + 0.06, 0.54, z_floor))

    # 7. Rear door hinge bars & lock rods (subtle visual realism)
    for y_rod in (-0.75, -0.22, 0.22, 0.75):
        parts.append(make_box(x_rear, x_rear + 0.035, y_rod - 0.02, y_rod + 0.02, z_floor + 0.12, top_z_m - 0.12))

    trailer = trimesh.util.concatenate(parts)
    trailer.fix_normals()
    meta = {
        "x_front": round(x_front, 3),
        "x_rear": round(x_rear, 3),
        "z_floor": round(z_floor, 3),
        "top_z_m": round(top_z_m, 3),
        "width_m": round(width_m, 3),
        "lg_x": round(lg_x, 3),
        "ax1_x": round(ax1_x, 3),
        "ax2_x": round(ax2_x, 3),
    }
    return trailer, meta


def build_vehicle(spec: dict[str, Any]) -> dict[str, Any]:
    raw_dir = RAW_ROOT / spec["raw_folder"]
    ref_m = load_stl(raw_dir / spec["ref_body"])
    ref_xc = 0.5 * (ref_m.bounds[0, 0] + ref_m.bounds[1, 0])

    meshes: list[trimesh.Trimesh] = []
    for fname, max_tris, align_x in spec["parts"]:
        p = raw_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing STL: {p}")
        m = load_stl(p)
        if align_x:
            m = align_x_to(m, ref_xc)
        if max_tris and len(m.faces) > max_tris:
            m = pv_decimate_to_trimesh(m, max_tris)
        meshes.append(m)

    # Determine scale from target dimension (tire_od or total_length)
    if spec.get("scale_by") == "length":
        comb_raw = trimesh.util.concatenate(meshes)
        raw_len = float(comb_raw.bounds[1, 1] - comb_raw.bounds[0, 1])
        scale = float(spec["target_length_m"]) / raw_len
    else:
        wm = load_stl(raw_dir / spec["wheel_ref_file"])
        raw_od = float(wm.bounds[1, 2] - wm.bounds[0, 2])
        scale = float(spec["target_tire_od_m"]) / raw_od

    base_mesh = vheelers_to_canonical(meshes, scale=scale, nose_is_pos_y=spec.get("nose_is_pos_y", True))
    if len(base_mesh.faces) > 220000:
        base_mesh = pv_decimate_to_trimesh(base_mesh, 200000)

    out_dir = LIB_ROOT / spec["part_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stl_path = out_dir / spec["stl_name"]
    base_mesh.export(str(stl_path))
    # Identity transform because STL is already canonical meters!
    (out_dir / "part_transform.json").write_text(
        json.dumps({"scale": 1.0, "rot_x_deg": 0.0, "rot_y_deg": 0.0, "rot_z_deg": 0.0}, indent=2)
    )

    b0, b1 = base_mesh.bounds
    L, W, H = float(b1[0] - b0[0]), float(b1[1] - b0[1]), float(b1[2] - b0[2])
    info: dict[str, Any] = {
        "part_id": spec["part_id"],
        "vehicle_id": spec["vehicle_id"],
        "title": spec["title"],
        "stl_path": str(stl_path),
        "tris": len(base_mesh.faces),
        "L": round(L, 3), "W": round(W, 3), "H": round(H, 3),
        "bmin": [round(float(x), 3) for x in b0],
        "bmax": [round(float(x), 3) for x in b1],
        "is_semi": bool(spec.get("is_semi")),
    }

    # For Class 8 semis, locate cab back X & rear tandem axle center so trailer couples cleanly on fifth wheel!
    if spec.get("is_semi"):
        vv = base_mesh.vertices
        upper = vv[vv[:, 2] > 1.85]
        cab_rear_x = float(np.percentile(upper[:, 0], 99.5)) if len(upper) else float(b1[0] * 0.58)
        # Rear tandem axle midpoint (for real fifth-wheel kingpin placement!)
        rear_low = vv[(vv[:, 0] > 0.55 * float(b1[0])) & (vv[:, 2] < 1.05)]
        rear_tandem_mid_x = 0.5 * (float(rear_low[:, 0].min()) + float(rear_low[:, 0].max())) if len(rear_low) else float(b1[0] - 1.35)
        # Kingpin sits 1.05m aft of trailer nose -> align onto fifth wheel while guaranteeing >=0.92m cab clearance!
        x_trailer_front = round(max(cab_rear_x + 0.92, rear_tandem_mid_x - 1.15), 3)
        lg_x = round(max(x_trailer_front + 3.05, float(b1[0]) + 0.55), 3)
        z_floor = 1.24
        tr_mesh, tr_meta = build_53ft_dry_van_trailer(x_front=x_trailer_front, z_floor=z_floor, lg_x_override=lg_x)
        tr_pid = spec["trailer_part_id"]
        tr_dir = LIB_ROOT / tr_pid
        tr_dir.mkdir(parents=True, exist_ok=True)
        tr_stl = tr_dir / f"{tr_pid}.stl"
        tr_mesh.export(str(tr_stl))
        (tr_dir / "part_transform.json").write_text(
            json.dumps({"scale": 1.0, "rot_x_deg": 0.0, "rot_y_deg": 0.0, "rot_z_deg": 0.0}, indent=2)
        )
        info["cab_rear_x"] = round(cab_rear_x, 3)
        info["trailer"] = {
            "part_id": tr_pid,
            "stl_path": str(tr_stl),
            "tris": len(tr_mesh.faces),
            **tr_meta,
            "rig_total_L": round(tr_meta["x_rear"], 3),
        }
        # Save trailer mesh reference for QA plot
        info["_base_mesh"] = base_mesh
        info["_trailer_mesh"] = tr_mesh
    else:
        info["_base_mesh"] = base_mesh
        info["_trailer_mesh"] = None

    print(
        f"BUILT {spec['part_id']:18s} | {L:.2f}m x {W:.2f}m x {H:.2f}m | {len(base_mesh.faces):7d} tris"
        + (f" | +53' Trailer -> total L={info['trailer']['rig_total_L']:.2f}m (cab_rear={info['cab_rear_x']:.2f}m, gap=0.96m)" if spec.get("is_semi") else "")
    )
    return info


SPECS: list[dict[str, Any]] = [
    {
        "part_id": "caterham2008",
        "vehicle_id": "caterham_r500",
        "title": "2008 Caterham Superlight Seven R500",
        "stl_name": "caterham_r500_base.stl",
        "raw_folder": "caterham-superlight-seven-r500-2008-r-500-car-3d-pr",
        "ref_body": "JOINED.stl",
        "scale_by": "length",
        "target_length_m": 3.100,
        "nose_is_pos_y": True,
        "is_semi": False,
        "parts": [("JOINED.stl", 180000, False)],
    },
    {
        "part_id": "kwk100_1986",
        "vehicle_id": "kenworth_k100",
        "trailer_part_id": "kwk100_tr53",
        "title": "1986 Kenworth K100 Aerodyne COE",
        "stl_name": "kenworth_k100_base.stl",
        "raw_folder": "1970-s-kenworth-k100-aerodyne-coe-1980-s-1986-truck",
        "ref_body": "CAIN WITH INTERIOR AND CHASSIS.stl",
        "wheel_ref_file": "FRONT WHEELS.stl",
        "target_tire_od_m": 1.054,
        "nose_is_pos_y": True,
        "is_semi": True,
        "parts": [
            ("CAIN WITH INTERIOR AND CHASSIS.stl", 130000, False),
            ("FRONT WHEELS.stl", 22000, True),
            ("REAR WHEELS.stl", 35000, True),
            ("GLASSES.stl", 4000, True),
        ],
    },
    {
        "part_id": "fl_fla_1990",
        "vehicle_id": "freightliner_fla",
        "trailer_part_id": "fl_fla_tr53",
        "title": "1990 Freightliner FLA Cabover",
        "stl_name": "freightliner_fla_base.stl",
        "raw_folder": "freightliner-fla-truck",
        "ref_body": "ALL PARTS COMBINED.stl",
        "wheel_ref_file": "FRONT WHEELS.stl",
        "target_tire_od_m": 1.054,
        "nose_is_pos_y": True,
        "is_semi": True,
        "parts": [
            ("ALL PARTS COMBINED.stl", 190000, False),
        ],
    },
    {
        "part_id": "fl_century_2004",
        "vehicle_id": "freightliner_century",
        "trailer_part_id": "fl_cen_tr53",
        "title": "2004 Freightliner Century Evo",
        "stl_name": "freightliner_century_base.stl",
        "raw_folder": "freightliner-century-evo-truck",
        "ref_body": "CABIN WITH INTERIOR AND FIRST HALF CHASSIS.stl",
        "wheel_ref_file": "FRONT WHEELS.stl",
        "target_tire_od_m": 1.054,
        "nose_is_pos_y": True,
        "is_semi": True,
        "parts": [
            ("CABIN WITH INTERIOR AND FIRST HALF CHASSIS.stl", 135000, False),
            ("CHASSIS SECOND HALF.stl", 20000, True),
            ("FRONT WHEELS.stl", 18000, True),
            ("REAR WHEELS.stl", 35000, True),
            ("GLASSES.stl", 6000, True),
        ],
    },
    {
        "part_id": "fl_coronado_2012",
        "vehicle_id": "freightliner_coronado",
        "trailer_part_id": "fl_cor_tr53",
        "title": "2012 Freightliner Coronado",
        "stl_name": "freightliner_coronado_base.stl",
        "raw_folder": "freightliner-coronado-truck",
        "ref_body": "EXTERIOR WITH CHASSIS AND  INTERIOR.stl",
        "wheel_ref_file": "WHEELS.stl",
        "target_tire_od_m": 1.054,
        "nose_is_pos_y": True,
        "is_semi": True,
        "parts": [
            ("EXTERIOR WITH CHASSIS AND  INTERIOR.stl", 145000, False),
            ("WHEELS.stl", 42000, True),
            ("GLASSES.stl", 4000, True),
        ],
    },
    {
        "part_id": "fl_cascadia_2016",
        "vehicle_id": "freightliner_cascadia",
        "trailer_part_id": "fl_cas_tr53",
        "title": "2016 Freightliner Cascadia Evo",
        "stl_name": "freightliner_cascadia_base.stl",
        "raw_folder": "freightliner-cascadia-evo",
        "ref_body": "BODY WITHOUT WHEELS.stl",
        "wheel_ref_file": "FRONT WHEELS.stl",
        "target_tire_od_m": 1.054,
        "nose_is_pos_y": True,
        "is_semi": True,
        "parts": [
            ("BODY WITHOUT WHEELS.stl", 140000, False),
            ("FRONT WHEELS.stl", 18000, True),
            ("REAR WHEELS.stl", 35000, True),
            ("WINDOWS GLASSES.stl", 6000, True),
            ("WIPERS.stl", 3000, True),
        ],
    },
]


def render_qa_sheets(results: list[dict[str, Any]]) -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    # Sheet 1: All 6 base vehicles (Side X-Z + Front Y-Z + Top X-Y) so we verify nose=left, wheels, glasses, alignment!
    fig, axes = plt.subplots(6, 3, figsize=(16, 20), dpi=120)
    fig.patch.set_facecolor("#0d1117")
    for row_i, res in enumerate(results):
        m = res["_base_mesh"]
        pts = m.vertices
        step = max(1, len(pts) // 25000)
        p = pts[::step]
        views = [
            (0, 2, f"{res['title']} — Side (Nose=Left X=0, L={res['L']}m H={res['H']}m)"),
            (1, 2, f"Front (W={res['W']}m)"),
            (0, 1, "Top-Down (X vs Y)"),
        ]
        for col_i, (a1, a2, ttl) in enumerate(views):
            ax = axes[row_i, col_i]
            ax.set_facecolor("#111827")
            ax.scatter(p[:, a1], p[:, a2], c=p[:, 2], cmap="viridis", s=0.35, alpha=0.8)
            ax.axhline(0.0, color="#ef4444", lw=0.6, ls="--")
            if col_i == 0:
                ax.axvline(0.0, color="#38bdf8", lw=0.6, ls="--")
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(ttl, color="#e2e8f0", fontsize=9)
            ax.tick_params(colors="#94a3b8", labelsize=7)
    plt.tight_layout()
    p1 = QA_DIR / "vheelers_base_qa.png"
    fig.savefig(str(p1))
    plt.close(fig)

    # Sheet 2: All 5 Semi-Tractors coupled to their 53-ft Dry Van Trailer (Side X-Z)!
    semis = [r for r in results if r["is_semi"]]
    fig2, axes2 = plt.subplots(len(semis), 1, figsize=(16, 15), dpi=120)
    fig2.patch.set_facecolor("#0d1117")
    for row_i, res in enumerate(semis):
        ax = axes2[row_i]
        ax.set_facecolor("#111827")
        pb = res["_base_mesh"].vertices[::max(1, len(res["_base_mesh"].vertices) // 25000)]
        pt = res["_trailer_mesh"].vertices[::max(1, len(res["_trailer_mesh"].vertices) // 12000)]
        ax.scatter(pb[:, 0], pb[:, 2], c="#38bdf8", s=0.45, alpha=0.85, label="Tractor")
        ax.scatter(pt[:, 0], pt[:, 2], c="#f59e0b", s=0.55, alpha=0.85, label="53-ft Dry Van Trailer")
        ax.axhline(0.0, color="#ef4444", lw=0.7, ls="--")
        ax.axvline(0.0, color="#22c55e", lw=0.7, ls="--")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            f"{res['title']} + 53-ft Dry Van Trailer (Total L={res['trailer']['rig_total_L']}m, H=4.11m, cab gap={res['trailer']['x_front'] - res['cab_rear_x']:.2f}m)",
            color="#f8fafc", fontsize=10,
        )
        ax.tick_params(colors="#94a3b8", labelsize=8)
    plt.tight_layout()
    p2 = QA_DIR / "vheelers_semis_trailer_qa.png"
    fig2.savefig(str(p2))
    plt.close(fig2)
    print(f"Saved QA sheets: {p1} and {p2}")


def main() -> None:
    results = []
    for spec in SPECS:
        results.append(build_vehicle(spec))
    render_qa_sheets(results)
    clean_meta = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    (QA_DIR / "vheelers_manifest.json").write_text(json.dumps(clean_meta, indent=2))
    print("WROTE /tmp/vheelers_qa/vheelers_manifest.json")


if __name__ == "__main__":
    main()
