#!/usr/bin/env python3
"""
Build two A/B rear-tail aero mods for SuperFastMatt's 2025 SF1 Bonneville Streamliner
to quantify "how much is the backend worth?" at 70 mph and 300 mph:
  1. sfm_chute_protrude: Protruding Cylindrical Parachute Canister & Extended Exhaust Pipe
  2. sfm_boattail_cone:  Full Streamlined Teardrop Boat-Tail Cone (no flat Kamm-tail cutoff)
"""
import json
import math
import os
import sqlite3
import datetime
import numpy as np
import trimesh

BASE_STL = "/srv/cfd/library/sfm_sf1_2025/superfastmatt_sf1_base.stl"
LIB_DIR = "/srv/cfd/library"
QA_DIR = "/tmp/sfm_qa"
DB_PATH = "/srv/cfd/cfd_studio.db"


def save_mod(pid, slug, mesh):
    d = os.path.join(LIB_DIR, pid)
    os.makedirs(d, exist_ok=True)
    stl_path = os.path.join(d, f"{slug}.stl")
    mesh.export(stl_path)
    meta = {
        "unit_label": "m", "unit_scale": 1.0,
        "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
        "ground_clip_m": 0.0, "center_y": False, "shift_x_nose_to_zero": False,
        "origin_offset": [0.0, 0.0, 0.0], "auto_computed": True,
    }
    with open(os.path.join(d, "part_transform.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return stl_path, len(mesh.faces), [round(float(x), 4) for x in mesh.extents]


def main():
    bm = trimesh.load(BASE_STL, force="mesh")
    v = bm.vertices
    # Measure exact vertical rear Kamm-tail bulkhead position (excluding teeth tips at +0.042m)
    x_tail = float(bm.bounds[1][0]) - 0.042  # ~6.190m -> bulkhead ~6.15m
    # Measure rear bulkhead Z bounds at x near x_tail - 0.05
    sel = v[(v[:, 0] > x_tail - 0.08) & (v[:, 0] < x_tail) & (v[:, 2] < 0.62)]
    z_bot = float(np.percentile(sel[:, 2], 2))   # ~0.12m
    z_top = float(np.percentile(sel[:, 2], 98))  # ~0.55m
    hw = float(np.percentile(np.abs(sel[:, 1]), 98))  # ~0.145m
    print(f"SF1 rear bulkhead: x_tail={x_tail:.3f}m, hw={hw:.3f}m, Z=[{z_bot:.3f}, {z_top:.3f}]m")

    # 1. Protruding Cylindrical Parachute Canister & Extended Exhaust Pipe (A/B test vs flush push-truck tail!)
    chute = trimesh.creation.cylinder(radius=0.095, height=0.22, sections=28)
    chute.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    chute.apply_translation([x_tail + 0.08, 0.0, z_bot + 0.50 * (z_top - z_bot)])

    exh = trimesh.creation.cylinder(radius=0.042, height=0.18, sections=22)
    exh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    exh.apply_translation([x_tail + 0.065, 0.0, z_top - 0.055])

    protrude_mesh = trimesh.util.concatenate([chute, exh])

    # 2. Full Streamlined Teardrop Boat-Tail Cone (1.05m smooth aerodynamic tail extension sealing over sawtooth cutoff!)
    # Loft 14 smooth cross-sections tapering from the exact rear hull cross-section down to a crisp pointed sting!
    L_cone = 1.05
    xs = np.linspace(x_tail - 0.06, x_tail + L_cone, 14)
    z_mid = 0.5 * (z_bot + z_top) + 0.02
    rings = []
    n_ang = 20
    for i, x in enumerate(xs):
        u = i / (len(xs) - 1)
        # Smooth Sears-Haack / teardrop closure (1 - u^1.6)^0.75
        scale = max(0.03, (1.0 - (u ** 1.45)) ** 0.72)
        hw_u = hw * 1.04 * scale
        zt_u = z_mid + (z_top - z_mid) * scale
        zb_u = z_mid - (z_mid - z_bot) * scale
        z_sh = zb_u + 0.52 * (zt_u - zb_u)
        ring = []
        for t in np.linspace(-1.0, 1.0, 5):
            ring.append([x, t * hw_u * 0.94, zb_u])
        for s in np.linspace(0.25, 1.0, 3):
            ring.append([x, hw_u * (0.94 + 0.06 * s), zb_u + s * (z_sh - zb_u)])
        for a in np.linspace(0.18, math.pi - 0.18, 9):
            ring.append([x, hw_u * math.cos(a), z_sh + (zt_u - z_sh) * math.sin(a)])
        for s in np.linspace(1.0, 0.25, 3):
            ring.append([x, -hw_u * (0.94 + 0.06 * s), zb_u + s * (z_sh - zb_u)])
        rings.append(ring)

    k = len(rings[0])
    verts, faces = [], []
    for r in rings: verts.extend(r)
    for i in range(len(rings) - 1):
        b0, b1 = i * k, (i + 1) * k
        for j in range(k):
            nj = (j + 1) % k
            faces.append([b0 + j, b1 + j, b1 + nj])
            faces.append([b0 + j, b1 + nj, b0 + nj])
    c0 = len(verts); verts.append([xs[0], 0.0, z_mid])
    for j in range(k): faces.append([c0, (j + 1) % k, j])
    c1 = len(verts); verts.append([xs[-1] + 0.015, 0.0, z_mid])
    bl = (len(rings) - 1) * k
    for j in range(k): faces.append([c1, bl + j, bl + (j + 1) % k])
    cone_mesh = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    cone_mesh.fix_normals()
    cv, cf = trimesh.remesh.subdivide_to_size(cone_mesh.vertices, cone_mesh.faces, max_edge=0.08)
    cone_mesh = trimesh.Trimesh(vertices=cv, faces=cf, process=True)
    cone_mesh.fix_normals()

    mods = [
        ("sfm_chute_protrude", "Protruding Parachute Canister & Extended Exhaust (Tail A/B)", "sfm_chute_protrude", protrude_mesh),
        ("sfm_boattail_cone", "Full Teardrop Aero Boat-Tail Cone (No Kamm Cutoff)", "sfm_boattail_cone", cone_mesh),
    ]

    con = sqlite3.connect(DB_PATH)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    built = {}
    for pid, name, slug, mesh in mods:
        stl_p, nfaces, ext = save_mod(pid, slug, mesh)
        built[pid] = stl_p
        stats = {
            "vehicle_id": "superfastmatt_sf1",
            "custom_transform": {
                "unit_label": "m", "unit_scale": 1.0,
                "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
                "ground_clip_m": 0.0, "center_y": False, "shift_x_nose_to_zero": False,
                "origin_offset": [0.0, 0.0, 0.0], "auto_computed": True, "base_part_id": "sfm_sf1_2025",
            },
            "faces": nfaces, "extents": ext, "guessed_unit": "m",
        }
        con.execute("""
            INSERT INTO parts (id, name, slug, role, category, original_filename, raw_path, stl_path, notes, stats_json, created_at)
            VALUES (?, ?, ?, 'mod', 'exterior', ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name, slug=excluded.slug, original_filename=excluded.original_filename,
                raw_path=excluded.raw_path, stl_path=excluded.stl_path, notes=excluded.notes, stats_json=excluded.stats_json
        """, (
            pid, name, slug, os.path.basename(stl_p), stl_p, stl_p,
            "SuperFastMatt SF1 rear-tail aerodynamic A/B study mod", json.dumps(stats), now
        ))
        print(f"Built & registered {pid}: {name} ({nfaces} tris, ext={ext})")
    con.commit()
    con.close()

    # Render crisp side-by-side QA of both tail A/B mods!
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    sel_b = v[v[:, 0] > 4.6]
    for ax, pid, col, title in [
        (axes[0], "sfm_chute_protrude", "#f59e0b", "SF1 Tail A/B #1: Protruding Parachute Canister & Extended Exhaust"),
        (axes[1], "sfm_boattail_cone", "#22c55e", "SF1 Tail A/B #2: Full Streamlined Teardrop Boat-Tail Cone (1.05m)"),
    ]:
        ax.set_facecolor("#1e293b")
        ax.scatter(sel_b[::2, 0], sel_b[::2, 2], s=0.7, c="#cbd5e1", alpha=0.6, rasterized=True)
        em = trimesh.load(built[pid], force="mesh").vertices
        ax.scatter(em[:, 0], em[:, 2], s=1.0, c=col, alpha=0.85, rasterized=True)
        ax.axhline(0, color="#64748b", lw=1.0)
        ax.set_aspect("equal"); ax.set_xlim(4.6, 7.5); ax.set_ylim(-0.08, 1.35)
        ax.set_title(title, color="white", fontweight="bold", loc="left")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
    plt.tight_layout()
    out_png = os.path.join(QA_DIR, "sfm_tail_ab_qa.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
