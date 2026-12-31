#!/usr/bin/env python3
"""
Build & register Batch 5 Verified Porsche Milestones (1971 917K, 1975 930 Turbo,
1988 959, 2015 918 Spyder) on cfd-compute, with canonical nose-left (+X nose->tail),
Y=0 centered, Z=-0.012m tire contact grounding, clean decimation (~150k tris),
and 4-car 3-view visual QA verification.
"""
import datetime
import json
import os
import sqlite3
from pathlib import Path
import numpy as np
import trimesh

RAW = Path("/tmp/batch5_raw")
EXT = Path("/tmp/batch5_ext")
LIB = Path("/srv/cfd/library")
QA = Path("/tmp/batch5_qa")
QA.mkdir(parents=True, exist_ok=True)


def decimate_mesh(mesh: trimesh.Trimesh, target_faces: int = 155000) -> trimesh.Trimesh:
    if len(mesh.faces) <= target_faces + 15000:
        return mesh
    try:
        import fast_simplification
        v_out, f_out = fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=target_faces)
        out = trimesh.Trimesh(vertices=v_out, faces=f_out, process=True)
        out.fix_normals()
        return out
    except Exception:
        pass
    import pyvista as pv
    f_pv = np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]).ravel()
    pm = pv.PolyData(mesh.vertices, f_pv)
    ratio = max(0.05, min(0.96, 1.0 - float(target_faces) / float(len(mesh.faces))))
    pm = pm.decimate_pro(ratio, preserve_topology=False).triangulate()
    f_arr = pm.faces.reshape(-1, 4)[:, 1:]
    out = trimesh.Trimesh(vertices=np.array(pm.points), faces=f_arr, process=True)
    out.fix_normals()
    return out


def canonicalize(mesh: trimesh.Trimesh, target_len_m: float, l_axis: int, w_axis: int, h_axis: int, flip_x: bool = False) -> trimesh.Trimesh:
    v = mesh.vertices.copy()
    nx = -v[:, l_axis] if flip_x else v[:, l_axis]
    ny = v[:, w_axis]
    nz = v[:, h_axis]
    # Check handedness: keep outward normals
    basis = np.zeros((3, 3))
    basis[0, l_axis] = -1.0 if flip_x else 1.0
    basis[1, w_axis] = 1.0
    basis[2, h_axis] = 1.0
    faces = mesh.faces.copy()
    if np.linalg.det(basis) < 0:
        faces = faces[:, ::-1]
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=faces, process=True)
    out.fix_normals()

    # Scale uniformly to exact factory length
    cur_len = float(out.extents[0])
    out.apply_scale(target_len_m / cur_len)

    # Canonical placement: X_min = 0.0 (nose at 0 -> tail at +L), Y centered, Z_min = -0.012m
    bmin, bmax = out.bounds
    out.apply_translation([-bmin[0], -0.5 * (bmin[1] + bmax[1]), -(bmin[2] + 0.012)])
    return out


def detect_nose_flip(mesh: trimesh.Trimesh) -> bool:
    """Cars have lower front nose (hood) than rear deck/roof/spoiler.
    Compare 95th-percentile Z in front 18% vs rear 18% of X."""
    v = mesh.vertices
    xmin, xmax = float(v[:, 0].min()), float(v[:, 0].max())
    L = xmax - xmin
    z_lo = float(np.percentile(v[v[:, 0] < xmin + 0.18 * L][:, 2], 95))
    z_hi = float(np.percentile(v[v[:, 0] > xmax - 0.18 * L][:, 2], 95))
    # Nose should be at X_min (lower Z); if X_min is taller than X_max, flip!
    return z_lo > z_hi


SPECS = [
    {
        "id": "porsche_917k_1971",
        "name": "1971 Porsche 917K (Gulf Le Mans) Base",
        "src": EXT / "porsche-917-gulf20250808-1-g3dasl/GrigaWakka/porsche-917-gulf/917print-Alles.stl",
        "target_len_m": 4.290,
        "axes": (2, 0, 1),  # L=2, W=0, H=1
        "desc": "1971 Porsche 917K Gulf Le Mans coupe (GrigaWakka, Cults3D) with dual rear stabilizer fins, scaled to 4.290 m.",
    },
    {
        "id": "porsche_930_turbo_1975",
        "name": "1975 Porsche 911 (930) Turbo Whale Tail Base",
        "src": EXT / "porsche-930-motor_head20251107-1-mjcq1o/Motor_head/porsche-930-motor_head/Porsche 930.stl",
        "target_len_m": 4.291,
        "axes": (0, 1, 2),  # L=0, W=1, H=2
        "desc": "1975 Porsche 911 (930) Turbo widebody with iconic whale-tail spoiler (Motor_head, Cults3D), scaled to 4.291 m.",
    },
    {
        "id": "porsche_959_1988",
        "name": "1988 Porsche 959 Base",
        "src": RAW / "Porsche 959 v1.stl",
        "target_len_m": 4.260,
        "axes": (1, 0, 2),  # L=1, W=0, H=2
        "desc": "1988 Porsche 959 zero-lift supercar with integrated rear hoop wing and flush underbody, scaled to 4.260 m.",
    },
    {
        "id": "porsche_918_spyder_2015",
        "name": "2015 Porsche 918 Spyder Base",
        "src": RAW / "Porsche 918.stl",
        "target_len_m": 4.643,
        "axes": (1, 0, 2),  # L=1, W=0, H=2
        "desc": "2015 Porsche 918 Spyder hybrid hypercar with top-exit exhausts and sculpted diffuser, scaled to 4.643 m.",
    },
]


def main():
    conn = sqlite3.connect("/srv/cfd/cfd_studio.db")
    conn.row_factory = sqlite3.Row
    ref = dict(conn.execute("SELECT * FROM parts WHERE id='porsche_904_gts'").fetchone())
    cols = list(ref.keys())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(SPECS), 3, figsize=(15, 3.6 * len(SPECS)), dpi=120)
    fig.patch.set_facecolor("#0f172a")

    results = []
    for row_i, sp in enumerate(SPECS):
        m_raw = trimesh.load(str(sp["src"]), force="mesh")
        l_a, w_a, h_a = sp["axes"]
        m_can = canonicalize(m_raw, sp["target_len_m"], l_a, w_a, h_a, flip_x=False)
        flipped = False
        if detect_nose_flip(m_can):
            m_can = canonicalize(m_raw, sp["target_len_m"], l_a, w_a, h_a, flip_x=True)
            flipped = True
        m_dec = decimate_mesh(m_can, target_faces=155000)

        out_dir = LIB / sp["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        out_stl = out_dir / f"{sp['id']}.stl"
        m_dec.export(str(out_stl))
        (out_dir / "part_transform.json").write_text(json.dumps({
            "unit_label": "m", "unit_scale": 1.0,
            "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
            "ground_clip_m": 0.0, "center_y": False, "shift_x_nose_to_zero": False,
            "origin_offset": [0.0, 0.0, 0.0], "auto_computed": True,
        }, indent=2), encoding="utf-8")

        p = dict(ref)
        p["id"] = sp["id"]
        p["name"] = sp["name"]
        if "slug" in p: p["slug"] = sp["id"]
        if "stl_path" in p: p["stl_path"] = str(out_stl)
        if "filename" in p: p["filename"] = out_stl.name
        if "description" in p: p["description"] = sp["desc"]
        if "n_triangles" in p: p["n_triangles"] = int(len(m_dec.faces))
        if "tri_count" in p: p["tri_count"] = int(len(m_dec.faces))
        if "file_size_bytes" in p: p["file_size_bytes"] = out_stl.stat().st_size
        if "bounds_json" in p:
            p["bounds_json"] = json.dumps({"min": m_dec.bounds[0].tolist(), "max": m_dec.bounds[1].tolist()})
        if "created_at" in p:
            p["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        placeholders = ",".join("?" for _ in cols)
        conn.execute(f"INSERT OR REPLACE INTO parts ({','.join(cols)}) VALUES ({placeholders})", [p[c] for c in cols])

        L, W, H = m_dec.extents.tolist()
        rec = {"id": sp["id"], "faces": len(m_dec.faces), "L": round(L, 3), "W": round(W, 3), "H": round(H, 3), "flipped": flipped}
        results.append(rec)
        print(f"BUILT {sp['id']:24s} | {len(m_dec.faces):7,} tris | {L:.3f} x {W:.3f} x {H:.3f} m | flipped={flipped}", flush=True)

        v = m_dec.vertices
        step = max(1, len(v) // 35000)
        vs = v[::step]
        for ci in range(3):
            ax = axes[row_i, ci]
            ax.set_facecolor("#1e293b"); ax.tick_params(colors="#cbd5e1", labelsize=7); ax.set_aspect("equal")
        axes[row_i, 0].scatter(vs[:, 0], vs[:, 2], s=0.45, c="#38bdf8", alpha=0.75)
        axes[row_i, 0].axhline(0, color="#facc15", lw=0.8)
        axes[row_i, 0].set_title(f"{sp['id']} SIDE (Nose Left! {L:.2f}x{W:.2f}x{H:.2f}m)", color="white", fontsize=8.5)
        axes[row_i, 1].scatter(vs[:, 0], vs[:, 1], s=0.45, c="#a7f3d0", alpha=0.75)
        axes[row_i, 1].axhline(0, color="#facc15", lw=0.6, ls=":")
        axes[row_i, 1].set_title(f"TOP ({len(m_dec.faces):,} tris)", color="white", fontsize=8.5)
        axes[row_i, 2].scatter(vs[:, 1], vs[:, 2], s=0.45, c="#fcd34d", alpha=0.75)
        axes[row_i, 2].axhline(0, color="#facc15", lw=0.8)
        axes[row_i, 2].set_title("FRONT/REAR (Grounded Z=0)", color="white", fontsize=8.5)

    conn.commit()
    plt.tight_layout()
    out_png = QA / "batch5_verified_4porsches.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved final QA sheet: {out_png}")


if __name__ == "__main__":
    main()
