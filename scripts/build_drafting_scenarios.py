#!/usr/bin/env python3
"""
Build the 3 Highway Drafting / Slipstreaming Scenarios (4 following distances each = 12 positions)
behind the 2004 Freightliner Century Evo + 53-ft Dry Van Semi-Trailer (Y = 0.0m, X = 0..21.84m):
  1. 1991 Honda Civic Sedan (EF) drafting at 10 ft (3.0m), 25 ft (7.6m), 50 ft (15.2m), 100 ft (30.5m)
  2. 2020 Honda Ridgeline (TrueAsBuilt 10-Mod) drafting at 10 ft, 25 ft, 50 ft, 100 ft
  3. 2016 Freightliner Cascadia Evo + 53' Van (Truck Platooning!) drafting at 10 ft, 25 ft, 50 ft, 100 ft

Each following vehicle is a separate OpenFOAM mod patch so per_part_forces automatically records
the EXACT isolated Drag, Lift & MPG savings on the following vehicle at every distance!
"""
import datetime
import json
import os
import shutil
import sqlite3
import numpy as np
import trimesh

LIB_DIR = "/srv/cfd/library"
QA_DIR = "/tmp/drafting_qa"
DB_PATH = "/srv/cfd/cfd_studio.db"


def decimate_mesh(mesh, target_tris=120000):
    if len(mesh.faces) <= target_tris:
        return mesh
    try:
        import pyvista as pv
        faces_pv = np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]).ravel()
        pm = pv.PolyData(mesh.vertices, faces_pv).decimate_pro(
            min(0.85, 1.0 - float(target_tris) / float(len(mesh.faces))),
            preserve_topology=False,
        ).triangulate()
        f_arr = pm.faces.reshape(-1, 4)[:, 1:]
        out = trimesh.Trimesh(vertices=np.array(pm.points), faces=f_arr, process=True)
        out.fix_normals()
        return out
    except Exception:
        return mesh


def save_stl(pid, slug, mesh):
    d = os.path.join(LIB_DIR, pid)
    os.makedirs(d, exist_ok=True)
    stl_p = os.path.join(d, f"{slug}.stl")
    mesh.export(stl_p)
    meta = {
        "unit_label": "m", "unit_scale": 1.0,
        "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
        "ground_clip_m": 0.0, "center_y": False, "shift_x_nose_to_zero": False,
        "origin_offset": [0.0, 0.0, 0.0], "auto_computed": True,
    }
    with open(os.path.join(d, "part_transform.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return stl_p, len(mesh.faces), [round(float(x), 4) for x in mesh.extents]


def main():
    os.makedirs(QA_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # Reuse the clean 2004 Century + 53' Van lead rig!
    lead_src = "/srv/cfd/library/pass_rl_cen_base/passing_rl_cen_right_lane_semi.stl"
    lead_m = trimesh.load(lead_src, force="mesh")
    x_tr_rear = float(lead_m.bounds[1][0])  # ~21.84m
    print(f"Lead 2004 Century + 53' Van rear door X = {x_tr_rear:.3f} m ({len(lead_m.faces)} tris)")

    # Load 3 canonical following vehicles (X_min=0, Y=0, Z_min=-0.012)
    civ = decimate_mesh(trimesh.load("/srv/cfd/library/civic1991/civic_1991_sedan_base.stl", force="mesh"), 85000)

    # Reuse canonical TrueAsBuilt Ridgeline from pass_rl_fla_p1 (shifted back to origin!)
    rl = trimesh.load("/srv/cfd/library/pass_rl_fla_p1/pass_rl_fla_p1.stl", force="mesh")
    rb = rl.bounds
    rl.apply_translation([-rb[0][0], -0.5 * (rb[0][1] + rb[1][1]), 0.0])

    # Build 2016 Cascadia + 53' Van follower rig!
    cas = decimate_mesh(trimesh.util.concatenate([
        trimesh.load("/srv/cfd/library/fl_cascadia_2016/freightliner_cascadia_base.stl", force="mesh"),
        trimesh.load("/srv/cfd/library/fl_cas_tr53/fl_cas_tr53.stl", force="mesh"),
    ]), 125000)

    def upsert(pid, name, slug, role, cat, stl_p, vid, base_pid, faces, ext, notes):
        st = {
            "vehicle_id": vid,
            "custom_transform": {
                "unit_label": "m", "unit_scale": 1.0, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
                "ground_clip_m": 0.0, "center_y": False, "shift_x_nose_to_zero": False,
                "origin_offset": [0.0, 0.0, 0.0], "auto_computed": True, "base_part_id": base_pid,
            },
            "faces": faces, "extents": ext, "guessed_unit": "m",
        }
        con.execute("""
            INSERT INTO parts (id, name, slug, role, category, original_filename, raw_path, stl_path, notes, stats_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name, slug=excluded.slug, role=excluded.role, category=excluded.category,
                original_filename=excluded.original_filename, raw_path=excluded.raw_path, stl_path=excluded.stl_path,
                notes=excluded.notes, stats_json=excluded.stats_json
        """, (pid, name, slug, role, cat, os.path.basename(stl_p), stl_p, stl_p, notes, json.dumps(st), now))

    gaps = [
        ("10ft",  3.048,  "Gap 1: 10 ft (3.0m) Extreme Tailgate Draft"),
        ("25ft",  7.620,  "Gap 2: 25 ft (7.6m) Aggressive Platoon Draft"),
        ("50ft",  15.240, "Gap 3: 50 ft (15.2m) Highway Draft"),
        ("100ft", 30.480, "Gap 4: 100 ft (30.5m) Safe 1-Second Follow"),
    ]

    scenarios = [
        ("drafting_civ_cen", "draft_civ_cen_base", "1991 Honda Civic Drafting 2004 Century 18-Wheeler", "draft_civ", civ),
        ("drafting_rl_cen",  "draft_rl_cen_base",  "2020 Ridgeline (TrueAsBuilt) Drafting 2004 Century 18-Wheeler", "draft_rl", rl),
        ("drafting_cas_cen", "draft_cas_cen_base", "2016 Cascadia 18-Wheeler Platooning 2004 Century 18-Wheeler", "draft_cas", cas),
    ]

    manifest = []
    for vid, base_pid, label, prefix, fol_mesh in scenarios:
        bdir = os.path.join(LIB_DIR, base_pid)
        os.makedirs(bdir, exist_ok=True)
        bstl = os.path.join(bdir, f"{vid}_lead_semi.stl")
        shutil.copy2(lead_src, bstl)
        shutil.copy2("/srv/cfd/library/pass_rl_cen_base/part_transform.json", os.path.join(bdir, "part_transform.json"))
        upsert(
            base_pid, f"{label} (Lead 53' Semi Base)", f"{vid}_lead", "base", "base_vehicle",
            bstl, vid, base_pid, len(lead_m.faces), [round(float(x), 4) for x in lead_m.extents],
            f"Highway drafting lead 2004 Century + 53-ft trailer base ({label})"
        )
        pos_list = []
        for gcode, gap_m, gname in gaps:
            pid = f"{prefix}_cen_{gcode}"
            fm = fol_mesh.copy()
            fm.apply_translation([x_tr_rear + gap_m, 0.0, 0.0])
            pstl, pf, pext = save_stl(pid, pid, fm)
            upsert(
                pid, gname, pid, "mod", "passing_pos", pstl, vid, base_pid, pf, pext,
                f"Following vehicle drafting {gcode} ({gap_m:.1f}m) behind 2004 Century 53-ft trailer"
            )
            pos_list.append({"part_id": pid, "name": gname, "gap_m": gap_m, "stl_path": pstl})
            print(f"  Built {pid:20s}: {label} — {gname} (X_nose={x_tr_rear + gap_m:.1f}m, {pf} tris)")
        manifest.append({"vehicle_id": vid, "base_part_id": base_pid, "label": label, "base_stl": bstl, "positions": pos_list})

    con.commit()
    con.close()
    with open(os.path.join(QA_DIR, "drafting_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # Render crisp 3-panel Side-View QA sheet showing all 4 drafting distances for Civic, Ridgeline & Cascadia Platoon!
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(16, 9), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    colors = ["#f43f5e", "#f59e0b", "#22c55e", "#38bdf8"]
    bv = lead_m.vertices
    for ax, sc in zip(axes, manifest):
        ax.set_facecolor("#1e293b")
        ax.scatter(bv[::6, 0], bv[::6, 2], s=0.35, c="#cbd5e1", alpha=0.65, label="Lead 2004 Century + 53' Van", rasterized=True)
        for pos, col in zip(sc["positions"], colors):
            ev = trimesh.load(pos["stl_path"], force="mesh").vertices
            st = max(1, len(ev) // 10000)
            ax.scatter(ev[::st, 0], ev[::st, 2], s=0.55, c=col, alpha=0.85, label=pos["name"], rasterized=True)
        ax.axhline(0, color="#64748b", lw=1.0)
        ax.set_aspect("equal"); ax.set_xlim(-2, 76); ax.set_ylim(-0.3, 5.2)
        ax.set_title(sc["label"] + " (Side View: 10 ft / 25 ft / 50 ft / 100 ft Drafting Gaps)", color="white", fontsize=10, fontweight="bold", loc="left")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.legend(loc="upper right", fontsize=7.5, markerscale=4, facecolor="#0f172a", labelcolor="white", ncol=3)
    plt.tight_layout()
    out_png = os.path.join(QA_DIR, "drafting_qa.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
