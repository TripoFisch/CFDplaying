#!/usr/bin/env python3
"""
Build the 3-Truck Class 8 Semi Platoon Convoy (2004 Century + 2016 Cascadia + 2012 Coronado,
each pulling a full 53-ft dry van trailer, with Truck 2 & Truck 3 as separate OpenFOAM patches
so per_part_forces isolates Lead, Middle, AND Tail truck drag individually!)
and queue:
  - 12 Crosswind Drafting runs at 50 ft & 100 ft (+10 deg & +20 deg) across Civic, Ridgeline & Cascadia
  - 4 Detailed 2x Crosswind Drafting runs at 50 ft (+10 deg & +20 deg) for Ridgeline & Cascadia
  - 12 3-Truck Class 8 Platoon runs (10 ft / 25 ft / 50 ft / 100 ft at 0 deg + crosswinds +10 deg / +15 deg,
    including Detailed 2x at 10 / 25 / 50 ft!)

Usage:
  1) Build STLs + DB parts + Side-View QA image (does NOT queue runs yet):
       python3 build_platoon3_and_crosswind_drafting.py
  2) After syncing STLs & updated cfd_studio/*.py to all live RunPod pods, queue all 28 runs:
       python3 build_platoon3_and_crosswind_drafting.py --queue
"""
import argparse
import datetime
import json
import os
import shutil
import sqlite3
import urllib.request
import numpy as np
import trimesh

LIB_DIR = "/srv/cfd/library"
QA_DIR = "/tmp/platoon3_qa"
DB_PATH = "/srv/cfd/cfd_studio.db"
API_BASE = "http://127.0.0.1:8080"


def decimate_mesh(mesh, target_tris=95000):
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


def build_parts():
    os.makedirs(QA_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # Truck 1 (Lead): 2004 Freightliner Century Evo + 53' Dry Van (X = 0..~21.84m, Y centered)
    lead_src = "/srv/cfd/library/pass_rl_cen_base/passing_rl_cen_right_lane_semi.stl"
    lead_m = trimesh.load(lead_src, force="mesh")
    x1_rear = float(lead_m.bounds[1][0])
    print(f"Truck 1 (Lead Century + 53' Van): X=[{lead_m.bounds[0][0]:.2f}, {x1_rear:.2f}]m ({len(lead_m.faces)} tris)")

    # Truck 2 (Middle): 2016 Freightliner Cascadia Evo + 53' Dry Van
    cas_raw = trimesh.util.concatenate([
        trimesh.load("/srv/cfd/library/fl_cascadia_2016/freightliner_cascadia_base.stl", force="mesh"),
        trimesh.load("/srv/cfd/library/fl_cas_tr53/fl_cas_tr53.stl", force="mesh"),
    ])
    cas = decimate_mesh(cas_raw, 95000)
    cb = cas.bounds
    cas.apply_translation([-cb[0][0], -0.5 * (cb[0][1] + cb[1][1]), 0.0])
    cas_len = float(cas.bounds[1][0])
    print(f"Truck 2 (Middle Cascadia + 53' Van): L={cas_len:.2f}m, Z=[{cas.bounds[0][2]:.3f}, {cas.bounds[1][2]:.2f}]m ({len(cas.faces)} tris)")

    # Truck 3 (Tail): 2012 Freightliner Coronado + 53' Dry Van
    cor_raw = trimesh.util.concatenate([
        trimesh.load("/srv/cfd/library/fl_coronado_2012/freightliner_coronado_base.stl", force="mesh"),
        trimesh.load("/srv/cfd/library/fl_cor_tr53/fl_cor_tr53.stl", force="mesh"),
    ])
    cor = decimate_mesh(cor_raw, 95000)
    kb = cor.bounds
    cor.apply_translation([-kb[0][0], -0.5 * (kb[0][1] + kb[1][1]), 0.0])
    cor_len = float(cor.bounds[1][0])
    print(f"Truck 3 (Tail Coronado + 53' Van): L={cor_len:.2f}m, Z=[{cor.bounds[0][2]:.3f}, {cor.bounds[1][2]:.2f}]m ({len(cor.faces)} tris)")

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

    vid = "drafting_platoon3"
    base_pid = "draft_platoon3_base"
    bdir = os.path.join(LIB_DIR, base_pid)
    os.makedirs(bdir, exist_ok=True)
    bstl = os.path.join(bdir, "platoon3_truck1_century_lead.stl")
    shutil.copy2(lead_src, bstl)
    shutil.copy2("/srv/cfd/library/pass_rl_cen_base/part_transform.json", os.path.join(bdir, "part_transform.json"))
    upsert(
        base_pid,
        "3-Truck Class 8 Semi Platoon Convoy — Truck 1 Lead (2004 Century + 53' Van)",
        "platoon3_truck1_lead", "base", "base_vehicle",
        bstl, vid, base_pid, len(lead_m.faces), [round(float(x), 4) for x in lead_m.extents],
        "Lead semi-truck of 3-truck Class 8 highway platoon convoy (2004 Century + 53-ft trailer)"
    )

    gaps = [
        ("10ft",  3.048,  "3-Truck Platoon: 10 ft (3.0m) Tight Automated Convoy"),
        ("25ft",  7.620,  "3-Truck Platoon: 25 ft (7.6m) Close Highway Platoon"),
        ("50ft",  15.240, "3-Truck Platoon: 50 ft (15.2m) Standard Platoon"),
        ("100ft", 30.480, "3-Truck Platoon: 100 ft (30.5m) Safe 1-Second Convoy"),
    ]

    qa_rows = []
    for gcode, gap_m, gname in gaps:
        # Truck 2 (Middle): Cascadia placed gap_m behind Truck 1
        x2_nose = x1_rear + gap_m
        t2 = cas.copy()
        t2.apply_translation([x2_nose, 0.0, 0.0])
        x2_rear = float(t2.bounds[1][0])
        pid_mid = f"platoon3_mid_{gcode}"
        stl_mid, f_mid, ext_mid = save_stl(pid_mid, pid_mid, t2)
        upsert(
            pid_mid, f"{gname} — Truck 2 Middle (Cascadia)", pid_mid,
            "mod", "passing_pos", stl_mid, vid, base_pid, f_mid, ext_mid,
            f"Middle 2016 Cascadia + 53' Van drafting {gcode} ({gap_m:.1f}m) behind Lead Century"
        )

        # Truck 3 (Tail): Coronado placed gap_m behind Truck 2
        x3_nose = x2_rear + gap_m
        t3 = cor.copy()
        t3.apply_translation([x3_nose, 0.0, 0.0])
        x3_rear = float(t3.bounds[1][0])
        pid_tail = f"platoon3_tail_{gcode}"
        stl_tail, f_tail, ext_tail = save_stl(pid_tail, pid_tail, t3)
        upsert(
            pid_tail, f"Truck 3 Tail Rig ({gcode}): 2012 Coronado + 53' Van", pid_tail,
            "mod", "covers", stl_tail, vid, base_pid, f_tail, ext_tail,
            f"Tail 2012 Coronado + 53' Van drafting {gcode} ({gap_m:.1f}m) behind Middle Cascadia"
        )
        print(f"  Built {gcode:5s} 3-Truck Platoon: Truck1=[0..{x1_rear:.1f}m], Truck2=[{x2_nose:.1f}..{x2_rear:.1f}m], Truck3=[{x3_nose:.1f}..{x3_rear:.1f}m] (Total L={x3_rear:.1f}m)")
        qa_rows.append((gcode, gname, stl_mid, stl_tail, x3_rear))

    con.commit()
    con.close()

    # Render crisp 4-row Side-View QA Sheet showing ALL 3 TRUCKS at 10 / 25 / 50 / 100 ft!
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(18, 9.5), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    v1 = lead_m.vertices
    for ax, (gcode, gname, s2, s3, ltot) in zip(axes, qa_rows):
        ax.set_facecolor("#1e293b")
        v2 = trimesh.load(s2, force="mesh").vertices
        v3 = trimesh.load(s3, force="mesh").vertices
        ax.scatter(v1[::8, 0], v1[::8, 2], s=0.35, c="#38bdf8", alpha=0.80, label="Truck 1 (Lead): 2004 Century + 53' Van", rasterized=True)
        ax.scatter(v2[::8, 0], v2[::8, 2], s=0.35, c="#22c55e", alpha=0.85, label="Truck 2 (Middle): 2016 Cascadia + 53' Van", rasterized=True)
        ax.scatter(v3[::8, 0], v3[::8, 2], s=0.35, c="#f59e0b", alpha=0.85, label="Truck 3 (Tail): 2012 Coronado + 53' Van", rasterized=True)
        ax.axhline(0, color="#64748b", lw=1.0)
        ax.set_aspect("equal")
        ax.set_xlim(-2, 130)
        ax.set_ylim(-0.3, 5.4)
        ax.set_title(f"{gname}  (Total Convoy Length = {ltot:.1f} m / {ltot*3.28084:.0f} ft)", color="white", fontsize=10, fontweight="bold", loc="left")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        if gcode == "10ft":
            ax.legend(loc="upper right", fontsize=8, markerscale=5, facecolor="#0f172a", labelcolor="white", ncol=3)
    plt.tight_layout()
    out_png = os.path.join(QA_DIR, "platoon3_qa.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    print(f"Saved QA sheet -> {out_png}")


def queue_runs():
    existing = json.loads(urllib.request.urlopen(f"{API_BASE}/api/runs", timeout=15).read())
    existing_names = {r.get("name") for r in existing if r.get("status") not in ("failed", "canceled")}

    jobs = []

    # 1. Crosswind Drafting at 50 ft & 100 ft on existing 2-vehicle drafting setups (+10 deg & +20 deg, 70 mph)
    cw_specs = [
        ("draft_rl_cen_base",  "draft_rl_cen",  "2020 Ridgeline (TrueAsBuilt) Drafting 2004 Century 18-Wheeler", True),
        ("draft_civ_cen_base", "draft_civ_cen", "1991 Honda Civic Drafting 2004 Century 18-Wheeler", False),
        ("draft_cas_cen_base", "draft_cas_cen", "2016 Cascadia 18-Wheeler Platooning 2004 Century 18-Wheeler", True),
    ]
    for base_pid, pfx, label, add_2x_50 in cw_specs:
        for gcode, glabel in [("50ft", "Gap 3: 50 ft (15.2m) Highway Draft"), ("100ft", "Gap 4: 100 ft (30.5m) Safe 1-Second Follow")]:
            for yaw, ylbl in [(10.0, "+10deg Crosswind (12 mph)"), (20.0, "+20deg I-80 Crosswind (25 mph)")]:
                jobs.append({
                    "name": f"{label} — {glabel} — {ylbl} (Quick Aero, 70 mph)",
                    "preset": "quick_aero",
                    "part_ids": [base_pid, f"{pfx}_{gcode}"],
                    "speed_mph": 70.0,
                    "yaw_deg": yaw,
                })
                if add_2x_50 and gcode == "50ft":
                    jobs.append({
                        "name": f"{label} — {glabel} — {ylbl} (Detailed 2x, 70 mph)",
                        "preset": "eng_aero",
                        "part_ids": [base_pid, f"{pfx}_{gcode}"],
                        "speed_mph": 70.0,
                        "yaw_deg": yaw,
                    })

    # 2. NEW 3-Truck Class 8 Platoon Convoy (10 ft, 25 ft, 50 ft, 100 ft @ 0 deg + crosswinds +10 deg / +15 deg!)
    platoon_plan = [
        ("10ft",  "10 ft (3.0m) Tight Convoy",      [(0.0, "0deg Calm", "quick_aero"), (0.0, "0deg Calm", "eng_aero"), (10.0, "+10deg Crosswind", "quick_aero"), (15.0, "+15deg Crosswind", "quick_aero")]),
        ("25ft",  "25 ft (7.6m) Close Platoon",     [(0.0, "0deg Calm", "quick_aero"), (0.0, "0deg Calm", "eng_aero"), (10.0, "+10deg Crosswind", "quick_aero"), (15.0, "+15deg Crosswind", "quick_aero")]),
        ("50ft",  "50 ft (15.2m) Standard Platoon", [(0.0, "0deg Calm", "quick_aero"), (0.0, "0deg Calm", "eng_aero"), (10.0, "+10deg Crosswind", "quick_aero")]),
        ("100ft", "100 ft (30.5m) Safe Convoy",     [(0.0, "0deg Calm", "quick_aero")]),
    ]
    for gcode, glbl, runs_cfg in platoon_plan:
        for yaw, ylbl, preset in runs_cfg:
            ptag = "Detailed 2x" if preset == "eng_aero" else "Quick Aero"
            jobs.append({
                "name": f"3-Truck Class 8 Platoon Convoy (Century+Cascadia+Coronado) — {glbl} — {ylbl} ({ptag}, 70 mph)",
                "preset": preset,
                "part_ids": ["draft_platoon3_base", f"platoon3_mid_{gcode}", f"platoon3_tail_{gcode}"],
                "speed_mph": 70.0,
                "yaw_deg": yaw,
            })

    queued_cnt = 0
    skipped_cnt = 0
    for j in jobs:
        if j["name"] in existing_names:
            skipped_cnt += 1
            continue
        payload = json.dumps({
            "name": j["name"],
            "preset": j["preset"],
            "part_ids": j["part_ids"],
            "speed_mph": j["speed_mph"],
            "yaw_deg": j["yaw_deg"],
            "n_cores": 20,
        }).encode("utf-8")
        req = urllib.request.Request(f"{API_BASE}/api/runs", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            res = json.loads(resp.read())
            queued_cnt += 1
            print(f"  Queued [{queued_cnt:2d}] {res['id'][:10]} ({j['preset']:10s} yaw={j['yaw_deg']:+.0f}deg) | {j['name']}")
    print(f"Done queuing: {queued_cnt} queued, {skipped_cnt} already existed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", action="store_true", help="Queue all 28 crosswind drafting & 3-truck platoon runs")
    args = ap.parse_args()
    if args.queue:
        queue_runs()
    else:
        build_parts()
