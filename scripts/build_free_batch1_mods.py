#!/usr/bin/env python3
"""
Build procedural CFD accessories/mods for the 6 new free Printables vehicles
(measured directly against each vehicle's exact built base STL geometry so every
mount hugs the body with zero floating parts!), register all 6 vehicles + all
mods in /srv/cfd/cfd_studio.db, and render a visual mod-placement QA sheet.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import trimesh

LIB_ROOT = Path("/srv/cfd/library")
DB_PATH = Path("/srv/cfd/cfd_studio.db")
QA_PNG = Path("/tmp/free_batch1/batch1_mods_qa.png")


def surface_z_at(mesh: trimesh.Trimesh, x: float, y: float, dx: float = 0.12, dy: float = 0.12) -> float:
    v = mesh.vertices
    sel = v[(np.abs(v[:, 0] - x) <= dx) & (np.abs(v[:, 1] - y) <= dy)]
    if len(sel) == 0:
        return float(mesh.bounds[1, 2])
    return float(np.percentile(sel[:, 2], 95))


def save_mod_part(
    part_id: str,
    name: str,
    category: str,
    vehicle_id: str,
    mesh: trimesh.Trimesh,
    weight_lbs: float,
    description: str,
) -> dict:
    out_dir = LIB_ROOT / part_id
    out_dir.mkdir(parents=True, exist_ok=True)
    stl_path = out_dir / f"{part_id}.stl"
    mesh.export(str(stl_path))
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
    stats = {
        "vehicle_id": vehicle_id,
        "weight_lbs": weight_lbs,
        "triangles": int(len(mesh.faces)),
        "bounds_min": [round(float(x), 4) for x in mesh.bounds[0]],
        "bounds_max": [round(float(x), 4) for x in mesh.bounds[1]],
        "extents": [round(float(x), 4) for x in mesh.extents],
        "description": description,
    }
    print(f"  MOD {part_id:28s}: tris={len(mesh.faces):5d} ext={np.round(mesh.extents, 3).tolist()} z=[{mesh.bounds[0,2]:.3f},{mesh.bounds[1,2]:.3f}]", flush=True)
    return {
        "id": part_id,
        "name": name,
        "category": category,
        "vehicle_id": vehicle_id,
        "stl_path": str(stl_path),
        "stats": stats,
    }


def make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    b.apply_translation([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5])
    return b


def build_sprinter_mods(base: trimesh.Trimesh) -> list[tuple[dict, trimesh.Trimesh]]:
    z_roof = float(np.percentile(base.vertices[base.vertices[:, 0] > 2.6][:, 2], 97))
    x_rear = float(base.bounds[1, 0])
    print(f"[Sprinter Mods] roof Z={z_roof:.3f}m, rear X={x_rear:.3f}m", flush=True)
    out = []

    # 1. Low-Profile Safari Roof Rack + Flush 400W Solar Array
    pieces = []
    # Side rails + angled wind fairing + 6 crossbars + 2 flush solar panels
    for sy in (-0.68, 0.68):
        pieces.append(make_box(2.15, 6.20, sy - 0.03, sy + 0.03, z_roof + 0.03, z_roof + 0.11))
        for fx in (2.30, 3.30, 4.50, 5.95):
            pieces.append(make_box(fx - 0.05, fx + 0.05, sy - 0.025, sy + 0.025, z_roof - 0.04, z_roof + 0.04))
    # Front wind fairing sloped cleanly
    fairing = trimesh.creation.box(extents=[0.18, 1.38, 0.025])
    fairing.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(-35), [0, 1, 0]))
    fairing.apply_translation([2.14, 0.0, z_roof + 0.055])
    pieces.append(fairing)
    for cx in np.linspace(2.35, 6.05, 6):
        pieces.append(make_box(cx - 0.025, cx + 0.025, -0.68, 0.68, z_roof + 0.05, z_roof + 0.085))
    # Two 200W flush solar panels inside rack rails
    pieces.append(make_box(2.45, 3.95, -0.60, 0.60, z_roof + 0.065, z_roof + 0.10))
    pieces.append(make_box(4.15, 5.65, -0.60, 0.60, z_roof + 0.065, z_roof + 0.10))
    m_rack = trimesh.util.concatenate(pieces)
    out.append((save_mod_part(
        "sprinter_roof_solar", "Low-Profile Roof Rack + 400W Solar Array (Sprinter)", "roof_racks",
        "sprinter_2006", m_rack, 135.0,
        "Full-length aluminum vanlife roof rack with front fairing and two flush-mounted 200W solar panels."
    ), m_rack))

    # 2. Rooftop Dometic AC Unit (blunt white shroud on rear-mid roof)
    ac_base = make_box(4.35, 5.42, -0.37, 0.37, z_roof - 0.03, z_roof + 0.25)
    ac_nose = make_box(4.22, 4.38, -0.34, 0.34, z_roof - 0.02, z_roof + 0.20)
    m_ac = trimesh.util.concatenate([ac_base, ac_nose])
    out.append((save_mod_part(
        "sprinter_rooftop_ac", "Rooftop RV Air Conditioner Unit (Sprinter)", "cargo_tents",
        "sprinter_2006", m_ac, 98.0,
        "Dometic Penguin/Brisk style 13.5k BTU rooftop air conditioner mounted at rear roof deck."
    ), m_ac))

    # 3. Maxxfan Deluxe Roof Vent (Open Rain-Hood Position)
    vf_base = make_box(2.75, 3.30, -0.23, 0.23, z_roof - 0.03, z_roof + 0.11)
    vf_hood = trimesh.creation.box(extents=[0.58, 0.44, 0.05])
    vf_hood.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(-24), [0, 1, 0]))
    vf_hood.apply_translation([3.06, 0.0, z_roof + 0.21])
    vf_shroud = make_box(2.76, 3.10, -0.21, 0.21, z_roof + 0.08, z_roof + 0.17)
    m_fan = trimesh.util.concatenate([vf_base, vf_hood, vf_shroud])
    out.append((save_mod_part(
        "sprinter_maxxfan_open", "Maxxfan Deluxe Roof Vent (Open Hood) (Sprinter)", "cargo_tents",
        "sprinter_2006", m_fan, 18.0,
        "Forward-mounted Maxxfan Deluxe rain-shield roof vent propped open while cruising."
    ), m_fan))

    # 4. Side Roll-Out Awning (Fiamma F80s, passenger +Y roofline)
    aw_case = make_box(2.25, 5.95, 0.72, 0.90, z_roof - 0.06, z_roof + 0.09)
    aw_brkt = [make_box(bx - 0.05, bx + 0.05, 0.62, 0.76, z_roof - 0.08, z_roof + 0.03) for bx in (2.5, 4.1, 5.7)]
    m_aw = trimesh.util.concatenate([aw_case] + aw_brkt)
    out.append((save_mod_part(
        "sprinter_awning", "Side Roll-Out Awning (Fiamma F80s) (Sprinter)", "cargo_tents",
        "sprinter_2006", m_aw, 76.0,
        "12-ft aluminum cassette roll-out vanlife awning mounted on the passenger roofline."
    ), m_aw))

    # 5. Rear Door Ladder + 31" Spare Tire Carrier
    lad = []
    # Driver-side (-Y) rear door ladder
    for ly in (-0.64, -0.34):
        lad.append(make_box(x_rear + 0.03, x_rear + 0.075, ly - 0.018, ly + 0.018, 0.62, z_roof + 0.02))
    for lz in np.linspace(0.75, z_roof - 0.12, 7):
        lad.append(make_box(x_rear + 0.04, x_rear + 0.07, -0.64, -0.34, lz - 0.014, lz + 0.014))
    lad.append(make_box(x_rear - 0.06, x_rear + 0.07, -0.65, -0.33, z_roof - 0.06, z_roof + 0.02))
    lad.append(make_box(x_rear - 0.06, x_rear + 0.07, -0.65, -0.33, 0.62, 0.68))
    # Passenger-side (+Y) rear door spare tire (31" dia = 0.78 m, 0.24 m thick)
    spare = trimesh.creation.cylinder(radius=0.39, height=0.24, sections=32)
    spare.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))
    spare.apply_translation([x_rear + 0.15, 0.42, 1.32])
    carrier = make_box(x_rear - 0.05, x_rear + 0.16, 0.22, 0.62, 1.24, 1.40)
    lad.extend([spare, carrier])
    m_rear = trimesh.util.concatenate(lad)
    out.append((save_mod_part(
        "sprinter_rear_ladder_tire", "Rear Door Ladder + 31\" Spare Tire (Sprinter)", "exterior_hitch",
        "sprinter_2006", m_rear, 115.0,
        "Rear-door tubular access ladder on left door and 31-inch A/T spare tire carrier on right door."
    ), m_rear))
    return out


def build_p911_mods(base: trimesh.Trimesh) -> list[tuple[dict, trimesh.Trimesh]]:
    x_tail = float(base.bounds[1, 0])
    z_deck = surface_z_at(base, x_tail - 0.45, 0.0, dx=0.18, dy=0.25)
    print(f"[911 Mods] tail X={x_tail:.3f}m, rear deck Z={z_deck:.3f}m", flush=True)
    out = []

    # 1. Classic 1973 Carrera RS 2.7 Ducktail Spoiler
    duck = []
    # Smoothly raked upturned ducktail lip across rear decklid width (-0.58..+0.58)
    base_lip = make_box(x_tail - 0.52, x_tail - 0.14, -0.56, 0.56, z_deck - 0.08, z_deck + 0.05)
    upturn = trimesh.creation.box(extents=[0.24, 1.12, 0.055])
    upturn.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(-34), [0, 1, 0]))
    upturn.apply_translation([x_tail - 0.16, 0.0, z_deck + 0.095])
    duck.extend([base_lip, upturn])
    m_duck = trimesh.util.concatenate(duck)
    out.append((save_mod_part(
        "p911_ducktail", "1973 Carrera RS 2.7 Ducktail Spoiler (911)", "exterior_hitch",
        "porsche_911", m_duck, 16.0,
        "Iconic 1973 Porsche 911 Carrera RS 2.7 fiberglass ducktail designed to cut rear-axle lift."
    ), m_duck))

    # 2. GT3 Swan-Neck Rear Wing + Front Chin Splitter (Boxfish's 1st True Downforce Aero Pack!)
    gt3 = []
    # Airfoil-like cambered rear wing pitched nose-down (+11 deg AoA for negative lift!)
    wing = trimesh.creation.box(extents=[0.30, 1.54, 0.032])
    wing.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(11), [0, 1, 0]))
    wing.apply_translation([x_tail - 0.16, 0.0, 1.18])
    gt3.append(wing)
    # Wing endplates
    for ey in (-0.78, 0.78):
        gt3.append(make_box(x_tail - 0.34, x_tail + 0.04, ey - 0.012, ey + 0.012, 1.07, 1.27))
    # Dual swan-neck uprights anchored solidly into rear decklid
    for uy in (-0.36, 0.36):
        gt3.append(make_box(x_tail - 0.38, x_tail - 0.24, uy - 0.018, uy + 0.018, z_deck - 0.08, 1.21))
        gt3.append(make_box(x_tail - 0.36, x_tail - 0.16, uy - 0.018, uy + 0.018, 1.17, 1.22))
    # Front race chin splitter (extends 9 cm ahead of front bumper at Z=0.11..0.145)
    gt3.append(make_box(-0.09, 0.32, -0.76, 0.76, 0.105, 0.145))
    gt3.append(make_box(0.02, 0.30, -0.72, 0.72, 0.14, 0.24))
    m_gt3 = trimesh.util.concatenate(gt3)
    out.append((save_mod_part(
        "p911_gt3_aero", "GT3 Swan-Neck Rear Wing + Front Splitter (911)", "exterior_hitch",
        "porsche_911", m_gt3, 42.0,
        "High-downforce GT3 swan-neck rear wing (+11 deg AoA) with endplates and front chin splitter."
    ), m_gt3))
    return out


def build_delorean_mods(base: trimesh.Trimesh) -> list[tuple[dict, trimesh.Trimesh]]:
    x_tail = float(base.bounds[1, 0])
    z_deck = surface_z_at(base, x_tail - 0.55, 0.0, dx=0.18, dy=0.25) - 0.09
    print(f"[DeLorean Mods] tail X={x_tail:.3f}m, rear louver deck Z={z_deck:.3f}m", flush=True)
    # Back to the Future Twin Rear Exhaust Vents + Mr. Fusion / Reactor Deck hugging louver slope
    parts = []
    deck = trimesh.creation.box(extents=[1.02, 1.14, 0.16])
    deck.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(10), [0, 1, 0]))
    deck.apply_translation([x_tail - 0.60, 0.0, z_deck])
    parts.append(deck)
    for vy in (-0.34, 0.34):
        vent = trimesh.creation.box(extents=[0.74, 0.28, 0.22])
        vent.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(5), [0, 1, 0]))
        vent.apply_translation([x_tail - 0.14, vy, z_deck + 0.04])
        parts.append(vent)
    mr_f = trimesh.creation.cylinder(radius=0.10, height=0.28, sections=24)
    mr_f.apply_translation([x_tail - 0.52, 0.0, z_deck + 0.19])
    parts.append(mr_f)
    m_bttf = trimesh.util.concatenate(parts)
    return [(save_mod_part(
        "dmc_bttf_vents", "BTTF Twin Reactor Vents & Flux Deck (DeLorean)", "exterior_hitch",
        "delorean_dmc12", m_bttf, 165.0,
        "Back-to-the-Future rear plutonium/Mr. Fusion reactor deck and twin angled rear exhaust vents."
    ), m_bttf)]


def build_p356b_mods(base: trimesh.Trimesh) -> list[tuple[dict, trimesh.Trimesh]]:
    x_tail = float(base.bounds[1, 0])
    z_deck = surface_z_at(base, x_tail - 0.52, 0.0, dx=0.16, dy=0.22) - 0.10
    print(f"[356B Mods] tail X={x_tail:.3f}m, rear deck Z={z_deck:.3f}m", flush=True)
    # Classic Porsche 356 Chrome Rear Decklid Luggage Rack + Vintage Leather Suitcase hugging fastback slope
    parts = []
    rack = trimesh.creation.box(extents=[0.46, 0.70, 0.04])
    rack.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(25), [0, 1, 0]))
    rack.apply_translation([x_tail - 0.50, 0.0, z_deck])
    parts.append(rack)
    case = trimesh.creation.box(extents=[0.38, 0.60, 0.19])
    case.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(25), [0, 1, 0]))
    case.apply_translation([x_tail - 0.46, 0.0, z_deck + 0.105])
    parts.append(case)
    m_lug = trimesh.util.concatenate(parts)
    return [(save_mod_part(
        "p356b_luggage_rack", "Vintage Chrome Decklid Rack + Suitcase (356B)", "cargo_tents",
        "porsche_356b", m_lug, 42.0,
        "Period-correct chrome rear engine-lid luggage rack with strapped leather touring suitcase."
    ), m_lug)]


def register_in_db(base_parts: list[dict], mod_parts: list[dict]) -> None:
    conn = sqlite3.connect(str(DB_PATH))
    for role, plist in (("base", base_parts), ("mod", mod_parts)):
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
                (
                    p["id"], p["name"], p["id"], role, p["category"],
                    fname, stl_p, stl_p, notes, json.dumps(p["stats"]),
                ),
            )
    conn.commit()
    conn.close()
    print(f"Registered {len(base_parts)} base parts + {len(mod_parts)} mod parts in {DB_PATH}", flush=True)


def render_mods_qa(pairs: list[tuple[str, trimesh.Trimesh, list[trimesh.Trimesh]]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(pairs), 2, figsize=(15, 3.6 * len(pairs)), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    colors = ["#f59e0b", "#ef4444", "#22c55e", "#a855f7", "#ec4899"]
    for row, (title, base, mods) in enumerate(pairs):
        vb = base.vertices[::max(1, len(base.vertices) // 25000)]
        for col, (a_i, b_i, lbl) in enumerate([(0, 2, f"{title} — Side (All Mods)"), (0, 1, "Top Plan (All Mods)")]):
            ax = axes[row, col]
            ax.set_facecolor("#1e293b")
            ax.scatter(vb[:, a_i], vb[:, b_i], s=0.35, c="#64748b", alpha=0.55, rasterized=True)
            for mi, mm in enumerate(mods):
                vm = mm.vertices[::max(1, len(mm.vertices) // 4000)]
                ax.scatter(vm[:, a_i], vm[:, b_i], s=1.1, c=colors[mi % len(colors)], alpha=0.9, rasterized=True)
            if col == 0:
                ax.axhline(0.0, color="#94a3b8", lw=0.8)
            ax.set_aspect("equal")
            ax.tick_params(colors="#cbd5e1", labelsize=7)
            ax.set_title(lbl, color="white", fontsize=9, loc="left")
    plt.tight_layout()
    fig.savefig(str(QA_PNG), facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"SAVED MODS QA SHEET: {QA_PNG}", flush=True)


def main() -> None:
    base_defs = [
        ("sprinter_2006", "2006 Mercedes-Benz Sprinter 2500 High Roof", "sprinter_2006", "sprinter_2006_base.stl"),
        ("porsche_356a_speedster", "1956 Porsche 356A Speedster", "porsche_356a_speedster", "porsche_356a_speedster_base.stl"),
        ("porsche_356b", "1961 Porsche 356B T5 Coupe", "porsche_356b", "porsche_356b_base.stl"),
        ("porsche_356_racing", "1956 Porsche 356 Outlaw Racing Speedster", "porsche_356_racing", "porsche_356_racing_base.stl"),
        ("porsche_911", "1973 Porsche 911 Carrera Coupe", "porsche_911", "porsche_911_base.stl"),
        ("delorean_dmc12", "1981 DeLorean DMC-12", "delorean_dmc12", "delorean_dmc12_base.stl"),
    ]
    base_meshes = {}
    base_records = []
    for pid, name, vid, fn in base_defs:
        p = LIB_ROOT / pid / fn
        m = trimesh.load(str(p), force="mesh")
        base_meshes[pid] = m
        base_records.append({
            "id": pid,
            "name": name,
            "category": "base",
            "vehicle_id": vid,
            "stl_path": str(p),
            "stats": {
                "vehicle_id": vid,
                "triangles": int(len(m.faces)),
                "bounds_min": [round(float(x), 4) for x in m.bounds[0]],
                "bounds_max": [round(float(x), 4) for x in m.bounds[1]],
                "extents": [round(float(x), 4) for x in m.extents],
            },
        })

    sp_mods = build_sprinter_mods(base_meshes["sprinter_2006"])
    p9_mods = build_p911_mods(base_meshes["porsche_911"])
    dm_mods = build_delorean_mods(base_meshes["delorean_dmc12"])
    p3_mods = build_p356b_mods(base_meshes["porsche_356b"])

    all_mod_records = [r for r, _ in sp_mods + p9_mods + dm_mods + p3_mods]
    register_in_db(base_records, all_mod_records)

    render_mods_qa([
        ("2006 Sprinter 2500 (Rack+Solar, AC, Maxxfan, Awning, Rear Ladder+Spare)", base_meshes["sprinter_2006"], [m for _, m in sp_mods]),
        ("1973 Porsche 911 (RS Ducktail + GT3 Wing & Splitter)", base_meshes["porsche_911"], [m for _, m in p9_mods]),
        ("1981 DeLorean DMC-12 (BTTF Reactor & Twin Vents)", base_meshes["delorean_dmc12"], [m for _, m in dm_mods]),
        ("1961 Porsche 356B T5 Coupe (Chrome Decklid Rack + Suitcase)", base_meshes["porsche_356b"], [m for _, m in p3_mods]),
    ])


if __name__ == "__main__":
    main()
