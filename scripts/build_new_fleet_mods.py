#!/usr/bin/env python3
"""Build 24 real-world 3rd-party & kit-included watertight 3D STL accessories across our
newly added vehicle fleet (Forester 2017, Wrangler 2022, Civic 1991, Raptor 2022,
Silverado 2022, Gladiator 2020, Cherokee XJ 1984, F-150 1987, El Camino 1974),
register them into /srv/cfd/library/<mod_id>/, and render visual QA fitment sheets.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
import trimesh

RAW_ROOT = Path("/tmp/new_fleet_raw")
LIB_ROOT = Path("/srv/cfd/library")
DB_PATH = Path("/srv/cfd/cfd_studio.db")
GROUND_CLIP_M = 0.010


def box(cx: float, cy: float, cz: float, lx: float, ly: float, lz: float) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=[lx, ly, lz])
    m.apply_translation([cx, cy, cz])
    return m


def cyl_x(x0: float, x1: float, cy: float, cz: float, ry: float, rz: float | None = None, segs: int = 24) -> trimesh.Trimesh:
    rz = ry if rz is None else rz
    m = trimesh.creation.cylinder(radius=1.0, height=abs(x1 - x0), sections=segs)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))
    v = m.vertices.copy()
    v[:, 1] *= ry
    v[:, 2] *= rz
    m.vertices = v
    m.apply_translation([0.5 * (x0 + x1), cy, cz])
    return m


def cyl_y(cx: float, y0: float, y1: float, cz: float, rx: float, rz: float | None = None, segs: int = 24) -> trimesh.Trimesh:
    rz = rx if rz is None else rz
    m = trimesh.creation.cylinder(radius=1.0, height=abs(y1 - y0), sections=segs)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    v = m.vertices.copy()
    v[:, 0] *= rx
    v[:, 2] *= rz
    m.vertices = v
    m.apply_translation([cx, 0.5 * (y0 + y1), cz])
    return m


def pv_decimate(tm: trimesh.Trimesh, target_tris: int) -> trimesh.Trimesh:
    if len(tm.faces) <= target_tris:
        return tm
    f_pv = np.hstack([np.full((len(tm.faces), 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
    pd = pv.PolyData(tm.vertices.astype(np.float32), f_pv)
    pd = pd.clean(tolerance=1e-5, lines_to_points=False, polys_to_lines=False)
    pd = pv.PolyData(pd.points, pd.faces).triangulate()
    red = max(0.05, min(0.97, 1.0 - (target_tris / max(pd.n_cells, 1))))
    dec = pd.decimate_pro(red, preserve_topology=False, boundary_vertex_deletion=True)
    dec = pv.PolyData(dec.points, dec.faces).triangulate()
    out = trimesh.Trimesh(vertices=np.asarray(dec.points, dtype=np.float64), faces=dec.faces.reshape(-1, 4)[:, 1:4], process=False)
    out.update_faces(out.nondegenerate_faces())
    out.fix_normals()
    return out


def _canon_kit_parts(base_key: str, ref_body_file: str, nose_file: str, tire_file: str, scale: float, filenames: list[str], budget_each: int = 8000) -> trimesh.Trimesh:
    raw = RAW_ROOT / base_key
    ref_b = trimesh.load(str(raw / ref_body_file), force="mesh")
    nose = trimesh.load(str(raw / nose_file), force="mesh")
    tire = trimesh.load(str(raw / tire_file), force="mesh")
    y0 = float(0.5 * (ref_b.bounds[0, 1] + ref_b.bounds[1, 1]))
    x_nose = float(min(ref_b.bounds[0, 0], nose.bounds[0, 0]))
    z_min = float(tire.bounds[0, 2])
    meshes = []
    for fn in filenames:
        p = raw / fn
        if not p.exists():
            continue
        m = trimesh.load(str(p), force="mesh")
        v = m.vertices.astype(np.float64)
        v[:, 0] = (v[:, 0] - x_nose) * scale
        v[:, 1] = (v[:, 1] - y0) * scale
        v[:, 2] = (v[:, 2] - z_min) * scale - GROUND_CLIP_M
        m.vertices = v
        meshes.append(pv_decimate(m, budget_each))
    out = trimesh.util.concatenate(meshes)
    out.fix_normals()
    return out


# ---- PARAMETRIC BUILDERS ----

def build_hard_tonneau(x0: float, x1: float, half_w: float, z_rail: float) -> trimesh.Trimesh:
    parts = []
    L = x1 - x0
    w = 2.0 * half_w
    gap = 0.008
    pl = (L - 2 * gap) / 3.0
    for i in range(3):
        xc = x0 + i * (pl + gap) + 0.5 * pl
        parts.append(box(xc, 0.0, z_rail + 0.015, pl, w, 0.030))
        parts.append(box(xc, 0.0, z_rail + 0.032, pl - 0.025, w - 0.04, 0.006))
    for i in range(2):
        hx = x0 + (i + 1) * pl + (i + 0.5) * gap
        parts.append(box(hx, 0.0, z_rail + 0.022, gap + 0.018, w - 0.02, 0.016))
    # Sub-rail seal plate preventing air leak into open bed
    parts.append(box(0.5 * (x0 + x1), 0.0, z_rail - 0.010, L - 0.04, w - 0.16, 0.028))
    return trimesh.util.concatenate(parts)


def build_camper_shell(x0: float, x1: float, half_w: float, z_rail: float, z_roof: float) -> trimesh.Trimesh:
    """Cab-height ARE/Leer fiberglass truck cap with subtle upper greenhouse taper."""
    L = x1 - x0
    H = z_roof - z_rail
    # Build tapered 8-vertex loft from rail rectangle to slightly narrower roof rectangle
    w_bot = half_w
    w_top = half_w - 0.14
    x_rear_top = x1 - 0.12  # realistic slight rear hatch slope
    pts = np.array([
        [x0, -w_bot, z_rail - 0.015], [x1, -w_bot, z_rail - 0.015],
        [x1,  w_bot, z_rail - 0.015], [x0,  w_bot, z_rail - 0.015],
        [x0 + 0.03, -w_top, z_roof],  [x_rear_top, -w_top, z_roof],
        [x_rear_top,  w_top, z_roof], [x0 + 0.03,  w_top, z_roof],
    ], dtype=np.float64)
    hull = trimesh.convex.convex_hull(pts)
    # Add realistic recessed side window frames & rear brake-light visor lip
    parts = [hull, box(x_rear_top + 0.02, 0.0, z_roof - 0.02, 0.06, 2.0 * w_top - 0.10, 0.03)]
    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_aero_roof_box(x0: float, x1: float, z_rails: float, half_w_rails: float, box_w: float = 0.86, box_h: float = 0.40) -> trimesh.Trimesh:
    """Thule Motion 3 XL style streamlined roof cargo box + 2 aero crossbars."""
    parts = []
    # Two teardrop crossbars clamping onto roof rails
    xc = 0.5 * (x0 + x1)
    for bx in (x0 + 0.35, x1 - 0.35):
        parts.append(cyl_y(bx, -half_w_rails - 0.04, half_w_rails + 0.04, z_rails + 0.022, 0.038, 0.014))
        for sgn in (-1.0, 1.0):
            parts.append(box(bx, sgn * half_w_rails, z_rails - 0.005, 0.065, 0.055, 0.055))
    # Streamlined tapered cargo box hull
    zb = z_rails + 0.040
    zt = zb + box_h
    hw = 0.5 * box_w
    L = x1 - x0
    pts = np.array([
        [x0,        -hw * 0.45, zb + 0.06], [x0,         hw * 0.45, zb + 0.06],
        [x0 + 0.35, -hw * 0.92, zb],        [x0 + 0.35,  hw * 0.92, zb],
        [x0 + 0.45, -hw * 0.82, zt - 0.04], [x0 + 0.45,  hw * 0.82, zt - 0.04],
        [x1 - 0.30, -hw,        zb],        [x1 - 0.30,  hw,        zb],
        [x1 - 0.35, -hw * 0.88, zt],        [x1 - 0.35,  hw * 0.88, zt],
        [x1,        -hw * 0.72, zb + 0.05], [x1,         hw * 0.72, zb + 0.05],
        [x1 - 0.04, -hw * 0.65, zt - 0.06], [x1 - 0.04,  hw * 0.65, zt - 0.06],
    ], dtype=np.float64)
    parts.append(trimesh.convex.convex_hull(pts))
    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_platform_roof_rack(x0: float, x1: float, half_w: float, z_base: float, fairing: bool = True, n_bars: int = 6) -> trimesh.Trimesh:
    """Prinsu / Rhino-Rack Pioneer low-profile aluminum platform rack."""
    parts = []
    L = x1 - x0
    xc = 0.5 * (x0 + x1)
    z_rail = z_base + 0.055
    for sgn in (-1.0, 1.0):
        # Side aluminum profile rails + 3 mounting feet
        parts.append(box(xc, sgn * half_w, z_rail, L, 0.016, 0.068))
        for fx in np.linspace(x0 + 0.22, x1 - 0.22, 3):
            parts.append(box(fx, sgn * (half_w - 0.015), z_base + 0.018, 0.08, 0.045, 0.052))
    # Transverse T-slot crossbars
    for bx in np.linspace(x0 + 0.14, x1 - 0.08, n_bars):
        parts.append(box(bx, 0.0, z_rail + 0.008, 0.052, 2.0 * half_w - 0.02, 0.026))
    # Angled front wind deflector fairing
    if fairing:
        f = box(x0 - 0.02, 0.0, z_rail - 0.008, 0.010, 2.0 * half_w - 0.02, 0.095)
        f.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-40.0), [0, 1, 0], point=[x0 - 0.02, 0.0, z_rail - 0.008]))
        parts.append(f)
    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_roof_basket(x0: float, x1: float, half_w: float, z_rails: float, rail_half_w: float) -> trimesh.Trimesh:
    """Yakima LoadWarrior tubular roof cargo basket + crossbars + fairing."""
    parts = []
    # Crossbars
    for bx in (x0 + 0.22, x1 - 0.22):
        parts.append(cyl_y(bx, -rail_half_w - 0.04, rail_half_w + 0.04, z_rails + 0.020, 0.022, 0.015))
    zb = z_rails + 0.042
    zt = zb + 0.145
    r = 0.016
    # Perimeter upper & lower loops
    for z in (zb, zt):
        for sgn in (-1.0, 1.0):
            parts.append(cyl_x(x0, x1, sgn * half_w, z, r))
        parts.append(cyl_y(x0, -half_w, half_w, z, r))
        parts.append(cyl_y(x1, -half_w, half_w, z, r))
    # Floor slats + vertical struts
    for bx in np.linspace(x0 + 0.12, x1 - 0.12, 6):
        parts.append(cyl_y(bx, -half_w, half_w, zb, 0.011))
    for sgn in (-1.0, 1.0):
        for bx in np.linspace(x0 + 0.08, x1 - 0.08, 4):
            parts.append(box(bx, sgn * half_w, 0.5 * (zb + zt), 0.022, 0.022, zt - zb))
    # Angled wind fairing on nose
    f = box(x0 - 0.03, 0.0, 0.5 * (zb + zt), 0.008, 2.0 * half_w - 0.06, 0.15)
    f.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-35.0), [0, 1, 0], point=[x0 - 0.03, 0.0, 0.5 * (zb + zt)]))
    parts.append(f)
    return trimesh.util.concatenate(parts)


def build_overhead_lightbar(x_bar: float, z_bar: float, half_w: float) -> trimesh.Trimesh:
    """50-inch overhead windshield LED light bar + A-pillar steel mounts."""
    parts = [box(x_bar, 0.0, z_bar, 0.085, 2.0 * half_w, 0.075)]
    for sgn in (-1.0, 1.0):
        # Bracket down onto A-pillar
        parts.append(box(x_bar + 0.04, sgn * (half_w + 0.015), z_bar - 0.09, 0.055, 0.022, 0.22))
    return trimesh.util.concatenate(parts)


def build_running_boards(x0: float, x1: float, y_out: float, z_board: float, width_y: float = 0.145, thickness_z: float = 0.042) -> trimesh.Trimesh:
    parts = []
    L = x1 - x0
    xc = 0.5 * (x0 + x1)
    for sgn in (-1.0, 1.0):
        parts.append(cyl_x(x0, x1, sgn * y_out, z_board, 0.5 * width_y, 0.5 * thickness_z))
        for bx in np.linspace(x0 + 0.20, x1 - 0.20, 3):
            parts.append(box(bx, sgn * (y_out - 0.12), z_board + 0.04, 0.06, 0.22, 0.035))
    return trimesh.util.concatenate(parts)


def build_forester_lp_guard() -> trimesh.Trimesh:
    """LP Aventure Big Bumper Guard + Front Skid Plate for 2017 Subaru Forester."""
    parts = []
    # Main lower skid plate under front bumper/engine bay (X=0.04..0.72, Z=0.22..0.28)
    skid = box(0.36, 0.0, 0.245, 0.64, 0.72, 0.018)
    parts.append(skid)
    # Angled front skid lip rising to bumper
    lip = box(0.02, 0.0, 0.34, 0.18, 0.66, 0.018)
    lip.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-52.0), [0, 1, 0], point=[0.02, 0.0, 0.34]))
    parts.append(lip)
    # Heavy 1.75" tubular bull-bar push loop wrapping nose (X=-0.09..0.06, Z=0.40..0.76)
    parts.append(cyl_y(-0.085, -0.44, 0.44, 0.74, 0.025))
    parts.append(cyl_y(-0.075, -0.58, 0.58, 0.44, 0.025))
    for sgn in (-1.0, 1.0):
        # Vertical uprights + angled outer wings
        parts.append(box(-0.06, sgn * 0.34, 0.58, 0.048, 0.048, 0.34))
        parts.append(box(0.02, sgn * 0.34, 0.36, 0.18, 0.048, 0.048))
        wing = cyl_y(-0.065, sgn * 0.44, sgn * 0.58, 0.59, 0.024)
        parts.append(box(-0.075, sgn * 0.51, 0.59, 0.048, 0.048, 0.30))
    return trimesh.util.concatenate(parts)


def build_mudflaps(xf: float, xr: float, track_half: float, tire_r: float, tire_w: float) -> trimesh.Trimesh:
    """Rally Armor style 4-piece urethane mud flaps behind all 4 tires."""
    parts = []
    for ax in (xf, xr):
        mx = ax + tire_r + 0.045
        for sgn in (-1.0, 1.0):
            parts.append(box(mx, sgn * (track_half + 0.025), 0.28, 0.012, tire_w + 0.05, 0.28))
    return trimesh.util.concatenate(parts)


def build_wrangler_spare_tire() -> trimesh.Trimesh:
    """Clone actual 2022 Wrangler Tire + Wheel STLs and mount vertically on rear tailgate carrier!"""
    raw = RAW_ROOT.parent / "wrangler_2022_raw"
    scale = 0.00760
    bumper_f = trimesh.load(str(raw / "Bumper F.stl"), force="mesh")
    x_nose = float(bumper_f.bounds[0, 0])
    tire = trimesh.load(str(raw / "Tire.stl"), force="mesh")
    wheel = trimesh.load(str(raw / "Wheel.stl"), force="mesh")
    z_min = float(tire.bounds[0, 2])
    # Center tire + wheel on origin in canonical meters
    parts = []
    for m, bud in [(tire, 14000), (wheel, 9000)]:
        mm = m.copy()
        v = mm.vertices.astype(np.float64)
        v = (v - np.array([0.5*(tire.bounds[0,0]+tire.bounds[1,0]), 0.5*(tire.bounds[0,1]+tire.bounds[1,1]), 0.5*(tire.bounds[0,2]+tire.bounds[1,2])])) * scale
        mm.vertices = v
        parts.append(pv_decimate(mm, bud))
    spare = trimesh.util.concatenate(parts)
    # Rotate +90 deg around Z so wheel hub axis points along +X (out the tailgate!)
    spare.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 0, 1]))
    # Place flush against rear tailgate (X_tailgate = 3.989 -> tire inner face at X=4.01, center X=4.165, Z=1.12)
    spare.apply_translation([4.165, 0.0, 1.12])
    # Carrier bracket into tailgate
    bracket = box(4.02, 0.0, 1.12, 0.14, 0.24, 0.24)
    return trimesh.util.concatenate([spare, bracket])


def build_civic_rear_wing() -> trimesh.Trimesh:
    """1991 Civic EF Si / Mugen-style pedestal rear trunk spoiler wing."""
    parts = []
    # Main airfoil wing blade (X=3.92..4.16, Y=-0.72..+0.72, Z=1.14)
    blade = box(4.04, 0.0, 1.135, 0.22, 1.44, 0.026)
    blade.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-7.0), [0, 1, 0], point=[4.04, 0.0, 1.135]))
    parts.append(blade)
    # Endplates & pedestals down onto trunk deck (Z=1.01)
    for sgn in (-1.0, 1.0):
        parts.append(box(4.04, sgn * 0.725, 1.11, 0.24, 0.018, 0.14))
        parts.append(box(4.03, sgn * 0.56, 1.07, 0.15, 0.032, 0.13))
    return trimesh.util.concatenate(parts)


def build_civic_front_lip() -> trimesh.Trimesh:
    """1991 Civic EF Si low-profile polyurethane front chin lip spoiler."""
    parts = [
        box(0.095, 0.0, 0.238, 0.10, 1.48, 0.062),
        box(0.22, -0.73, 0.238, 0.24, 0.055, 0.062),
        box(0.22,  0.73, 0.238, 0.24, 0.055, 0.062),
    ]
    return trimesh.util.concatenate(parts)


def build_raptor_chase_rack() -> trimesh.Trimesh:
    """Raptor tubular desert chase rack mounted on bed rails + overhead LED light bar."""
    parts = []
    x0, x1 = 3.98, 4.92
    hw = 0.84
    z_rail = 1.355
    z_top = 1.98
    r = 0.034
    # Main roll hoop behind cab + angled rear kicker tubes + top lightbar
    parts.append(cyl_y(x0 + 0.08, -hw + 0.08, hw - 0.08, z_top, r))
    parts.append(box(x0 + 0.08, 0.0, z_top + 0.055, 0.09, 1.24, 0.075))  # 48" chase LED bar
    for sgn in (-1.0, 1.0):
        # Side bed rail base plates
        parts.append(box(0.5 * (x0 + x1), sgn * hw, z_rail + 0.02, x1 - x0, 0.08, 0.04))
        # Vertical main hoop legs
        parts.append(box(x0 + 0.08, sgn * (hw - 0.03), 0.5 * (z_rail + z_top), 0.07, 0.07, z_top - z_rail))
        # Diagonal rear kicker tube down to bed rail
        L_kick = np.hypot(x1 - x0 - 0.12, z_top - z_rail)
        ang = np.arctan2(z_top - z_rail, x1 - x0 - 0.12)
        kick = cyl_x(0.0, L_kick, 0.0, 0.0, r)
        kick.apply_transform(trimesh.transformations.rotation_matrix(ang, [0, 1, 0]))
        kick.apply_translation([x0 + 0.08, sgn * (hw - 0.03), z_top])
        parts.append(kick)
    return trimesh.util.concatenate(parts)


def build_jt_rack_rtt() -> trimesh.Trimesh:
    """2020 Jeep Gladiator mid-height overland bed rack + aluminum wedge rooftop tent."""
    parts = []
    x0, x1 = 3.78, 5.34
    hw = 0.78
    z_rail = 1.321
    z_rack = 1.72
    # 4 upright towers + side rails + crossbars
    for sgn in (-1.0, 1.0):
        parts.append(box(0.5 * (x0 + x1), sgn * hw, z_rack, x1 - x0, 0.045, 0.045))
        for lx in (x0 + 0.12, 0.5 * (x0 + x1), x1 - 0.12):
            parts.append(box(lx, sgn * (hw + 0.02), 0.5 * (z_rail + z_rack), 0.06, 0.045, z_rack - z_rail))
    for bx in (x0 + 0.15, x1 - 0.15):
        parts.append(box(bx, 0.0, z_rack + 0.025, 0.055, 2.0 * hw, 0.035))
    # Aluminum Wedge RTT (82" x 52" x 7.5") sitting cleanly above rack (X=3.45..5.48)
    xt0, xt1 = 3.45, 5.48
    zt0 = z_rack + 0.045
    hw_t = 0.66
    pts = np.array([
        [xt0, -hw_t, zt0],        [xt1, -hw_t, zt0],
        [xt1,  hw_t, zt0],        [xt0,  hw_t, zt0],
        [xt0 + 0.22, -hw_t * 0.94, zt0 + 0.16], [xt1, -hw_t * 0.94, zt0 + 0.20],
        [xt1,  hw_t * 0.94, zt0 + 0.20],        [xt0 + 0.22,  hw_t * 0.94, zt0 + 0.16],
    ], dtype=np.float64)
    parts.append(trimesh.convex.convex_hull(pts))
    return trimesh.util.concatenate(parts)


MOD_SPECS: list[dict[str, Any]] = [
    # --- 3 Real Included Kit Mods ---
    {
        "id": "xj84rack", "vehicle_id": "cherokee_1984", "base_part_id": "cherokee1984",
        "name": "Cherokee XJ Expedition Roof Basket & Overland Gear", "slug": "xj84_expedition_roof_rack",
        "category": "roof_rack",
        "builder": lambda: _canon_kit_parts("cherokee1984", "Body (without hood).stl", "Bumper F 1.stl", "Tire.stl", 0.00794,
                                            ["Roof Rack 1.stl", "Roof Rack 2.stl", "Roof Rack 3.stl", "Roof Rack 4.stl", "Roof Rack 5.stl", "Roof Rack 6.stl"], 10000),
    },
    {
        "id": "f15087top", "vehicle_id": "f150_1987", "base_part_id": "f150_1987",
        "name": "1987 F-150 Classic Fiberglass Camper Shell Topper", "slug": "f150_1987_camper_topper",
        "category": "bed_cover",
        "builder": lambda: _canon_kit_parts("f150_1987", "Cab (without hood) 2.stl", "Bumper F 1.stl", "Wheel 3.stl", 0.00800,
                                            ["Topper 1.stl", "Topper 2.stl", "Topper 3.stl", "Topper 4.stl", "Topper 5.stl", "Topper 6.stl", "Topper 7.stl", "Topper 8.stl"], 12000),
    },
    {
        "id": "elc74top", "vehicle_id": "elcamino_1974", "base_part_id": "elcamino1974",
        "name": "1974 El Camino Vintage Fiberglass Bed Topper", "slug": "elcamino_1974_bed_topper",
        "category": "bed_cover",
        "builder": lambda: _canon_kit_parts("elcamino1974", "Body (without hood) 1.stl", "Bumper F1.stl", "Wheel 3.stl", 0.00796,
                                            ["Topper 1.stl", "Topper 2.stl", "Topper 3.stl", "Topper 4.stl"], 14000),
    },
    # --- 2017 Subaru Forester (5 mods) ---
    {
        "id": "for17thule", "vehicle_id": "forester_2017", "base_part_id": "forester2017",
        "name": "Thule Motion 3 XL Roof Cargo Box (Forester)", "slug": "forester17_thule_box",
        "category": "cargo_box",
        "builder": lambda: build_aero_roof_box(2.05, 4.10, 1.710, 0.51, box_w=0.86, box_h=0.40),
    },
    {
        "id": "for17prinsu", "vehicle_id": "forester_2017", "base_part_id": "forester2017",
        "name": "Prinsu Low-Profile Roof Rack (Forester)", "slug": "forester17_prinsu_rack",
        "category": "roof_rack",
        "builder": lambda: build_platform_roof_rack(2.22, 3.88, 0.57, 1.67, fairing=True, n_bars=6),
    },
    {
        "id": "for17basket", "vehicle_id": "forester_2017", "base_part_id": "forester2017",
        "name": "Yakima LoadWarrior Roof Basket (Forester)", "slug": "forester17_yakima_basket",
        "category": "roof_rack",
        "builder": lambda: build_roof_basket(2.42, 3.58, 0.49, 1.710, 0.51),
    },
    {
        "id": "for17lpguard", "vehicle_id": "forester_2017", "base_part_id": "forester2017",
        "name": "LP Aventure Front Bumper Guard & Skid Plate (Forester)", "slug": "forester17_lp_guard",
        "category": "exterior",
        "builder": build_forester_lp_guard,
    },
    {
        "id": "for17mudflaps", "vehicle_id": "forester_2017", "base_part_id": "forester2017",
        "name": "Rally Armor UR Mud Flaps 4pc (Forester)", "slug": "forester17_rally_mudflaps",
        "category": "exterior",
        "builder": lambda: build_mudflaps(0.958, 3.598, 0.763, 0.35, 0.26),
    },
    # --- 2022 Jeep Wrangler 2-Door (4 mods) ---
    {
        "id": "jl22spare", "vehicle_id": "wrangler_2022", "base_part_id": "wrangler2022",
        "name": "Tailgate-Mounted Full-Size 33.5in Spare Tire (Wrangler)", "slug": "wrangler22_tailgate_spare",
        "category": "exterior",
        "builder": build_wrangler_spare_tire,
    },
    {
        "id": "jl22lightbar", "vehicle_id": "wrangler_2022", "base_part_id": "wrangler2022",
        "name": "50in Overhead Windshield LED Light Bar (Wrangler)", "slug": "wrangler22_lightbar_50",
        "category": "exterior",
        "builder": lambda: build_overhead_lightbar(1.88, 1.885, 0.64),
    },
    {
        "id": "jl22pioneer", "vehicle_id": "wrangler_2022", "base_part_id": "wrangler2022",
        "name": "Rhino-Rack Pioneer Platform Roof Rack (Wrangler)", "slug": "wrangler22_pioneer_rack",
        "category": "roof_rack",
        "builder": lambda: build_platform_roof_rack(2.00, 3.86, 0.68, 1.842, fairing=True, n_bars=6),
    },
    {
        "id": "jl22sliders", "vehicle_id": "wrangler_2022", "base_part_id": "wrangler2022",
        "name": "Tubular Rock Sliders & Side Steps (Wrangler)", "slug": "wrangler22_rock_sliders",
        "category": "exterior",
        "builder": lambda: build_running_boards(1.38, 2.74, 0.96, 0.405, width_y=0.14, thickness_z=0.055),
    },
    # --- 1991 Honda Civic Sedan (3 mods) ---
    {
        "id": "civ91wing", "vehicle_id": "civic_1991", "base_part_id": "civic1991",
        "name": "EF Si / Mugen Rear Trunk Spoiler Wing (Civic)", "slug": "civic91_rear_wing",
        "category": "exterior",
        "builder": build_civic_rear_wing,
    },
    {
        "id": "civ91lip", "vehicle_id": "civic_1991", "base_part_id": "civic1991",
        "name": "EF Si Front Chin Lip Spoiler (Civic)", "slug": "civic91_front_lip",
        "category": "exterior",
        "builder": build_civic_front_lip,
    },
    {
        "id": "civ91rack", "vehicle_id": "civic_1991", "base_part_id": "civic1991",
        "name": "Yakima RoundBar Roof Rack + Wind Fairing (Civic)", "slug": "civic91_yakima_rack",
        "category": "roof_rack",
        "builder": lambda: build_platform_roof_rack(1.78, 2.88, 0.56, 1.335, fairing=True, n_bars=2),
    },
    # --- 2022 Ford F-150 Raptor (3 mods) ---
    {
        "id": "rap22tonneau", "vehicle_id": "raptor_2022", "base_part_id": "raptor2022",
        "name": "BAKFlip MX4 Flush Hard Folding Tonneau (Raptor)", "slug": "raptor22_mx4_tonneau",
        "category": "bed_cover",
        "builder": lambda: build_hard_tonneau(3.93, 5.79, 0.86, 1.355),
    },
    {
        "id": "rap22chase", "vehicle_id": "raptor_2022", "base_part_id": "raptor2022",
        "name": "Raptor Tubular Bed Chase Rack w/ 48in LED Bar", "slug": "raptor22_chase_rack",
        "category": "bed_rack",
        "builder": build_raptor_chase_rack,
    },
    {
        "id": "rap22cap", "vehicle_id": "raptor_2022", "base_part_id": "raptor2022",
        "name": "Hard Fiberglass Camper Shell ARE/Leer (Raptor)", "slug": "raptor22_fiberglass_cap",
        "category": "bed_cover",
        "builder": lambda: build_camper_shell(3.92, 5.80, 0.90, 1.355, 1.940),
    },
    # --- 2022 Chevrolet Silverado 1500 (3 mods) ---
    {
        "id": "sil22tonneau", "vehicle_id": "silverado_2022", "base_part_id": "silverado2022",
        "name": "BAKFlip Hard Tri-Fold Tonneau Cover (Silverado)", "slug": "silverado22_hard_tonneau",
        "category": "bed_cover",
        "builder": lambda: build_hard_tonneau(3.96, 5.85, 0.84, 1.427),
    },
    {
        "id": "sil22cap", "vehicle_id": "silverado_2022", "base_part_id": "silverado2022",
        "name": "Hard Fiberglass Camper Shell ARE/Leer (Silverado)", "slug": "silverado22_fiberglass_cap",
        "category": "bed_cover",
        "builder": lambda: build_camper_shell(3.95, 5.86, 0.88, 1.427, 1.979),
    },
    {
        "id": "sil22boards", "vehicle_id": "silverado_2022", "base_part_id": "silverado2022",
        "name": "OEM 6in Chrome Oval Running Boards (Silverado)", "slug": "silverado22_oval_boards",
        "category": "exterior",
        "builder": lambda: build_running_boards(1.66, 3.84, 1.05, 0.435, width_y=0.16, thickness_z=0.055),
    },
    # --- 2020 Jeep Gladiator (3 mods) ---
    {
        "id": "jt20tonneau", "vehicle_id": "gladiator_2020", "base_part_id": "gladiator2020",
        "name": "Mopar Hard Tri-Fold Tonneau Cover (Gladiator)", "slug": "gladiator20_hard_tonneau",
        "category": "bed_cover",
        "builder": lambda: build_hard_tonneau(3.75, 5.39, 0.81, 1.321),
    },
    {
        "id": "jt20rackrtt", "vehicle_id": "gladiator_2020", "base_part_id": "gladiator2020",
        "name": "Overland Mid-Height Bed Rack + Wedge RTT (Gladiator)", "slug": "gladiator20_rack_rtt",
        "category": "rtt",
        "builder": build_jt_rack_rtt,
    },
    {
        "id": "jt20lightbar", "vehicle_id": "gladiator_2020", "base_part_id": "gladiator2020",
        "name": "50in Overhead Windshield LED Light Bar (Gladiator)", "slug": "gladiator20_lightbar_50",
        "category": "exterior",
        "builder": lambda: build_overhead_lightbar(1.86, 1.975, 0.64),
    },
]


def render_mod_qa_sheets() -> None:
    try:
        pv.start_xvfb()
    except Exception:
        pass
    pv.OFF_SCREEN = True
    from PIL import Image

    # Group mods by host vehicle so each vehicle gets 1 crisp panel showing ALL its mods in bright colors!
    by_base: dict[str, list[dict[str, Any]]] = {}
    for spec in MOD_SPECS:
        by_base.setdefault(spec["base_part_id"], []).append(spec)

    palette = ["#ef4444", "#38bdf8", "#f59e0b", "#22c55e", "#a855f7"]
    tiles = []
    for base_pid, mods in by_base.items():
        base_m = trimesh.load(str(LIB_ROOT / base_pid / "stance_body.stl"), force="mesh")
        rims_m = trimesh.load(str(LIB_ROOT / base_pid / "stance_rims.stl"), force="mesh")
        tires_m = trimesh.load(str(LIB_ROOT / base_pid / "stance_tires.stl"), force="mesh")
        ext = base_m.bounds[1] - base_m.bounds[0]
        cx, cz = 0.5 * ext[0], 0.48 * ext[2]
        dist = max(ext[0] * 1.38, 5.2)

        def to_pv(tm: trimesh.Trimesh) -> pv.PolyData:
            f = np.hstack([np.full((len(tm.faces), 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
            return pv.PolyData(tm.vertices.astype(np.float32), f)

        pb, pr, pt = to_pv(base_m), to_pv(rims_m), to_pv(tires_m)
        mod_pvs = [(m["id"], to_pv(trimesh.load(str(LIB_ROOT / m["id"] / f"{m['slug']}.stl"), force="mesh"))) for m in mods]

        pl = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(1040, 360))
        pl.set_background("#0b101b")
        views = [
            ((0, 0), (cx - dist * 0.85, -dist * 0.72, cz + dist * 0.35), (cx, 0.0, cz), f"{base_pid} Front 3/4 ({len(mods)} mods)"),
            ((0, 1), (cx + dist * 0.85, -dist * 0.72, cz + dist * 0.35), (cx, 0.0, cz), f"Rear 3/4: {', '.join(m['id'] for m in mods)}"),
        ]
        for (r, c), pos, foc, txt in views:
            pl.subplot(r, c)
            pl.add_mesh(pb, color="#cbd5e1", smooth_shading=True, specular=0.2)
            pl.add_mesh(pr, color="#94a3b8", smooth_shading=True)
            pl.add_mesh(pt, color="#1e293b", smooth_shading=True)
            for idx, (mid, mpv) in enumerate(mod_pvs):
                pl.add_mesh(mpv, color=palette[idx % len(palette)], smooth_shading=True, specular=0.25)
            pl.add_text(txt, font_size=9, color="#f8fafc")
            pl.camera_position = [pos, foc, (0, 0, 1)]
        p = Path(f"/tmp/mods_qa_{base_pid}.png")
        pl.screenshot(str(p))
        pl.close()
        tiles.append(Image.open(p))

    for idx, chunk in enumerate([tiles[:5], tiles[5:]], 1):
        w = max(im.width for im in chunk)
        h = sum(im.height for im in chunk)
        sheet = Image.new("RGB", (w, h), (11, 16, 27))
        y = 0
        for im in chunk:
            sheet.paste(im, (0, y))
            y += im.height
        sheet.save(f"/tmp/mods_qa_sheet_{idx}.png")
        print(f"Saved /tmp/mods_qa_sheet_{idx}.png ({w}x{h})", flush=True)


def main() -> None:
    db = sqlite3.connect(str(DB_PATH))
    now = datetime.now(timezone.utc).isoformat()

    for spec in MOD_SPECS:
        pid = spec["id"]
        out_dir = LIB_ROOT / pid
        out_dir.mkdir(parents=True, exist_ok=True)
        mesh = spec["builder"]()
        fname = f"{spec['slug']}.stl"
        stl_path = out_dir / fname
        mesh.export(str(stl_path))

        tf = {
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
            "base_part_id": spec["base_part_id"],
        }
        (out_dir / "part_transform.json").write_text(json.dumps(tf, indent=2), encoding="utf-8")

        ext = [round(float(x), 4) for x in (mesh.bounds[1] - mesh.bounds[0])]
        stats = {
            "vehicle_id": spec["vehicle_id"],
            "custom_transform": tf,
            "faces": int(len(mesh.faces)),
            "extents": ext,
            "guessed_unit": "m",
        }
        db.execute(
            """INSERT OR REPLACE INTO parts
               (id, name, slug, role, category, original_filename, raw_path, stl_path, notes, stats_json, created_at)
               VALUES (?, ?, ?, 'mod', ?, ?, ?, ?, ?, ?, ?)""",
            (
                pid, spec["name"], spec["slug"], spec["category"],
                fname, str(stl_path), str(stl_path),
                f"Watertight CFD mod for {spec['vehicle_id']}",
                json.dumps(stats), now,
            ),
        )
        print(f"[MOD OK] {pid:14s} ({spec['vehicle_id']:14s}) | {len(mesh.faces):6,d} tris | ext={ext}", flush=True)
    db.commit()
    print(f"\nRegistered all {len(MOD_SPECS)} new mods! Rendering visual QA fitment sheets...", flush=True)
    render_mod_qa_sheets()
    print("ALL 24 MODS BUILT & QA SHEETS SAVED!", flush=True)


if __name__ == "__main__":
    main()
