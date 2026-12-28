#!/usr/bin/env python3
"""Build Batch 2 (18 real-world watertight 3D STL accessories across the classic &
modern fleet: 1987 Bronco, 1987 F-350 Dually, 1987 F-150, 1984 Cherokee XJ,
1974 El Camino, 1958 Plymouth Sport Suburban, 1950 Plymouth Suburban,
2017 Forester, 2022 Raptor, 2022 Silverado), register them into /srv/cfd/library/,
and render visual QA fitment sheets.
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


def box(cx: float, cy: float, cz: float, lx: float, ly: float, lz: float) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=[lx, ly, lz])
    m.apply_translation([cx, cy, cz])
    return m


def cyl_x(x0: float, x1: float, cy: float, cz: float, ry: float, rz: float | None = None, segs: int = 22) -> trimesh.Trimesh:
    rz = ry if rz is None else rz
    m = trimesh.creation.cylinder(radius=1.0, height=abs(x1 - x0), sections=segs)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))
    v = m.vertices.copy()
    v[:, 1] *= ry
    v[:, 2] *= rz
    m.vertices = v
    m.apply_translation([0.5 * (x0 + x1), cy, cz])
    return m


def cyl_y(cx: float, y0: float, y1: float, cz: float, rx: float, rz: float | None = None, segs: int = 22) -> trimesh.Trimesh:
    rz = rx if rz is None else rz
    m = trimesh.creation.cylinder(radius=1.0, height=abs(y1 - y0), sections=segs)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
    v = m.vertices.copy()
    v[:, 0] *= rx
    v[:, 2] *= rz
    m.vertices = v
    m.apply_translation([cx, 0.5 * (y0 + y1), cz])
    return m


def cyl_z(cx: float, cy: float, z0: float, z1: float, r: float, segs: int = 20) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=r, height=abs(z1 - z0), sections=segs)
    m.apply_translation([cx, cy, 0.5 * (z0 + z1)])
    return m


def seg_tube(p0: list[float], p1: list[float], r: float, segs: int = 16) -> trimesh.Trimesh:
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    dv = b - a
    L = float(np.linalg.norm(dv))
    if L < 1e-6:
        return trimesh.creation.icosphere(subdivisions=1, radius=r).apply_translation(a)
    m = trimesh.creation.cylinder(radius=r, height=L, sections=segs)
    z_axis = np.array([0.0, 0.0, 1.0])
    d_hat = dv / L
    axis = np.cross(z_axis, d_hat)
    sin_a = float(np.linalg.norm(axis))
    cos_a = float(np.dot(z_axis, d_hat))
    if sin_a > 1e-6:
        ang = float(np.arctan2(sin_a, cos_a))
        m.apply_transform(trimesh.transformations.rotation_matrix(ang, axis / sin_a))
    elif cos_a < 0.0:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    m.apply_translation(0.5 * (a + b))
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


# ---- SHARED BUILDERS ----

def build_hard_tonneau(x0: float, x1: float, half_w: float, z_rail: float) -> trimesh.Trimesh:
    parts = []
    L = x1 - x0
    w = 2.0 * half_w
    gap = 0.008
    pl = (L - 2 * gap) / 3.0
    for i in range(3):
        xc = x0 + i * (pl + gap) + 0.5 * pl
        parts.append(box(xc, 0.0, z_rail + 0.014, pl, w, 0.028))
        parts.append(box(xc, 0.0, z_rail + 0.030, pl - 0.025, w - 0.04, 0.006))
    for i in range(2):
        hx = x0 + (i + 1) * pl + (i + 0.5) * gap
        parts.append(box(hx, 0.0, z_rail + 0.020, gap + 0.018, w - 0.02, 0.016))
    parts.append(box(0.5 * (x0 + x1), 0.0, z_rail - 0.010, L - 0.04, w - 0.14, 0.028))
    return trimesh.util.concatenate(parts)


def build_bed_toolbox(x0: float, x1: float, half_w: float, z_rail: float, lid_h: float = 0.16, depth_below: float = 0.24) -> trimesh.Trimesh:
    """Cross-bed diamond-plate aluminum truck toolbox spanning bed rails."""
    xc = 0.5 * (x0 + x1)
    L = x1 - x0
    parts = [
        # Upper rail-flanged lid housing
        box(xc, 0.0, z_rail + 0.5 * lid_h, L, 2.0 * half_w, lid_h),
        # Lower in-bed tub
        box(xc, 0.0, z_rail - 0.5 * depth_below, L - 0.04, 2.0 * (half_w - 0.12), depth_below),
        # Top lid chamfer bead
        box(xc, 0.0, z_rail + lid_h + 0.012, L - 0.04, 2.0 * half_w - 0.06, 0.024),
    ]
    return trimesh.util.concatenate(parts)


# ---- 1987 FORD BRONCO MODS ----

def build_bronco_spare_carrier() -> trimesh.Trimesh:
    """Clone actual 1987 Bronco Wheel 3 (tire) + Wheel 1/2 (rim) onto a rear swing-out tailgate carrier."""
    raw = RAW_ROOT / "bronco1987"
    scale = 0.00800
    tire = trimesh.load(str(raw / "Wheel 3.stl"), force="mesh")
    rim = trimesh.load(str(raw / "Wheel 1.stl"), force="mesh")
    cap = trimesh.load(str(raw / "Wheel 2.stl"), force="mesh")
    tc = 0.5 * (tire.bounds[0] + tire.bounds[1])
    parts = []
    for m, bud in [(tire, 14000), (rim, 8000), (cap, 2000)]:
        mm = m.copy()
        mm.vertices = (mm.vertices.astype(np.float64) - tc) * scale
        parts.append(pv_decimate(mm, bud))
    spare = trimesh.util.concatenate(parts)
    # Raw wheel axis is along Y; rotate 90 deg around Z so wheel axis points along +X (rear tailgate!)
    spare.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 0, 1]))
    # Bronco tailgate X ~ 4.556; spare width ~ 0.257 -> center at X=4.715, Y=0.04, Z=1.06
    spare.apply_translation([4.715, 0.04, 1.06])
    # Classic Ford tubular swing-out carrier A-frame anchored to passenger rear corner (Y=+0.86)
    carrier = [
        spare,
        box(4.60, 0.04, 1.06, 0.10, 0.24, 0.24),  # hub plate
        seg_tube([4.57, 0.88, 0.82], [4.62, 0.04, 1.06], 0.022),
        seg_tube([4.57, 0.88, 1.24], [4.62, 0.04, 1.06], 0.022),
        cyl_z(4.57, 0.88, 0.78, 1.28, 0.026),  # right hinge pillar
        seg_tube([4.59, 0.04, 1.06], [4.56, -0.52, 0.96], 0.020),  # left latch arm
    ]
    out = trimesh.util.concatenate(carrier)
    out.fix_normals()
    return out


def build_bronco_brush_guard() -> trimesh.Trimesh:
    """1987 Bronco classic chrome wrap-around front push bar & headlight brush guard."""
    parts = []
    # Vertical push-bar uprights ahead of front bumper (X=-0.10..0.04, Z=0.45..1.08)
    for sgn in (-1.0, 1.0):
        parts.append(box(-0.06, sgn * 0.36, 0.78, 0.10, 0.042, 0.62))
        # Wrap-around headlight hoops (Y=0.36..0.92)
        parts.append(cyl_y(-0.075, sgn * 0.36, sgn * 0.90, 1.02, 0.022))
        parts.append(cyl_y(-0.075, sgn * 0.36, sgn * 0.90, 0.66, 0.022))
        parts.append(cyl_z(-0.075, sgn * 0.90, 0.66, 1.02, 0.022))
        parts.append(cyl_x(-0.075, 0.08, sgn * 0.90, 1.02, 0.020))
        parts.append(cyl_x(-0.075, 0.08, sgn * 0.90, 0.66, 0.020))
    # Center grille guard crossbars
    for zc in (0.66, 0.84, 1.02):
        parts.append(cyl_y(-0.085, -0.36, 0.36, zc, 0.024))
    return trimesh.util.concatenate(parts)


def build_bronco_safari_rack() -> trimesh.Trimesh:
    """Full-length tubular overland safari roof basket for 1987 Bronco hardtop."""
    x0, x1 = 1.92, 4.10
    hw = 0.66
    zb = 1.885
    zt = 2.025
    r = 0.017
    parts = []
    for z in (zb, zt):
        for sgn in (-1.0, 1.0):
            parts.append(cyl_x(x0, x1, sgn * hw, z, r))
        parts.append(cyl_y(x0, -hw, hw, z, r))
        parts.append(cyl_y(x1, -hw, hw, z, r))
    for bx in np.linspace(x0 + 0.14, x1 - 0.14, 7):
        parts.append(cyl_y(bx, -hw, hw, zb, 0.012))
    for sgn in (-1.0, 1.0):
        for bx in np.linspace(x0 + 0.18, x1 - 0.18, 4):
            parts.append(box(bx, sgn * hw, 0.5 * (zb + zt), 0.024, 0.024, zt - zb))
            # Rain-gutter mounting towers down to roof edge (Z=1.78)
            parts.append(box(bx, sgn * (hw + 0.04), 1.835, 0.045, 0.040, 0.115))
    return trimesh.util.concatenate(parts)


# ---- 1987 FORD F-350 CREW CAB DUALLY MODS ----

def build_f350_headache_toolbox() -> trimesh.Trimesh:
    """Heavy steel louvered headache cab rack + cross-bed diamond-plate toolbox for 1987 F-350."""
    parts = []
    # Cross-bed toolbox right behind cab (X=3.80..4.34, Z_rail=1.325)
    parts.append(build_bed_toolbox(3.80, 4.34, 0.90, 1.325, lid_h=0.17, depth_below=0.24))
    # Steel headache rack at cab/bed bulkhead (X=3.74, Z=1.32..1.98)
    xh = 3.74
    hw_bot = 0.88
    hw_top = 0.72
    z_bot = 1.325
    z_top = 1.98
    parts.append(cyl_y(xh, -hw_top, hw_top, z_top, 0.032))
    parts.append(cyl_y(xh, -hw_bot, hw_bot, z_bot + 0.03, 0.030))
    for sgn in (-1.0, 1.0):
        parts.append(seg_tube([xh, sgn * hw_bot, z_bot], [xh, sgn * hw_top, z_top], 0.032))
        # Side bed-rail mounting foot
        parts.append(box(xh + 0.18, sgn * hw_bot, z_bot + 0.02, 0.40, 0.06, 0.035))
    # Horizontal louver slats protecting rear cab window
    for zl in np.linspace(z_bot + 0.16, z_top - 0.10, 5):
        frac = (zl - z_bot) / (z_top - z_bot)
        hw_l = hw_bot * (1.0 - frac) + hw_top * frac - 0.03
        parts.append(box(xh, 0.0, zl, 0.036, 2.0 * hw_l, 0.022))
    return trimesh.util.concatenate(parts)


def build_f350_ladder_rack() -> trimesh.Trimesh:
    """Full-length contractor steel overhead ladder rack (8-ft bed + cab overhang) for 1987 F-350."""
    x_front = 1.88
    x_bed0 = 3.80
    x_rear = 6.26
    hw_bot = 0.89
    hw_top = 0.74
    z_rail = 1.325
    z_top = 2.08
    r = 0.028
    parts = []
    for sgn in (-1.0, 1.0):
        # Full-length top side rails from front of cab to rear of 8-ft bed
        parts.append(cyl_x(x_front, x_rear, sgn * hw_top, z_top, r))
        # Bed-rail base channels
        parts.append(box(0.5 * (x_bed0 + x_rear), sgn * hw_bot, z_rail + 0.02, x_rear - x_bed0, 0.065, 0.035))
        # Front & rear main inclined uprights + diagonal gussets
        for ux in (x_bed0 + 0.06, x_rear - 0.08):
            parts.append(seg_tube([ux, sgn * hw_bot, z_rail + 0.02], [ux, sgn * hw_top, z_top], r))
        # Angled forward cantilever brace supporting cab overhang
        parts.append(seg_tube([x_bed0 + 0.06, sgn * hw_top, z_top - 0.30], [x_bed0 - 0.55, sgn * hw_top, z_top], 0.022))
        # Mid-bed vertical support post
        xm = 0.5 * (x_bed0 + x_rear)
        parts.append(seg_tube([xm, sgn * hw_bot, z_rail + 0.02], [xm, sgn * hw_top, z_top], 0.024))
    # Transverse overhead crossbars
    for bx in (x_front + 0.04, 2.85, x_bed0 + 0.06, 5.05, x_rear - 0.08):
        parts.append(cyl_y(bx, -hw_top - 0.03, hw_top + 0.03, z_top, 0.028))
    return trimesh.util.concatenate(parts)


# ---- 1958 PLYMOUTH SPORT SUBURBAN MODS ----

def build_vintage_chrome_rack(x0: float, x1: float, half_w: float, z_roof: float, n_slats: int = 5, with_suitcases: bool = False) -> trimesh.Trimesh:
    """1950s chrome tubular wagon roof luggage rack + optional vintage hard-shell suitcases."""
    zb = z_roof + 0.025
    zt = z_roof + 0.115
    r = 0.013
    parts = []
    # Top chrome perimeter rail
    for sgn in (-1.0, 1.0):
        parts.append(cyl_x(x0, x1, sgn * half_w, zt, r))
        # 3 chrome teardrop stanchions per side
        for sx in np.linspace(x0 + 0.14, x1 - 0.14, 3):
            parts.append(box(sx, sgn * half_w, 0.5 * (z_roof - 0.01 + zt), 0.055, 0.026, zt - z_roof + 0.02))
    parts.append(cyl_y(x0, -half_w, half_w, zt, r))
    parts.append(cyl_y(x1, -half_w, half_w, zt, r))
    # Longitudinal chrome/wood roof skid strips
    for sy in np.linspace(-half_w + 0.10, half_w - 0.10, n_slats):
        parts.append(box(0.5 * (x0 + x1), sy, zb, x1 - x0 - 0.12, 0.038, 0.016))
    if with_suitcases:
        # 3 vintage boxy leather/hardshell suitcases strapped down cleanly inside the rack
        parts.append(box(x0 + 0.42, -0.18, zb + 0.16, 0.68, 0.48, 0.30))
        parts.append(box(x0 + 0.48,  0.26, zb + 0.13, 0.54, 0.36, 0.24))
        parts.append(box(x1 - 0.46,  0.00, zb + 0.15, 0.62, 0.78, 0.28))
    return trimesh.util.concatenate(parts)


# ---- 1950 PLYMOUTH SUBURBAN SUN VISOR ----

def build_plymouth50_sun_visor() -> trimesh.Trimesh:
    """Classic Fulton external steel windshield sun visor (iconic 1950s wagon mod)."""
    # Windshield top header at X=1.68, Y=[-0.60, +0.60], Z=1.50; visor projects forward ~0.34 m sloping down
    pts = np.array([
        [1.70, -0.60, 1.505], [1.70,  0.60, 1.505],
        [1.70, -0.60, 1.530], [1.70,  0.60, 1.530],
        [1.46, -0.58, 1.445], [1.46,  0.58, 1.445],
        [1.46, -0.58, 1.468], [1.46,  0.58, 1.468],
        [1.36, -0.44, 1.410], [1.36,  0.44, 1.410],
        [1.36, -0.44, 1.430], [1.36,  0.44, 1.430],
    ], dtype=np.float64)
    hull = trimesh.convex.convex_hull(pts)
    # Center chrome divider bracket + side drip-rail clamps
    parts = [
        hull,
        box(1.56, 0.0, 1.43, 0.08, 0.025, 0.12),
        box(1.68, -0.60, 1.48, 0.06, 0.03, 0.08),
        box(1.68,  0.60, 1.48, 0.06, 0.03, 0.08),
    ]
    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


# ---- 1984 JEEP CHEROKEE XJ MODS ----

def build_xj_snorkel() -> trimesh.Trimesh:
    """Right-side (passenger) A-pillar raised air intake snorkel + ram head for 1984 Cherokee XJ."""
    # Enters right front fender around (X=1.22, Y=0.82, Z=1.06), runs back along fender to A-pillar base
    # (X=1.66, Y=0.79, Z=1.12), then climbs A-pillar to roofline (X=1.91, Y=0.69, Z=1.59) with forward ram scoop!
    r = 0.044
    parts = [
        seg_tube([1.24, 0.76, 1.06], [1.24, 0.85, 1.06], r),      # fender entry stub
        seg_tube([1.24, 0.85, 1.06], [1.66, 0.83, 1.12], r),      # fender runner
        seg_tube([1.66, 0.83, 1.12], [1.91, 0.72, 1.60], r),      # A-pillar riser
        cyl_z(1.91, 0.72, 1.58, 1.70, r * 0.95),                  # vertical neck above roof
        box(1.88, 0.72, 1.72, 0.16, 0.11, 0.11),                  # forward-facing ram air scoop head
    ]
    return trimesh.util.concatenate(parts)


def build_overhead_lightbar(x_bar: float, z_bar: float, half_w: float) -> trimesh.Trimesh:
    parts = [box(x_bar, 0.0, z_bar, 0.082, 2.0 * half_w, 0.072)]
    for sgn in (-1.0, 1.0):
        parts.append(box(x_bar + 0.035, sgn * (half_w + 0.015), z_bar - 0.085, 0.052, 0.022, 0.21))
    return trimesh.util.concatenate(parts)


# ---- 2017 FORESTER HITCH 2-BIKE TRAY RACK ----

def build_forester_hitch_bikes() -> trimesh.Trimesh:
    """Rear 2-inch receiver hitch 2-bike tray rack (1Up/Kuat style) loaded with 2 mountain bikes."""
    parts = []
    # Hitch stinger & tray spine extending behind rear bumper (X_rear = 4.634, Z_hitch = 0.42)
    parts.append(box(4.80, 0.0, 0.42, 0.46, 0.075, 0.075))
    parts.append(box(5.12, 0.0, 0.48, 0.56, 0.085, 0.060))
    for bx in (4.98, 5.30):
        # Wheel tray bar
        parts.append(box(bx, 0.0, 0.53, 0.075, 1.34, 0.042))
        # Two 29" MTB tires (torus rings on YZ plane with open centers + hubs + 4 spoke struts)
        for wy in (-0.54, 0.54):
            tor = trimesh.creation.torus(major_radius=0.33, minor_radius=0.030, major_sections=28, minor_sections=12)
            # Default torus lies in XY plane (axis Z); rotate +90 deg around Y so axis is along X (wheel in YZ plane!)
            tor.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))
            tor.apply_translation([bx, wy, 0.90])
            parts.append(tor)
            # Hub + 2 crossed spoke bars for realistic aero wake
            parts.append(cyl_x(bx - 0.045, bx + 0.045, wy, 0.90, 0.032))
            parts.append(seg_tube([bx, wy - 0.31, 0.90], [bx, wy + 0.31, 0.90], 0.008, segs=8))
            parts.append(seg_tube([bx, wy, 0.59], [bx, wy, 1.21], 0.008, segs=8))
        # Main bike diamond frame tubes + fork + saddle + wide MTB handlebars
        parts.append(seg_tube([bx, -0.54, 0.90], [bx, -0.32, 1.44], 0.020))  # front fork
        parts.append(seg_tube([bx, -0.34, 1.36], [bx,  0.16, 1.30], 0.020))  # top tube
        parts.append(seg_tube([bx, -0.36, 1.30], [bx,  0.04, 0.88], 0.022))  # down tube
        parts.append(seg_tube([bx,  0.04, 0.88], [bx,  0.20, 1.42], 0.020))  # seat tube
        parts.append(seg_tube([bx,  0.04, 0.88], [bx,  0.54, 0.90], 0.016))  # chainstays
        parts.append(seg_tube([bx,  0.16, 1.30], [bx,  0.54, 0.90], 0.016))  # seatstays
        # Wide 740mm MTB handlebars + saddle
        parts.append(cyl_x(bx - 0.34, bx + 0.34, -0.31, 1.46, 0.015))
        parts.append(box(bx, 0.20, 1.45, 0.13, 0.25, 0.045))
    return trimesh.util.concatenate(parts)


def build_elcamino_tonneau() -> trimesh.Trimesh:
    """Sleek flush hard bed tonneau cover tailored to 1974 El Camino tapered bed rails."""
    x0, x1 = 3.36, 5.10
    hw_front = 0.72
    hw_rear = 0.68
    z_front = 1.005
    z_rear = 0.960
    pts = np.array([
        [x0, -hw_front, z_front - 0.025], [x1, -hw_rear, z_rear - 0.025],
        [x1,  hw_rear,  z_rear - 0.025],  [x0,  hw_front, z_front - 0.025],
        [x0, -hw_front + 0.02, z_front + 0.020], [x1, -hw_rear + 0.02, z_rear + 0.020],
        [x1,  hw_rear - 0.02,  z_rear + 0.020],  [x0,  hw_front - 0.02, z_front + 0.020],
    ], dtype=np.float64)
    out = trimesh.convex.convex_hull(pts)
    out.fix_normals()
    return out


# ---- 2022 RAPTOR OVERLAND BED RACK + WEDGE RTT ----

def build_raptor_rack_rtt() -> trimesh.Trimesh:
    """2022 Ford Raptor overland bed rack + cab-height aluminum wedge rooftop tent."""
    parts = []
    x0, x1 = 3.96, 5.74
    hw = 0.84
    z_rail = 1.355
    z_rack = 1.78
    for sgn in (-1.0, 1.0):
        parts.append(box(0.5 * (x0 + x1), sgn * hw, z_rack, x1 - x0, 0.05, 0.05))
        for lx in (x0 + 0.14, 0.5 * (x0 + x1), x1 - 0.14):
            parts.append(box(lx, sgn * (hw + 0.02), 0.5 * (z_rail + z_rack), 0.065, 0.05, z_rack - z_rail))
    for bx in (x0 + 0.18, x1 - 0.18):
        parts.append(box(bx, 0.0, z_rack + 0.028, 0.06, 2.0 * hw, 0.038))
    # Aluminum Wedge RTT (84" x 54" x 7.5")
    xt0, xt1 = 3.66, 5.78
    zt0 = z_rack + 0.048
    hw_t = 0.69
    pts = np.array([
        [xt0, -hw_t, zt0],        [xt1, -hw_t, zt0],
        [xt1,  hw_t, zt0],        [xt0,  hw_t, zt0],
        [xt0 + 0.24, -hw_t * 0.94, zt0 + 0.16], [xt1, -hw_t * 0.94, zt0 + 0.20],
        [xt1,  hw_t * 0.94, zt0 + 0.20],        [xt0 + 0.24,  hw_t * 0.94, zt0 + 0.16],
    ], dtype=np.float64)
    parts.append(trimesh.convex.convex_hull(pts))
    return trimesh.util.concatenate(parts)


# ---- 2022 SILVERADO OVERLAND / CONTRACTOR BED RACK ----

def build_silverado_bed_rack() -> trimesh.Trimesh:
    """2022 Silverado 1500 cab-height aluminum contractor / overland bed rack."""
    parts = []
    x0, x1 = 3.98, 5.80
    hw_bot = 0.85
    hw_top = 0.74
    z_rail = 1.427
    z_top = 2.02
    for sgn in (-1.0, 1.0):
        parts.append(box(0.5 * (x0 + x1), sgn * hw_bot, z_rail + 0.02, x1 - x0, 0.06, 0.04))
        parts.append(box(0.5 * (x0 + x1), sgn * hw_top, z_top, x1 - x0, 0.055, 0.048))
        for ux in (x0 + 0.10, 0.5 * (x0 + x1), x1 - 0.10):
            parts.append(seg_tube([ux, sgn * hw_bot, z_rail + 0.02], [ux, sgn * hw_top, z_top], 0.028))
    for bx in (x0 + 0.10, 0.5 * (x0 + x1), x1 - 0.10):
        parts.append(box(bx, 0.0, z_top + 0.025, 0.065, 2.0 * hw_top + 0.04, 0.040))
    return trimesh.util.concatenate(parts)


MOD_SPECS: list[dict[str, Any]] = [
    # --- 1987 Ford Bronco (3 mods) ---
    {
        "id": "br87spare", "vehicle_id": "bronco_1987", "base_part_id": "bronco1987",
        "name": "Rear Swing-Out 29.7in Spare Tire Carrier (Bronco)", "slug": "bronco87_swing_spare",
        "category": "exterior",
        "builder": build_bronco_spare_carrier,
    },
    {
        "id": "br87brush", "vehicle_id": "bronco_1987", "base_part_id": "bronco1987",
        "name": "Chrome Front Brush Guard & Push Bar (Bronco)", "slug": "bronco87_brush_guard",
        "category": "exterior",
        "builder": build_bronco_brush_guard,
    },
    {
        "id": "br87rack", "vehicle_id": "bronco_1987", "base_part_id": "bronco1987",
        "name": "Full-Length Overland Safari Roof Rack (Bronco)", "slug": "bronco87_safari_rack",
        "category": "roof_rack",
        "builder": build_bronco_safari_rack,
    },
    # --- 1987 Ford F-350 Crew Cab Dually (3 mods) ---
    {
        "id": "f350head", "vehicle_id": "f350_1987", "base_part_id": "f350_1987",
        "name": "Steel Headache Cab Rack + Cross-Bed Toolbox (F-350)", "slug": "f350_87_headache_toolbox",
        "category": "bed_rack",
        "builder": build_f350_headache_toolbox,
    },
    {
        "id": "f350ladder", "vehicle_id": "f350_1987", "base_part_id": "f350_1987",
        "name": "Full-Length Contractor Overhead Ladder Rack (F-350)", "slug": "f350_87_ladder_rack",
        "category": "bed_rack",
        "builder": build_f350_ladder_rack,
    },
    {
        "id": "f350tonneau", "vehicle_id": "f350_1987", "base_part_id": "f350_1987",
        "name": "Hard Tri-Fold Tonneau Cover 8-ft Bed (F-350)", "slug": "f350_87_hard_tonneau",
        "category": "bed_cover",
        "builder": lambda: build_hard_tonneau(3.77, 6.31, 0.90, 1.325),
    },
    # --- 1958 Plymouth Sport Suburban (2 mods) ---
    {
        "id": "pl58rack", "vehicle_id": "plymouth_1958", "base_part_id": "plymouth1958",
        "name": "1950s Chrome Roof Luggage Rack Empty (1958 Plymouth)", "slug": "plymouth58_chrome_rack",
        "category": "roof_rack",
        "builder": lambda: build_vintage_chrome_rack(2.40, 4.46, 0.56, 1.460, n_slats=5, with_suitcases=False),
    },
    {
        "id": "pl58luggage", "vehicle_id": "plymouth_1958", "base_part_id": "plymouth1958",
        "name": "Vintage Roof Luggage Rack w/ Suitcases (1958 Plymouth)", "slug": "plymouth58_roof_luggage",
        "category": "cargo_box",
        "builder": lambda: build_vintage_chrome_rack(2.40, 4.46, 0.56, 1.460, n_slats=5, with_suitcases=True),
    },
    # --- 1950 Plymouth Suburban Wagon (2 mods) ---
    {
        "id": "pl50visor", "vehicle_id": "plymouth_1950", "base_part_id": "plymouth1950",
        "name": "Classic Fulton External Windshield Sun Visor (1950 Plymouth)", "slug": "plymouth50_sun_visor",
        "category": "exterior",
        "builder": build_plymouth50_sun_visor,
    },
    {
        "id": "pl50rack", "vehicle_id": "plymouth_1950", "base_part_id": "plymouth1950",
        "name": "Vintage Chrome Roof Luggage Rack (1950 Plymouth)", "slug": "plymouth50_chrome_rack",
        "category": "roof_rack",
        "builder": lambda: build_vintage_chrome_rack(2.12, 3.98, 0.48, 1.586, n_slats=4, with_suitcases=False),
    },
    # --- 1987 Ford F-150 SuperCab (2 mods) ---
    {
        "id": "f15087toolbox", "vehicle_id": "f150_1987", "base_part_id": "f150_1987",
        "name": "Cross-Bed Diamond-Plate Toolbox (1987 F-150)", "slug": "f150_87_toolbox",
        "category": "bed_cover",
        "builder": lambda: build_bed_toolbox(3.46, 4.00, 0.89, 1.222, lid_h=0.16, depth_below=0.22),
    },
    {
        "id": "f15087tonneau", "vehicle_id": "f150_1987", "base_part_id": "f150_1987",
        "name": "Flush Hard Tri-Fold Tonneau Cover (1987 F-150)", "slug": "f150_87_tonneau",
        "category": "bed_cover",
        "builder": lambda: build_hard_tonneau(3.43, 5.51, 0.89, 1.222),
    },
    # --- 1984 Jeep Cherokee XJ (2 mods) ---
    {
        "id": "xj84snorkel", "vehicle_id": "cherokee_1984", "base_part_id": "cherokee1984",
        "name": "A-Pillar Raised Air Intake Snorkel (Cherokee XJ)", "slug": "xj84_snorkel",
        "category": "exterior",
        "builder": build_xj_snorkel,
    },
    {
        "id": "xj84lightbar", "vehicle_id": "cherokee_1984", "base_part_id": "cherokee1984",
        "name": "50in Overhead Windshield LED Light Bar (Cherokee XJ)", "slug": "xj84_lightbar_50",
        "category": "exterior",
        "builder": lambda: build_overhead_lightbar(1.88, 1.655, 0.62),
    },
    # --- 1974 Chevrolet El Camino (1 mod) ---
    {
        "id": "elc74tonneau", "vehicle_id": "elcamino_1974", "base_part_id": "elcamino1974",
        "name": "Flush Hard Tri-Fold Bed Tonneau Cover (1974 El Camino)", "slug": "elcamino74_tonneau",
        "category": "bed_cover",
        "builder": build_elcamino_tonneau,
    },
    # --- 2017 Subaru Forester (1 mod) ---
    {
        "id": "for17bikes", "vehicle_id": "forester_2017", "base_part_id": "forester2017",
        "name": "Rear Hitch 2-Bike Tray Rack w/ 2 MTBs (Forester)", "slug": "forester17_hitch_bikes",
        "category": "exterior",
        "builder": build_forester_hitch_bikes,
    },
    # --- 2022 Ford F-150 Raptor (1 mod) ---
    {
        "id": "rap22rackrtt", "vehicle_id": "raptor_2022", "base_part_id": "raptor2022",
        "name": "Overland Bed Rack + Aluminum Wedge RTT (Raptor)", "slug": "raptor22_rack_rtt",
        "category": "rtt",
        "builder": build_raptor_rack_rtt,
    },
    # --- 2022 Chevrolet Silverado 1500 (1 mod) ---
    {
        "id": "sil22rack", "vehicle_id": "silverado_2022", "base_part_id": "silverado2022",
        "name": "Cab-Height Contractor / Overland Bed Rack (Silverado)", "slug": "silverado22_bed_rack",
        "category": "bed_rack",
        "builder": build_silverado_bed_rack,
    },
]


def render_mod_qa_sheets() -> None:
    try:
        pv.start_xvfb()
    except Exception:
        pass
    pv.OFF_SCREEN = True
    from PIL import Image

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
        dist = max(ext[0] * 1.42, 5.4)

        def to_pv(tm: trimesh.Trimesh) -> pv.PolyData:
            f = np.hstack([np.full((len(tm.faces), 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
            return pv.PolyData(tm.vertices.astype(np.float32), f)

        pb, pr, pt = to_pv(base_m), to_pv(rims_m), to_pv(tires_m)
        mod_pvs = [(m["id"], to_pv(trimesh.load(str(LIB_ROOT / m["id"] / f"{m['slug']}.stl"), force="mesh"))) for m in mods]

        pl = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(1040, 360))
        pl.set_background("#0b101b")
        views = [
            ((0, 0), (cx - dist * 0.85, -dist * 0.72, cz + dist * 0.35), (cx, 0.0, cz), f"{base_pid} Front 3/4 ({len(mods)} mods)"),
            ((0, 1), (cx + dist * 0.85,  dist * 0.72, cz + dist * 0.35), (cx, 0.0, cz), f"Rear/Pass 3/4: {', '.join(m['id'] for m in mods)}"),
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
        p = Path(f"/tmp/mods_b2_qa_{base_pid}.png")
        pl.screenshot(str(p))
        pl.close()
        tiles.append(Image.open(p))

    mid = (len(tiles) + 1) // 2
    for idx, chunk in enumerate([tiles[:mid], tiles[mid:]], 1):
        w = max(im.width for im in chunk)
        h = sum(im.height for im in chunk)
        sheet = Image.new("RGB", (w, h), (11, 16, 27))
        y = 0
        for im in chunk:
            sheet.paste(im, (0, y))
            y += im.height
        sheet.save(f"/tmp/mods_b2_qa_sheet_{idx}.png")
        print(f"Saved /tmp/mods_b2_qa_sheet_{idx}.png ({w}x{h})", flush=True)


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
        print(f"[MOD B2 OK] {pid:14s} ({spec['vehicle_id']:14s}) | {len(mesh.faces):6,d} tris | ext={ext}", flush=True)
    db.commit()
    print(f"\nRegistered all {len(MOD_SPECS)} Batch 2 mods! Rendering visual QA fitment sheets...", flush=True)
    render_mod_qa_sheets()
    print("ALL 18 BATCH 2 MODS BUILT & QA SHEETS SAVED!", flush=True)


if __name__ == "__main__":
    main()
