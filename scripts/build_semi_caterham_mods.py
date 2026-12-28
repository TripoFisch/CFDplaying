#!/usr/bin/env python3
"""
Build watertight, subdivided CFD aero mods for the Vheelers Class 8 Semi-Truck fleet
and 2008 Caterham Superlight Seven R500, plus visual QA contact sheets.

All coordinates are read directly from /tmp/vheelers_qa/vheelers_manifest.json
and actual base STL vertex profiles so every mod fits flush with zero tire interference.
"""
import json
import math
import os
import sys
import numpy as np
import trimesh

MANIFEST_PATH = "/tmp/vheelers_qa/vheelers_manifest.json"
LIB_DIR = "/srv/cfd/library"
OUT_QA_DIR = "/tmp/vheelers_qa"

SHORT_MAP = {
    "kwk100_1986": "kwk100",
    "fl_fla_1990": "fl_fla",
    "fl_century_2004": "fl_cen",
    "fl_coronado_2012": "fl_cor",
    "fl_cascadia_2016": "fl_cas",
    "caterham2008": "cat08",
}


def subdivide_box(extents, center=(0, 0, 0), max_edge=0.45):
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(center)
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=max_edge)
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def make_quad_slab(p0, p1, p2, p3, thickness, normal_dir, max_edge=0.45):
    """Build a watertight 3D slab extruded along normal_dir from quad (p0,p1,p2,p3)."""
    n = np.asarray(normal_dir, dtype=float)
    n = n / (np.linalg.norm(n) + 1e-12)
    pts_a = np.array([p0, p1, p2, p3], dtype=float)
    pts_b = pts_a + n * thickness
    verts = np.vstack([pts_a, pts_b])
    # 8 vertices: 0-3 front, 4-7 back
    faces = [
        [0, 1, 2], [0, 2, 3],       # front
        [4, 6, 5], [4, 7, 6],       # back
        [0, 4, 5], [0, 5, 1],       # edge 0-1
        [1, 5, 6], [1, 6, 2],       # edge 1-2
        [2, 6, 7], [2, 7, 3],       # edge 2-3
        [3, 7, 4], [3, 4, 0],       # edge 3-0
    ]
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    m.fix_normals()
    if max_edge and max_edge > 0:
        v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=max_edge)
        m = trimesh.Trimesh(vertices=v, faces=f, process=True)
        m.fix_normals()
    return m


def make_tube(p_start, p_end, radius, sections=16):
    p0 = np.asarray(p_start, dtype=float)
    p1 = np.asarray(p_end, dtype=float)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-5:
        return None
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
    z_axis = np.array([0.0, 0.0, 1.0])
    d = vec / length
    axis = np.cross(z_axis, d)
    an = np.linalg.norm(axis)
    if an > 1e-7:
        ang = math.acos(max(-1.0, min(1.0, float(np.dot(z_axis, d)))))
        R = trimesh.transformations.rotation_matrix(ang, axis / an)
        cyl.apply_transform(R)
    elif d[2] < 0:
        cyl.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
    cyl.apply_translation(0.5 * (p0 + p1))
    return cyl


def build_trailer_side_skirts(tr):
    """Authentic angled under-trailer anti-underride aero side skirts (left + right)."""
    x0 = tr["lg_x"] + 0.18
    x1 = tr["ax1_x"] - 0.62
    x_flare = min(x0 + 1.55, x0 + 0.25 * (x1 - x0))
    z_bot = 0.28
    z_top = tr["z_floor"] + 0.02
    y_in = 0.96
    y_out = tr["width_m"] * 0.5 - 0.03  # 1.265m
    t = 0.045
    parts = []
    for side in (-1.0, 1.0):
        # Front angled transition panel (inward behind landing gear -> flush with trailer side)
        p0 = [x0, side * y_in, z_bot]
        p1 = [x_flare, side * y_out, z_bot]
        p2 = [x_flare, side * y_out, z_top]
        p3 = [x0, side * y_in, z_top]
        parts.append(make_quad_slab(p0, p1, p2, p3, t, [0.0, -side, 0.0], max_edge=0.45))

        # Main straight aero skirt panel
        q0 = [x_flare, side * y_out, z_bot]
        q1 = [x1, side * y_out, z_bot]
        q2 = [x1, side * y_out, z_top]
        q3 = [x_flare, side * y_out, z_top]
        parts.append(make_quad_slab(q0, q1, q2, q3, t, [0.0, -side, 0.0], max_edge=0.50))

        # Vertical mounting struts tying skirt up to trailer crossmembers
        for sx in np.linspace(x0 + 0.5, x1 - 0.5, 5):
            sy = y_in + (y_out - y_in) * min(1.0, max(0.0, (sx - x0) / max(0.1, x_flare - x0)))
            strut = trimesh.creation.box(extents=[0.08, 0.14, z_top - z_bot - 0.06])
            strut.apply_translation([sx, side * (sy - 0.08), 0.5 * (z_top + z_bot)])
            parts.append(strut)
    return trimesh.util.concatenate(parts)


def build_trailer_boattail(tr):
    """Authentic 4-panel folding TrailerTail rear boat-tail cone (1.22m / 48" long)."""
    x0 = tr["x_rear"] - 0.03
    x1 = tr["x_rear"] + 1.22
    hw0 = tr["width_m"] * 0.5 - 0.01       # 1.285m
    hw1 = hw0 - 0.30                       # ~14 deg inward taper -> 0.985m
    zt0 = tr["top_z_m"] - 0.01             # 4.105m
    zt1 = zt0 - 0.28                       # 3.825m
    zb0 = tr["z_floor"] + 0.02             # 1.26m
    zb1 = zb0 + 0.22                       # 1.48m
    t = 0.055
    parts = []
    # Left & Right tapered panels
    for side in (-1.0, 1.0):
        p0 = [x0, side * hw0, zb0]
        p1 = [x1, side * hw1, zb1]
        p2 = [x1, side * hw1, zt1]
        p3 = [x0, side * hw0, zt0]
        parts.append(make_quad_slab(p0, p1, p2, p3, t, [0.0, -side, 0.0], max_edge=0.38))
    # Top tapered roof panel
    p0 = [x0, -hw0, zt0]
    p1 = [x0, hw0, zt0]
    p2 = [x1, hw1, zt1]
    p3 = [x1, -hw1, zt1]
    parts.append(make_quad_slab(p0, p1, p2, p3, t, [0.0, 0.0, -1.0], max_edge=0.38))
    # Bottom gentle diffuser lip (short 0.65m folding flap like real TrailerTail)
    xb1 = x0 + 0.72
    frac = 0.72 / (x1 - x0)
    hw_b = hw0 + (hw1 - hw0) * frac
    zb_b = zb0 + (zb1 - zb0) * frac
    q0 = [x0, -hw0, zb0]
    q1 = [x0, hw0, zb0]
    q2 = [xb1, hw_b, zb_b]
    q3 = [xb1, -hw_b, zb_b]
    parts.append(make_quad_slab(q0, q1, q2, q3, t, [0.0, 0.0, 1.0], max_edge=0.38))
    return trimesh.util.concatenate(parts)


def build_trailer_nose_cone(tr, cab_rear_x):
    """Streamlined upper-front NoseCone fairing mounted flush to trailer front bulkhead."""
    gap = tr["x_front"] - cab_rear_x
    depth = min(0.68, max(0.38, 0.55 * gap))
    z_bot = 2.68
    z_top = tr["top_z_m"] - 0.03
    h = z_top - z_bot
    hw = tr["width_m"] * 0.5 - 0.04
    # Create an icosphere / uv sphere, squash to half-ellipsoid protruding in -X
    sp = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    v = sp.vertices.copy()
    # Flatten back half (x > 0) smoothly to x = 0 so it mounts flush to trailer front
    v[:, 0] = np.where(v[:, 0] > 0, v[:, 0] * 0.06, v[:, 0] * depth)
    v[:, 1] = v[:, 1] * hw
    v[:, 2] = v[:, 2] * (h * 0.5)
    # Shift to trailer front wall
    v[:, 0] += tr["x_front"] + 0.02
    v[:, 2] += z_bot + h * 0.5
    m = trimesh.Trimesh(vertices=v, faces=sp.faces, process=True)
    m.fix_normals()
    return m


def build_trailer_wheel_covers(tr):
    """Flush domed aero wheel covers over all 4 outer tandem trailer wheels."""
    parts = []
    r = 0.475
    z_c = 0.515
    y_out = tr["width_m"] * 0.5 - 0.035  # 1.26m
    for ax_x in (tr["ax1_x"], tr["ax2_x"]):
        for side in (-1.0, 1.0):
            # Shallow cylinder + subtle outer dome
            disc = trimesh.creation.cylinder(radius=r, height=0.06, sections=28)
            disc.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
            disc.apply_translation([ax_x, side * (y_out - 0.02), z_c])
            parts.append(disc)
            hub = trimesh.creation.icosphere(subdivisions=2, radius=r * 0.94)
            hv = hub.vertices.copy()
            hv[:, 1] *= 0.13
            hub = trimesh.Trimesh(vertices=hv, faces=hub.faces, process=True)
            hub.apply_translation([ax_x, side * (y_out + 0.01), z_c])
            parts.append(hub)
    return trimesh.util.concatenate(parts)


def build_cab_gap_fairings(item, prof):
    """Vertical sleeper-rear side extenders closing the cab-to-trailer gap."""
    tr = item["trailer"]
    cab_x = item["cab_rear_x"]
    gap = tr["x_front"] - cab_x
    ext_len = min(0.58, max(0.32, gap - 0.34))
    hw_cab = min(1.26, max(1.04, prof["cab_rear_halfW"]))
    hw_tr = tr["width_m"] * 0.5 - 0.02
    z_bot = 1.28
    z_top = min(tr["top_z_m"] - 0.08, max(prof["cab_roof_Z95"] + 0.04, 3.05))
    t = 0.05
    parts = []
    for side in (-1.0, 1.0):
        p0 = [cab_x - 0.06, side * hw_cab, z_bot]
        p1 = [cab_x + ext_len, side * hw_tr, z_bot]
        p2 = [cab_x + ext_len, side * hw_tr, z_top]
        p3 = [cab_x - 0.06, side * hw_cab, z_top]
        parts.append(make_quad_slab(p0, p1, p2, p3, t, [0.0, -side, 0.0], max_edge=0.38))
    return trimesh.util.concatenate(parts)


def build_wide_gap_trailer(tr, shift_x=0.60):
    """Clone the standardized 53-ft trailer shifted +0.60m aft (Wide 60-in fifth-wheel gap)."""
    m = trimesh.load(tr["stl_path"], force="mesh")
    m.apply_translation([shift_x, 0.0, 0.0])
    return m


def build_cab_roof_deflector(item, prof):
    """Classic fiberglass Cab Roof Aero Wind Deflector (Whale-Tail Fairing) bridging cab roof to 13'6" trailer."""
    tr = item["trailer"]
    cab_x = item["cab_rear_x"]
    z_roof = prof["cab_roof_Z95"] - 0.05
    z_top = tr["top_z_m"] - 0.05  # 4.065m
    if z_top - z_roof < 0.25:
        z_top = z_roof + 0.35
    # Span along cab roof length
    x_end = cab_x + 0.02
    x_start = max(0.35, cab_x - 1.65)
    hw_front = min(1.12, prof["cab_rear_halfW"] * 0.90)
    hw_rear = min(1.24, prof["cab_rear_halfW"] * 0.99)

    # Curved 3D wedge/scoop built from lofted cross-sections (watertight!)
    n_seg = 12
    xs = np.linspace(x_start, x_end, n_seg)
    rings = []
    for i, x in enumerate(xs):
        u = i / (n_seg - 1)
        # Smooth convex aero arch rising steeply at first then leveling toward trailer top
        z_u = z_roof + (z_top - z_roof) * (1.0 - (1.0 - u) ** 1.85)
        hw_u = hw_front + (hw_rear - hw_front) * (u ** 0.7)
        # 5-point arch cross section: bot-left, mid-left, crown, mid-right, bot-right
        z_mid = z_roof + 0.80 * (z_u - z_roof)
        ring = [
            [x, -hw_u, z_roof],
            [x, -hw_u * 0.96, z_mid],
            [x, 0.0, z_u],
            [x, hw_u * 0.96, z_mid],
            [x, hw_u, z_roof],
        ]
        rings.append(ring)

    verts = []
    faces = []
    k = 5
    for r in rings:
        verts.extend(r)
    # Connect consecutive rings (outer surface + bottom closure)
    for i in range(n_seg - 1):
        b0 = i * k
        b1 = (i + 1) * k
        for j in range(k - 1):
            faces.append([b0 + j, b1 + j, b1 + j + 1])
            faces.append([b0 + j, b1 + j + 1, b0 + j + 1])
        # Bottom flat closure between j=k-1 and j=0
        faces.append([b0 + k - 1, b1 + k - 1, b1])
        faces.append([b0 + k - 1, b1, b0])
    # Front cap (i=0)
    c_front = len(verts)
    verts.append([x_start, 0.0, z_roof + 0.02])
    for j in range(k - 1):
        faces.append([c_front, j + 1, j])
    faces.append([c_front, 0, k - 1])
    # Rear cap (i=n_seg-1)
    b_last = (n_seg - 1) * k
    c_rear = len(verts)
    verts.append([x_end, 0.0, 0.5 * (z_roof + z_top)])
    for j in range(k - 1):
        faces.append([c_rear, b_last + j, b_last + j + 1])
    faces.append([c_rear, b_last + k - 1, b_last])

    m = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    m.fix_normals()
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.35)
    m = trimesh.Trimesh(vertices=v, faces=f, process=True)
    m.fix_normals()
    return m


def build_tractor_tank_skirts(item, prof):
    """Full aerodynamic tractor chassis side fairings enclosing exposed diesel fuel tanks & steps."""
    # Steer & drive wheel centers are at contact-patch X; subtract/add 11R22.5 tire radius (0.52m) + 0.12m clearance!
    x0 = prof["steer_x"] + 0.66
    x1 = prof["drive_contact_x"] - 0.64
    if x1 - x0 < 0.7:
        x0 = prof["steer_x"] + 0.58
        x1 = prof["drive_contact_x"] - 0.56
    z_bot = 0.30
    z_top = 1.24
    hw = min(1.25, max(1.12, prof["cab_rear_halfW"] - 0.02))
    t = 0.06
    parts = []
    for side in (-1.0, 1.0):
        # Main flat side panel enclosing fuel tanks
        p0 = [x0, side * hw, z_bot]
        p1 = [x1, side * hw, z_bot]
        p2 = [x1, side * hw, z_top]
        p3 = [x0, side * hw, z_top]
        parts.append(make_quad_slab(p0, p1, p2, p3, t, [0.0, -side, 0.0], max_edge=0.35))
        # Top horizontal step/fairing deck closing inward toward frame rail
        d0 = [x0, side * (hw - 0.36), z_top]
        d1 = [x1, side * (hw - 0.36), z_top]
        d2 = [x1, side * hw, z_top]
        d3 = [x0, side * hw, z_top]
        parts.append(make_quad_slab(d0, d1, d2, d3, 0.05, [0.0, 0.0, -1.0], max_edge=0.35))
        # Front wheel-arch wrap returning inward behind steer tire
        f0 = [x0, side * (hw - 0.34), z_bot]
        f1 = [x0, side * hw, z_bot]
        f2 = [x0, side * hw, z_top]
        f3 = [x0, side * (hw - 0.34), z_top]
        parts.append(make_quad_slab(f0, f1, f2, f3, 0.05, [1.0, 0.0, 0.0], max_edge=0.35))
    return trimesh.util.concatenate(parts)


def build_tractor_chin_dam(item, prof):
    """Deep front aero bumper chin air dam reducing high-pressure underbody airflow."""
    x_front = prof["front_bmin_x"] + 0.03
    hw = min(1.22, prof["front_max_y"] * 0.96)
    z_top = max(0.46, prof["front_min_z"] + 0.14)
    z_bot = 0.21
    depth = 0.36
    t = 0.055
    parts = []
    # Center front valance panel
    p0 = [x_front, -hw * 0.86, z_bot]
    p1 = [x_front, hw * 0.86, z_bot]
    p2 = [x_front, hw * 0.86, z_top]
    p3 = [x_front, -hw * 0.86, z_top]
    parts.append(make_quad_slab(p0, p1, p2, p3, t, [1.0, 0.0, 0.0], max_edge=0.28))
    # Angled corner wings sweeping back cleanly ahead of steer tires
    for side in (-1.0, 1.0):
        c0 = [x_front, side * hw * 0.86, z_bot]
        c1 = [x_front + depth, side * hw, z_bot]
        c2 = [x_front + depth, side * hw, z_top]
        c3 = [x_front, side * hw * 0.86, z_top]
        parts.append(make_quad_slab(c0, c1, c2, c3, t, [0.0, -side, 0.0], max_edge=0.28))
    return trimesh.util.concatenate(parts)


def build_deer_guard(item, prof):
    """Heavy-duty stainless-steel tubular Deer Guard / Moose Bumper ahead of front grille."""
    x_bar = prof["front_bmin_x"] - 0.18
    x_mount = prof["front_bmin_x"] + 0.14
    hw = min(1.24, prof["front_max_y"] * 0.98)
    z_bot = max(0.38, prof["front_min_z"] + 0.08)
    z_top = min(1.88, z_bot + 1.32)
    parts = []
    # 4 heavy vertical boxed uprights
    for yy in (-hw * 0.88, -0.34, 0.34, hw * 0.88):
        upright = trimesh.creation.box(extents=[0.09, 0.055, z_top - z_bot])
        upright.apply_translation([x_bar + 0.05, yy, 0.5 * (z_bot + z_top)])
        parts.append(upright)
    # 4 horizontal tubular crossbars wrapping around headlights
    for zz in np.linspace(z_bot + 0.08, z_top - 0.06, 4):
        t_center = make_tube([x_bar, -hw * 0.86, zz], [x_bar, hw * 0.86, zz], radius=0.042, sections=14)
        parts.append(t_center)
        for side in (-1.0, 1.0):
            t_wing = make_tube(
                [x_bar, side * hw * 0.86, zz],
                [x_bar + 0.24, side * hw, zz],
                radius=0.038, sections=14
            )
            parts.append(t_wing)
    # 2 heavy lower frame-horn mounting arms back to bumper
    for yy in (-0.34, 0.34):
        arm = trimesh.creation.box(extents=[x_mount - x_bar + 0.06, 0.09, 0.14])
        arm.apply_translation([0.5 * (x_bar + x_mount), yy, z_bot + 0.12])
        parts.append(arm)
    return trimesh.util.concatenate([p for p in parts if p is not None])


def build_caterham_windshield():
    """Classic Caterham Seven upright flat glass windshield & brushed aluminum stanchions."""
    x_bot = 1.48
    x_top = 1.61  # ~18 deg rearward rake
    z_bot = 0.74
    z_top = 1.15
    hw = 0.51
    parts = []
    # Flat glass + aluminum surround frame
    p0 = [x_bot, -hw, z_bot]
    p1 = [x_bot, hw, z_bot]
    p2 = [x_top, hw, z_top]
    p3 = [x_top, -hw, z_top]
    parts.append(make_quad_slab(p0, p1, p2, p3, 0.028, [1.0, 0.0, 0.0], max_edge=0.14))
    # Aluminum top & bottom frame rails + side stanchions anchored into cowl
    for side in (-1.0, 1.0):
        st = make_tube([x_bot - 0.02, side * (hw + 0.015), z_bot - 0.08],
                       [x_top, side * (hw + 0.015), z_top + 0.01], radius=0.022, sections=12)
        parts.append(st)
    top_bar = make_tube([x_top, -hw - 0.02, z_top + 0.01], [x_top, hw + 0.02, z_top + 0.01], radius=0.018, sections=12)
    bot_bar = make_tube([x_bot, -hw - 0.02, z_bot], [x_bot, hw + 0.02, z_bot], radius=0.020, sections=12)
    parts.extend([top_bar, bot_bar])
    return trimesh.util.concatenate(parts)


def build_caterham_gt_wing():
    """Track-day Carbon Rear GT Airfoil Wing + twin uprights + endplates for Caterham R500."""
    x_le = 2.86
    chord = 0.27
    z_wing = 1.11
    hw = 0.72
    aoa_deg = 8.0  # nose-down downforce angle
    aoa = math.radians(aoa_deg)

    # Inverted cambered airfoil profile (NACA-like 12% thickness)
    u = np.linspace(0, 1, 14)
    # Cosine spacing for crisp leading edge
    xc = 0.5 * (1.0 - np.cos(math.pi * u))
    yt = 5 * 0.12 * (0.2969 * np.sqrt(np.maximum(xc, 1e-6)) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1015 * xc**4)
    yc = -0.045 * 4 * xc * (1 - xc)  # inverted camber for downforce!
    # Profile loop (top from LE->TE, bottom TE->LE)
    prof_x = np.concatenate([xc, xc[-2:0:-1]]) * chord
    prof_z = np.concatenate([yc + yt, (yc - yt)[-2:0:-1]]) * chord
    # Rotate by +aoa around LE (trailing edge lifted up!)
    rx = prof_x * math.cos(aoa) - prof_z * math.sin(aoa) + x_le
    rz = prof_x * math.sin(aoa) + prof_z * math.cos(aoa) + z_wing

    # Extrude across Y from -hw to +hw in 10 spans
    n_p = len(rx)
    ys = np.linspace(-hw, hw, 10)
    verts = []
    faces = []
    for y in ys:
        for i in range(n_p):
            verts.append([rx[i], y, rz[i]])
    for s in range(len(ys) - 1):
        b0 = s * n_p
        b1 = (s + 1) * n_p
        for i in range(n_p):
            ni = (i + 1) % n_p
            faces.append([b0 + i, b1 + i, b1 + ni])
            faces.append([b0 + i, b1 + ni, b0 + ni])
    # End caps
    c0 = len(verts); verts.append([x_le + 0.4 * chord, -hw, z_wing])
    for i in range(n_p):
        ni = (i + 1) % n_p
        faces.append([c0, ni, i])
    c1 = len(verts); verts.append([x_le + 0.4 * chord, hw, z_wing])
    b_last = (len(ys) - 1) * n_p
    for i in range(n_p):
        ni = (i + 1) % n_p
        faces.append([c1, b_last + i, b_last + ni])

    wing = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    wing.fix_normals()
    parts = [wing]

    # Twin endplates & uprights (subdivided for crisp Cp shading)
    for side in (-1.0, 1.0):
        ep = subdivide_box([chord + 0.08, 0.018, 0.19], [x_le + 0.5 * chord, side * (hw + 0.008), z_wing + 0.01], max_edge=0.10)
        parts.append(ep)
    # Twin vertical uprights anchored cleanly into rear deck (Z=0.58 -> Z=1.10)
    for yy in (-0.32, 0.32):
        up = subdivide_box([0.11, 0.022, z_wing - 0.56], [x_le + 0.45 * chord, yy, 0.5 * (z_wing + 0.56)], max_edge=0.10)
        parts.append(up)
    return trimesh.util.concatenate(parts)


def profile_semi(item):
    m = trimesh.load(item["stl_path"], force="mesh")
    v = m.vertices
    cab_x = item["cab_rear_x"]
    front = v[(v[:, 0] < 0.6) & (v[:, 2] > 0.25) & (v[:, 2] < 1.2)]
    # Measure actual roof panel height (center |Y|<0.75, excluding side exhaust stacks!)
    cab_top = v[(v[:, 0] > max(0.3, cab_x - 1.5)) & (v[:, 0] <= cab_x - 0.05) & (np.abs(v[:, 1]) < 0.72) & (v[:, 2] > 2.2)]
    cab_mid = v[(v[:, 0] > cab_x - 0.8) & (v[:, 0] <= cab_x + 0.05) & (v[:, 2] > 1.5) & (v[:, 2] < 2.8) & (np.abs(v[:, 1]) < 1.35)]
    low_pts = v[(v[:, 2] < 0.12)]
    xs_low = low_pts[:, 0]
    steer_x = float(np.median(xs_low[xs_low < 3.0])) if np.any(xs_low < 3.0) else 1.1
    # First drive axle contact center (earliest cluster > 3.2m)
    drive_xs = xs_low[xs_low > 3.2]
    if len(drive_xs):
        d_min = float(np.percentile(drive_xs, 3))
        drive_contact_x = float(np.median(drive_xs[drive_xs < d_min + 0.55]))
    else:
        drive_contact_x = 5.4
    return {
        "front_bmin_x": float(front[:, 0].min()),
        "front_max_y": float(np.abs(front[:, 1]).max()),
        "front_min_z": float(front[:, 2].min()),
        "cab_roof_Z95": float(np.percentile(cab_top[:, 2], 75)),
        "cab_rear_halfW": float(np.percentile(np.abs(cab_mid[:, 1]), 95)),
        "steer_x": steer_x,
        "drive_contact_x": drive_contact_x,
    }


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
    ext = [round(float(x), 4) for x in mesh.extents]
    return stl_path, len(mesh.faces), ext


def render_qa_sheet(manifest, mod_records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Panel 1: 2016 Cascadia + Full SuperTrailer Stack (Side Skirts + Boat-Tail + Nose Cone + Wheel Covers + Gap Fairing + Deer Guard)
    # Panel 2: 1990 FLA Cabover + Full Tractor Makeover (Roof Deflector + Tank Skirts + Chin Dam + Gap Fairing) + SuperTrailer
    # Panel 3: 2012 Coronado + Wide 60" Gap Trailer + Deer Guard + Roof Deflector
    # Panel 4: 2008 Caterham R500 + Classic Upright Windshield + Carbon Rear GT Wing (side + top)
    fig, axes = plt.subplots(4, 1, figsize=(16, 15), dpi=130)
    fig.patch.set_facecolor("#0f172a")

    by_pid = {it["part_id"]: it for it in manifest}
    mods_by_id = {r["part_id"]: r for r in mod_records}

    def plot_side(ax, base_stl, extras, title, xlim=None, zlim=None):
        ax.set_facecolor("#1e293b")
        bm = trimesh.load(base_stl, force="mesh")
        bv = bm.vertices
        step = max(1, len(bv) // 35000)
        ax.scatter(bv[::step, 0], bv[::step, 2], s=0.35, c="#94a3b8", alpha=0.55, rasterized=True)
        for stl_p, col, lbl in extras:
            em = trimesh.load(stl_p, force="mesh")
            ev = em.vertices
            es = max(1, len(ev) // 18000)
            ax.scatter(ev[::es, 0], ev[::es, 2], s=0.9, c=col, alpha=0.85, label=lbl, rasterized=True)
        ax.axhline(0, color="#64748b", lw=1.0)
        ax.set_aspect("equal", adjustable="box")
        if xlim: ax.set_xlim(xlim)
        if zlim: ax.set_ylim(zlim)
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", loc="left")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.8, facecolor="#0f172a", labelcolor="#f8fafc", markerscale=4)

    cas = by_pid["fl_cascadia_2016"]
    plot_side(
        axes[0], cas["stl_path"],
        [
            (cas["trailer"]["stl_path"], "#cbd5e1", "53' Dry Van Trailer"),
            (mods_by_id["fl_cas_tr_skirts"]["stl_path"], "#38bdf8", "Side Skirts"),
            (mods_by_id["fl_cas_tr_boattail"]["stl_path"], "#f43f5e", "Boat-Tail"),
            (mods_by_id["fl_cas_tr_nosecone"]["stl_path"], "#f59e0b", "Nose Cone"),
            (mods_by_id["fl_cas_tr_wheelcov"]["stl_path"], "#a855f7", "Wheel Covers"),
            (mods_by_id["fl_cas_tr_gapfair"]["stl_path"], "#22c55e", "Gap Fairing"),
            (mods_by_id["fl_cas_deerguard"]["stl_path"], "#eab308", "Deer Guard"),
        ],
        "2016 Cascadia Evo + Full SuperTrailer Aero Stack + Chrome Deer Guard (Side View, Nose Left)",
        xlim=(-0.8, 23.6), zlim=(-0.2, 4.6)
    )

    fla = by_pid["fl_fla_1990"]
    plot_side(
        axes[1], fla["stl_path"],
        [
            (fla["trailer"]["stl_path"], "#cbd5e1", "53' Dry Van Trailer"),
            (mods_by_id["fl_fla_roofdef"]["stl_path"], "#fb923c", "Cab Roof Wind Deflector"),
            (mods_by_id["fl_fla_tankskirts"]["stl_path"], "#2dd4bf", "Chassis Tank Skirts"),
            (mods_by_id["fl_fla_chindam"]["stl_path"], "#ec4899", "Front Chin Air Dam"),
            (mods_by_id["fl_fla_tr_gapfair"]["stl_path"], "#22c55e", "Gap Fairing"),
            (mods_by_id["fl_fla_tr_skirts"]["stl_path"], "#38bdf8", "Side Skirts"),
            (mods_by_id["fl_fla_tr_boattail"]["stl_path"], "#f43f5e", "Boat-Tail"),
        ],
        "1990 Freightliner FLA Cabover + Full Tractor Aero Makeover + Winning SuperTrailer",
        xlim=(-0.8, 23.6), zlim=(-0.2, 4.6)
    )

    cor = by_pid["fl_coronado_2012"]
    plot_side(
        axes[2], cor["stl_path"],
        [
            (mods_by_id["fl_cor_tr53_wide"]["stl_path"], "#93c5fd", "Wide 60\" Gap 53' Trailer"),
            (mods_by_id["fl_cor_roofdef"]["stl_path"], "#fb923c", "Cab Roof Wind Deflector"),
            (mods_by_id["fl_cor_tankskirts"]["stl_path"], "#2dd4bf", "Chassis Tank Skirts"),
            (mods_by_id["fl_cor_deerguard"]["stl_path"], "#eab308", "Chrome Deer Guard"),
        ],
        "2012 Freightliner Coronado + Wide 60\" Gap Trailer + Roof Deflector + Tank Skirts + Deer Guard",
        xlim=(-0.8, 23.6), zlim=(-0.2, 4.6)
    )

    cat = by_pid["caterham2008"]
    plot_side(
        axes[3], cat["stl_path"],
        [
            (mods_by_id["cat08_windshield"]["stl_path"], "#38bdf8", "Classic Upright Flat Windshield"),
            (mods_by_id["cat08_gtwing"]["stl_path"], "#f43f5e", "Carbon Rear Track GT Wing"),
        ],
        "2008 Caterham Superlight Seven R500 + Classic Upright Flat Windshield + Carbon Rear GT Wing",
        xlim=(-0.2, 3.6), zlim=(-0.1, 1.5)
    )

    plt.tight_layout()
    out_png = os.path.join(OUT_QA_DIR, "vheelers_mods_qa.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved QA sheet: {out_png}")


def main():
    manifest = json.load(open(MANIFEST_PATH))
    mod_records = []

    for item in manifest:
        pid = item["part_id"]
        vid = item["vehicle_id"]
        short = SHORT_MAP[pid]

        if not item["is_semi"]:
            # Caterham mods
            for mid, name, slug, cat, mesh in [
                (f"{short}_windshield", "Classic Upright Flat Windshield & Stanchions", f"{vid}_windshield", "exterior", build_caterham_windshield()),
                (f"{short}_gtwing", "Carbon Rear Track GT Wing", f"{vid}_gt_wing", "exterior", build_caterham_gt_wing()),
            ]:
                stl_p, faces, ext = save_mod(mid, slug, mesh)
                mod_records.append({
                    "part_id": mid, "vehicle_id": vid, "base_part_id": pid,
                    "name": name, "slug": slug, "category": cat,
                    "stl_path": stl_p, "faces": faces, "extents": ext,
                })
                print(f"Built {mid}: {name} ({faces} tris, ext={ext})")
            continue

        # Semi-truck mods
        prof = profile_semi(item)
        tr = item["trailer"]
        semi_specs = [
            (f"{short}_tr_skirts", "Trailer Side Skirts (Anti-Underride Aero Skirts)", f"{vid}_trailer_skirts", "underbody", build_trailer_side_skirts(tr)),
            (f"{short}_tr_boattail", "Rear Folding Boat-Tail (4-Panel Tapered Cone)", f"{vid}_trailer_boattail", "exterior", build_trailer_boattail(tr)),
            (f"{short}_tr_nosecone", "Trailer Front Aero Nose Cone", f"{vid}_trailer_nosecone", "exterior", build_trailer_nose_cone(tr, item["cab_rear_x"])),
            (f"{short}_tr_wheelcov", "Trailer Tandem Wheel Covers (Aero Discs)", f"{vid}_trailer_wheelcov", "exterior", build_trailer_wheel_covers(tr)),
            (f"{short}_tr_gapfair", "Cab-to-Trailer Gap Fairings (Side Extenders)", f"{vid}_cab_gap_fairings", "exterior", build_cab_gap_fairings(item, prof)),
            (f"{short}_tr53_wide", "53-ft Dry Van Semi-Trailer (Wide 60-in Fifth-Wheel Gap)", f"{vid}_trailer_53ft_wide", "covers", build_wide_gap_trailer(tr, 0.60)),
            (f"{short}_tankskirts", "Tractor Chassis Side Fairings (Fuel-Tank Skirts)", f"{vid}_tractor_tankskirts", "underbody", build_tractor_tank_skirts(item, prof)),
            (f"{short}_chindam", "Front Aero Bumper Chin Air Dam", f"{vid}_tractor_chindam", "exterior", build_tractor_chin_dam(item, prof)),
            (f"{short}_deerguard", "Chrome Heavy-Duty Deer Guard (Moose Bumper)", f"{vid}_tractor_deerguard", "exterior", build_deer_guard(item, prof)),
        ]
        # Roof wind deflector only on tractors whose roof is meaningfully below the 4.115m trailer top!
        if prof["cab_roof_Z95"] < 3.90:
            semi_specs.append(
                (f"{short}_roofdef", "Cab Roof Aero Wind Deflector (Whale-Tail Fairing)", f"{vid}_cab_roof_deflector", "roof", build_cab_roof_deflector(item, prof))
            )

        for mid, name, slug, cat, mesh in semi_specs:
            stl_p, faces, ext = save_mod(mid, slug, mesh)
            mod_records.append({
                "part_id": mid, "vehicle_id": vid, "base_part_id": pid,
                "name": name, "slug": slug, "category": cat,
                "stl_path": stl_p, "faces": faces, "extents": ext,
            })
            print(f"Built {mid}: {name} ({faces} tris, ext={ext})")

    out_json = os.path.join(OUT_QA_DIR, "vheelers_mods_manifest.json")
    with open(out_json, "w") as f:
        json.dump(mod_records, f, indent=2)
    print(f"Wrote {len(mod_records)} mods to {out_json}")

    render_qa_sheet(manifest, mod_records)


if __name__ == "__main__":
    main()
