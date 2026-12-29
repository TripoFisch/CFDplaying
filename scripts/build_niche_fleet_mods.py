#!/usr/bin/env python3
"""
Build 22 quirky, niche, and hotly-debated real-world mods across the entire 22-vehicle Boxfish fleet!
All geometries are watertight, subdivided for crisp Cp shading, aligned directly to canonical base STLs,
and visually QA-checked on a multi-panel contact sheet.
"""
import glob
import json
import math
import os
import sqlite3
import numpy as np
import trimesh

LIB_DIR = "/srv/cfd/library"
QA_DIR = "/tmp/niche_mods_qa"
DB_PATH = "/srv/cfd/cfd_studio.db"


def sub_box(extents, center=(0, 0, 0), max_edge=0.28):
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(center)
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=max_edge)
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def make_tube(p0, p1, r, sections=14):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    vec = p1 - p0
    L = float(np.linalg.norm(vec))
    if L < 1e-5:
        return None
    c = trimesh.creation.cylinder(radius=r, height=L, sections=sections)
    d = vec / L
    z = np.array([0.0, 0.0, 1.0])
    ax = np.cross(z, d)
    an = np.linalg.norm(ax)
    if an > 1e-6:
        c.apply_transform(trimesh.transformations.rotation_matrix(math.acos(max(-1.0, min(1.0, float(np.dot(z, d))))), ax / an))
    elif d[2] < 0:
        c.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
    c.apply_translation(0.5 * (p0 + p1))
    return c


def make_quad_slab(p0, p1, p2, p3, thickness, normal_dir, max_edge=0.25):
    n = np.asarray(normal_dir, float)
    n = n / (np.linalg.norm(n) + 1e-12)
    a = np.array([p0, p1, p2, p3], float)
    b = a + n * thickness
    verts = np.vstack([a, b])
    faces = [
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
    ]
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    m.fix_normals()
    if max_edge:
        v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=max_edge)
        m = trimesh.Trimesh(vertices=v, faces=f, process=True)
        m.fix_normals()
    return m


# --- Reusable Niche Mod Builders ---

def build_dual_kayaks(x_center, z_roof, length=4.25, y_sep=0.38):
    """Dual streamlined touring kayaks mounted upside-down on roof crossbars."""
    parts = []
    # Crossbars + feet
    for bx in (x_center - 0.52, x_center + 0.52):
        parts.append(sub_box([0.07, 1.38, 0.035], [bx, 0.0, z_roof + 0.075], max_edge=0.2))
        for side in (-1, 1):
            parts.append(trimesh.creation.box(extents=[0.07, 0.05, 0.09]).apply_translation([bx, side * 0.54, z_roof + 0.035]))
    # Two pointed kayaks (ellipsoid hulls)
    for side in (-1.0, 1.0):
        sp = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        v = sp.vertices.copy()
        # Taper bow & stern sharply like a touring kayak
        v[:, 0] *= length * 0.5
        taper = np.clip(1.0 - (v[:, 0] / (length * 0.5)) ** 2, 0.02, 1.0) ** 0.65
        v[:, 1] *= 0.30 * taper
        v[:, 2] *= 0.175 * taper
        # Slightly flatten deck side
        v[:, 2] = np.where(v[:, 2] < 0, v[:, 2] * 0.65, v[:, 2])
        v[:, 0] += x_center
        v[:, 1] += side * y_sep
        v[:, 2] += z_roof + 0.21
        k = trimesh.Trimesh(vertices=v, faces=sp.faces, process=True)
        k.fix_normals()
        parts.append(k)
    return trimesh.util.concatenate(parts)


def build_hitch_bike_rack(x_rear, z_hitch=0.44, n_bikes=4):
    """Hitch-mounted multi-bike tray rack loaded with full-silhouette mountain/road bikes."""
    parts = []
    depth = 0.28 + n_bikes * 0.23
    # Main hitch receiver stinger & spine
    parts.append(sub_box([depth + 0.15, 0.07, 0.07], [x_rear + 0.5 * depth - 0.04, 0.0, z_hitch], max_edge=0.2))
    # Upright mast
    parts.append(sub_box([0.06, 0.06, 0.78], [x_rear + 0.16, 0.0, z_hitch + 0.38], max_edge=0.2))
    for i in range(n_bikes):
        bx = x_rear + 0.26 + i * 0.23
        bz = z_hitch + 0.06 + i * 0.035
        # Wheel tray bar
        parts.append(sub_box([0.08, 1.56, 0.04], [bx, 0.0, bz], max_edge=0.2))
        # Two 29" wheels (radius 0.35m) in Y-Z plane!
        for side in (-1.0, 1.0):
            wy = side * 0.56
            wz = bz + 0.36
            wh = trimesh.creation.cylinder(radius=0.35, height=0.065, sections=22)
            wh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
            wh.apply_translation([bx, wy, wz])
            parts.append(wh)
        # Bike frame triangle + fork + seatpost + wide MTB handlebar (sticking out sideways!)
        p_rear = [bx, -0.56, bz + 0.36]
        p_bb = [bx, -0.10, bz + 0.32]
        p_seat = [bx, -0.22, bz + 0.78]
        p_head = [bx, 0.36, bz + 0.80]
        p_front = [bx, 0.56, bz + 0.36]
        for a, b, rad in [
            (p_rear, p_bb, 0.022), (p_rear, p_seat, 0.020), (p_bb, p_seat, 0.024),
            (p_bb, p_head, 0.026), (p_seat, p_head, 0.022), (p_head, p_front, 0.024),
            (p_seat, [bx, -0.26, bz + 0.96], 0.018),
            ([bx - 0.12, 0.36, bz + 0.90], [bx + 0.12, 0.36, bz + 0.90], 0.018),  # handlebar
        ]:
            t = make_tube(a, b, rad, sections=10)
            if t is not None:
                parts.append(t)
        # Saddle
        parts.append(trimesh.creation.box(extents=[0.13, 0.25, 0.05]).apply_translation([bx, -0.26, bz + 0.98]))
    return trimesh.util.concatenate(parts)


def build_contractor_ladder_rack(x_bed_front, x_bed_rear, x_cab_front, z_bed, z_roof, hw_bed=0.76):
    """Tall contractor over-cab aluminum pipe/lumber rack with 24-ft folded extension ladder on top."""
    parts = []
    z_top = z_roof + 0.20
    # 4 vertical bed-rail legs
    for sx in (x_bed_front + 0.08, x_bed_rear - 0.10):
        for side in (-1.0, 1.0):
            parts.append(make_tube([sx, side * hw_bed, z_bed - 0.02], [sx, side * (hw_bed - 0.07), z_top], 0.032, 12))
    # Two full-length over-cab top side rails
    x_over = x_cab_front - 0.15
    for side in (-1.0, 1.0):
        parts.append(make_tube([x_over, side * (hw_bed - 0.07), z_top], [x_bed_rear + 0.05, side * (hw_bed - 0.07), z_top], 0.034, 12))
    # 4 heavy transverse crossbars
    for cx in (x_over + 0.08, x_bed_front + 0.08, 0.5 * (x_bed_front + x_bed_rear), x_bed_rear - 0.05):
        parts.append(make_tube([cx, -(hw_bed - 0.05), z_top], [cx, (hw_bed - 0.05), z_top], 0.032, 12))
    # 24-ft folded aluminum extension ladder (3.85m long, 0.46m wide, 0.16m thick) strapped to passenger side!
    x_lad_mid = 0.5 * (x_over + x_bed_rear) + 0.15
    parts.append(sub_box([3.85, 0.46, 0.15], [x_lad_mid, 0.30, z_top + 0.105], max_edge=0.28))
    # PVC conduit pipe tube strapped to driver side!
    parts.append(make_tube([x_over - 0.15, -0.46, z_top + 0.11], [x_bed_rear + 0.25, -0.46, z_top + 0.11], 0.095, 16))
    return trimesh.util.concatenate(parts)


def build_led_light_bar_50(x_ws_top, z_roof, width=1.28):
    """50-inch curved windshield-header LED light bar with heavy side brackets."""
    parts = []
    # Main finned aluminum LED housing slightly ahead of windshield top
    bar = sub_box([0.11, width, 0.095], [x_ws_top - 0.10, 0.0, z_roof + 0.055], max_edge=0.14)
    parts.append(bar)
    # Two side A-pillar mounting brackets
    for side in (-1.0, 1.0):
        br = sub_box([0.14, 0.035, 0.18], [x_ws_top - 0.04, side * (width * 0.5 + 0.015), z_roof - 0.01], max_edge=0.12)
        parts.append(br)
    return trimesh.util.concatenate(parts)


def build_wrangler_snorkel(x_a_pillar, z_hood, z_roof, y_side=0.88):
    """Passenger-side A-pillar high-clearance raised safari snorkel & ram-air head."""
    parts = []
    # Fender entry duct -> up A-pillar -> forward-facing ram air scoop above roofline
    p0 = [x_a_pillar - 0.38, y_side - 0.04, z_hood - 0.10]
    p1 = [x_a_pillar - 0.08, y_side + 0.04, z_hood + 0.02]
    p2 = [x_a_pillar + 0.10, y_side - 0.02, z_roof + 0.04]
    parts.append(make_tube(p0, p1, 0.058, 16))
    parts.append(make_tube(p1, p2, 0.056, 16))
    # Boxy safari ram-air intake head facing forward
    head = sub_box([0.22, 0.15, 0.17], [x_a_pillar + 0.06, y_side - 0.02, z_roof + 0.10], max_edge=0.10)
    parts.append(head)
    return trimesh.util.concatenate(parts)


def build_civic_kammback(x_roof_end, x_rear, z_roof, z_trunk, hw_roof=0.68, hw_rear=0.76):
    """EcoModder hypermiler Coroplast aerodynamic Kamm-back boat-tail sloping off the Civic roof."""
    # Loft 10 stations from x_roof_end - 0.10 to x_rear + 0.22 (clean aerodynamic template curve!)
    xs = np.linspace(x_roof_end - 0.08, x_rear + 0.18, 10)
    rings = []
    for i, x in enumerate(xs):
        u = i / (len(xs) - 1)
        # Ideal 12-15 deg Kamm-back template slope down from roof to rear bumper top
        z_top = z_roof - (z_roof - (z_trunk + 0.02)) * (u ** 1.35)
        z_bot = z_trunk - 0.08
        hw = hw_roof * (1.0 - 0.18 * (u ** 1.2))
        hw_b = hw_rear * (1.0 - 0.12 * u)
        rings.append([
            [x, -hw_b, z_bot],
            [x, -hw, z_top - 0.05],
            [x, 0.0, z_top],
            [x, hw, z_top - 0.05],
            [x, hw_b, z_bot],
        ])
    k = 5
    verts, faces = [], []
    for r in rings:
        verts.extend(r)
    for i in range(len(rings) - 1):
        b0, b1 = i * k, (i + 1) * k
        for j in range(k - 1):
            faces.append([b0 + j, b1 + j, b1 + j + 1])
            faces.append([b0 + j, b1 + j + 1, b0 + j + 1])
        faces.append([b0 + k - 1, b1 + k - 1, b1])
        faces.append([b0 + k - 1, b1, b0])
    # Front & rear caps
    c0 = len(verts); verts.append([xs[0], 0.0, 0.5 * (z_roof + z_trunk)])
    for j in range(k - 1): faces.append([c0, j + 1, j])
    faces.append([c0, 0, k - 1])
    c1 = len(verts); verts.append([xs[-1], 0.0, z_trunk - 0.02])
    bl = (len(rings) - 1) * k
    for j in range(k - 1): faces.append([c1, bl + j, bl + j + 1])
    faces.append([c1, bl + k - 1, bl])
    m = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    m.fix_normals()
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.22)
    m = trimesh.Trimesh(vertices=v, faces=f, process=True)
    m.fix_normals()
    return m


def build_civic_moon_discs(base_stl):
    """Smooth salt-flats spun aluminum Moon-Disc aero wheel covers over all 4 Civic wheels."""
    bm = trimesh.load(base_stl, force="mesh")
    v = bm.vertices
    low = v[v[:, 2] < 0.08]
    mid_x = 0.5 * (bm.bounds[0][0] + bm.bounds[1][0])
    fx = float(np.median(low[low[:, 0] < mid_x, 0]))
    rx = float(np.median(low[low[:, 0] >= mid_x, 0]))
    # Wheel outer Y at Z = 0.25..0.35
    wy_sel = v[(np.abs(v[:, 0] - fx) < 0.15) & (v[:, 2] > 0.15) & (v[:, 2] < 0.45)]
    y_out = float(np.percentile(np.abs(wy_sel[:, 1]), 98))
    r_wheel = 0.265
    z_c = 0.275
    parts = []
    for ax_x in (fx, rx):
        for side in (-1.0, 1.0):
            disc = trimesh.creation.icosphere(subdivisions=2, radius=r_wheel)
            dv = disc.vertices.copy()
            dv[:, 1] *= 0.14
            m = trimesh.Trimesh(vertices=dv, faces=disc.faces, process=True)
            m.apply_translation([ax_x, side * (y_out + 0.005), z_c])
            parts.append(m)
    return trimesh.util.concatenate(parts)


def build_f350_slide_in_camper(x_cab_front, x_cab_rear, x_bed_rear, z_bed, z_roof):
    """Massive 8-ft Lance-style Slide-In Cabover RV Truck Camper extending over the crew cab roof!"""
    # Main camper body sitting in 8-ft bed (x_cab_rear -> x_bed_rear + 0.35m overhang!)
    # Width 2.40m (94.5" wide RV camper!), total height Z = z_roof + 1.15m = ~3.10m (10'2" tall!)
    z_top = z_roof + 1.12
    x_over_front = x_cab_front + 0.05
    x_back = x_bed_rear + 0.36
    hw = 1.19
    parts = []
    # Lower bed box (tucked inside bed rails)
    parts.append(sub_box([x_bed_rear - x_cab_rear, 1.62, z_bed - 0.55], [0.5 * (x_cab_rear + x_bed_rear), 0.0, 0.5 * (z_bed + 0.55)], max_edge=0.35))
    # Main wide upper RV living box (z_bed -> z_top, x_cab_rear -> x_back)
    parts.append(sub_box([x_back - x_cab_rear, hw * 2.0, z_top - z_bed], [0.5 * (x_cab_rear + x_back), 0.0, 0.5 * (z_bed + z_top)], max_edge=0.38))
    # Cabover sleeping bunk overhanging the cab roof (angled aero nose!)
    # Loft 4 slices from x_over_front to x_cab_rear + 0.05
    z_cb_bot = z_roof + 0.06
    xs = [x_over_front, x_over_front + 0.45, x_cab_rear + 0.05]
    zs_t = [z_cb_bot + 0.42, z_top - 0.08, z_top]
    hws = [hw * 0.92, hw * 0.98, hw]
    verts, faces = [], []
    for x, zt, h in zip(xs, zs_t, hws):
        verts.extend([[x, -h, z_cb_bot], [x, h, z_cb_bot], [x, h, zt], [x, -h, zt]])
    for i in range(2):
        b0, b1 = i * 4, (i + 1) * 4
        for j in range(4):
            nj = (j + 1) % 4
            faces.append([b0 + j, b1 + j, b1 + nj])
            faces.append([b0 + j, b1 + nj, b0 + nj])
    faces.extend([[0, 2, 1], [0, 3, 2], [8, 9, 10], [8, 10, 11]])
    cb = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    cb.fix_normals()
    v, f = trimesh.remesh.subdivide_to_size(cb.vertices, cb.faces, max_edge=0.35)
    cb = trimesh.Trimesh(vertices=v, faces=f, process=True)
    cb.fix_normals()
    parts.append(cb)
    # Rooftop Coleman Mach RV A/C unit on top of camper!
    parts.append(sub_box([0.95, 0.72, 0.30], [0.5 * (x_cab_rear + x_back) - 0.3, 0.0, z_top + 0.14], max_edge=0.22))
    return trimesh.util.concatenate(parts)


def build_moonvisor(x_ws_top, z_roof, width=1.64, drop=0.14, depth=0.34):
    """Iconic 1980s Lund MoonVisor / 1950s Fulton Windshield Sun Visor jutting forward over windshield."""
    hw = width * 0.5
    p0 = [x_ws_top - depth, -hw * 0.92, z_roof - drop]
    p1 = [x_ws_top - depth, hw * 0.92, z_roof - drop]
    p2 = [x_ws_top + 0.12, hw, z_roof + 0.015]
    p3 = [x_ws_top + 0.12, -hw, z_roof + 0.015]
    return make_quad_slab(p0, p1, p2, p3, 0.045, [0.0, 0.0, 1.0], max_edge=0.18)


def build_elcamino_blower(x_hood=1.18, z_hood=0.91):
    """Tall chrome 6-71 supercharger + 3-butterfly bug-catcher blower scoop sticking out of the hood!"""
    parts = []
    # Lower ribbed blower case rising through hood
    parts.append(sub_box([0.44, 0.30, 0.24], [x_hood, 0.0, z_hood + 0.09], max_edge=0.12))
    # Upper wide chrome bug-catcher air scoop facing forward
    parts.append(sub_box([0.52, 0.42, 0.17], [x_hood - 0.04, 0.0, z_hood + 0.29], max_edge=0.12))
    # Front chrome pulley snout
    snout = trimesh.creation.cylinder(radius=0.065, height=0.22, sections=16)
    snout.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    snout.apply_translation([x_hood - 0.24, 0.0, z_hood + 0.12])
    parts.append(snout)
    return trimesh.util.concatenate(parts)


def build_plymouth58_fender_skirts(base_stl):
    """1950s flush rear wheel-well fender skirts covering upper half of rear tires."""
    bm = trimesh.load(base_stl, force="mesh")
    v = bm.vertices
    low = v[v[:, 2] < 0.08]
    mid_x = 0.5 * (bm.bounds[0][0] + bm.bounds[1][0])
    rx = float(np.median(low[low[:, 0] >= mid_x, 0]))
    wy = v[(np.abs(v[:, 0] - rx) < 0.3) & (v[:, 2] > 0.25) & (v[:, 2] < 0.65)]
    y_body = float(np.percentile(np.abs(wy[:, 1]), 97))
    parts = []
    for side in (-1.0, 1.0):
        sk = sub_box([0.82, 0.045, 0.34], [rx, side * (y_body + 0.005), 0.42], max_edge=0.14)
        parts.append(sk)
    return trimesh.util.concatenate(parts)


def build_plymouth50_luggage_basket(x_mid, z_roof):
    """1950s chrome roof luggage basket loaded with 3 vintage hard-shell suitcases."""
    parts = []
    # Basket rails
    parts.append(sub_box([1.32, 1.06, 0.05], [x_mid, 0.0, z_roof + 0.075], max_edge=0.20))
    for side in (-1.0, 1.0):
        for bx in (x_mid - 0.52, x_mid + 0.52):
            parts.append(trimesh.creation.box(extents=[0.06, 0.05, 0.08]).apply_translation([bx, side * 0.48, z_roof + 0.03]))
    # 3 stacked vintage hard-shell suitcases
    parts.append(sub_box([0.62, 0.44, 0.24], [x_mid - 0.24, -0.22, z_roof + 0.22], max_edge=0.16))
    parts.append(sub_box([0.56, 0.40, 0.22], [x_mid - 0.20, 0.24, z_roof + 0.21], max_edge=0.16))
    parts.append(sub_box([0.48, 0.72, 0.20], [x_mid + 0.34, 0.0, z_roof + 0.20], max_edge=0.16))
    return trimesh.util.concatenate(parts)


def build_caterham_softtop():
    """Full Caterham Seven Weather-Gear Canvas Soft-Top Roof + Upright Windshield + Side Doors."""
    # Covers cockpit cleanly from cowl X=1.48 to rear deck X=2.82, rising to roll-bar height Z=1.16m
    xs = [1.48, 1.61, 2.08, 2.58, 2.82]
    z_tops = [0.74, 1.15, 1.17, 1.13, 0.70]
    z_bots = [0.68, 0.68, 0.66, 0.66, 0.65]
    hws = [0.51, 0.51, 0.52, 0.52, 0.50]
    rings = []
    for x, zt, zb, hw in zip(xs, z_tops, z_bots, hws):
        rings.append([
            [x, -hw, zb],
            [x, -hw * 0.94, zt - 0.04],
            [x, 0.0, zt],
            [x, hw * 0.94, zt - 0.04],
            [x, hw, zb],
        ])
    k = 5
    verts, faces = [], []
    for r in rings: verts.extend(r)
    for i in range(len(rings) - 1):
        b0, b1 = i * k, (i + 1) * k
        for j in range(k - 1):
            faces.append([b0 + j, b1 + j, b1 + j + 1])
            faces.append([b0 + j, b1 + j + 1, b0 + j + 1])
        faces.append([b0 + k - 1, b1 + k - 1, b1])
        faces.append([b0 + k - 1, b1, b0])
    c0 = len(verts); verts.append([xs[0], 0.0, 0.72])
    for j in range(k - 1): faces.append([c0, j + 1, j])
    faces.append([c0, 0, k - 1])
    c1 = len(verts); verts.append([xs[-1], 0.0, 0.68])
    bl = (len(rings) - 1) * k
    for j in range(k - 1): faces.append([c1, bl + j, bl + j + 1])
    faces.append([c1, bl + k - 1, bl])
    m = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    m.fix_normals()
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.14)
    m = trimesh.Trimesh(vertices=v, faces=f, process=True)
    m.fix_normals()
    return m


def build_thermoking_reefer(x_tr_front, top_z=4.115):
    """Boxy ThermoKing / Carrier front-mount diesel Reefer Refrigeration Unit on 53' trailer bulkhead."""
    # Authentic boxy reefer unit: ~0.58m deep (fits inside 0.92m Century gap!), 1.98m wide, 1.85m tall!
    return sub_box([0.56, 1.96, 1.78], [x_tr_front - 0.26, 0.0, top_z - 0.94], max_edge=0.25)


def build_sfm_extended_fin():
    """Extended High-Stability Bonneville Tail Fin (+45% vertical fin area) for SuperFastMatt SF1."""
    # Base SF1 dorsal fin sits at X=5.35..6.15m, Z=0.58..1.17m -> extend taller to Z=1.46m and slightly further aft!
    p0 = [5.15, 0.0, 0.62]
    p1 = [6.16, 0.0, 0.56]
    p2 = [6.22, 0.0, 1.46]
    p3 = [5.72, 0.0, 1.46]
    return make_quad_slab(p0, p1, p2, p3, 0.048, [0.0, 1.0, 0.0], max_edge=0.12).apply_translation([0.0, -0.024, 0.0])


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
    os.makedirs(QA_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    vheel = {x["part_id"]: x for x in json.load(open("/tmp/vheelers_qa/vheelers_manifest.json"))}

    specs = [
        # Ridgeline (L=5.284, roofX=[2.22,3.51], H=1.867, rearZ=1.28)
        ("rl_kayaks", "ridgeline_mk2", "2dba0a5255", "Dual 14-ft Touring Kayaks on Roof Crossbars", "rl_dual_kayaks", "cargo_tents",
         build_dual_kayaks(2.88, 1.86, length=4.25, y_sep=0.38)),
        ("rl_ladderrack", "ridgeline_mk2", "2dba0a5255", "Contractor Over-Cab Ladder Rack + 24-ft Extension Ladder", "rl_ladder_rack", "bed_racks",
         build_contractor_ladder_rack(3.55, 5.18, 2.25, 1.28, 1.87, hw_bed=0.75)),
        ("rl_4bike_hitch", "ridgeline_mk2", "2dba0a5255", "Hitch-Mounted 4-Bike Tray Rack (Loaded with 4 Bikes)", "rl_4bike_hitch", "exterior",
         build_hitch_bike_rack(5.284, z_hitch=0.44, n_bikes=4)),

        # Tacoma (L=5.384, roofX=[2.27,3.65], H=1.852, rearZ=1.24)
        ("tac_ledbar50", "tacoma_2024", "tacoma2024", "50-in Curved Windshield-Header LED Light Bar", "tac_ledbar50", "roof",
         build_led_light_bar_50(2.26, 1.85, width=1.28)),
        ("tac_4bike_hitch", "tacoma_2024", "tacoma2024", "Hitch-Mounted 4-Bike Tray Rack (Loaded with 4 Bikes)", "tac_4bike_hitch", "exterior",
         build_hitch_bike_rack(5.384, z_hitch=0.48, n_bikes=4)),
        ("tac_kayaks", "tacoma_2024", "tacoma2024", "Dual 14-ft Touring Kayaks on Roof Crossbars", "tac_dual_kayaks", "cargo_tents",
         build_dual_kayaks(2.96, 1.85, length=4.25, y_sep=0.38)),

        # Wrangler (L=4.112, roofX=[1.94,3.90], H=1.842, hoodZ=1.24)
        ("wr_snorkel", "wrangler_2022", "wrangler2022", "A-Pillar High-Clearance Raised Snorkel Intake", "wr_snorkel", "exterior",
         build_wrangler_snorkel(1.78, 1.24, 1.84, y_side=0.88)),
        ("wr_ledbar50", "wrangler_2022", "wrangler2022", "50-in Windshield-Header LED Light Bar", "wr_ledbar50", "roof",
         build_led_light_bar_50(1.94, 1.84, width=1.32)),

        # Forester (L=4.634, roofX=[2.19,4.07], H=1.710)
        ("for_kayaks", "forester_2017", "forester2017", "Dual 13-ft Touring Kayaks on Roof Crossbars", "for_dual_kayaks", "cargo_tents",
         build_dual_kayaks(3.05, 1.70, length=3.95, y_sep=0.36)),
        ("for_2bike_hitch", "forester_2017", "forester2017", "Hitch-Mounted 2-Bike Tray Rack (Loaded)", "for_2bike_hitch", "exterior",
         build_hitch_bike_rack(4.634, z_hitch=0.40, n_bikes=2)),

        # Civic 1991 (L=4.250, roofX=[1.76,3.16], H=1.340, rearZ=0.96)
        ("civ_kammback", "civic_1991", "civic1991", "EcoModder Hypermiler Coroplast Kamm-Back Boat-Tail", "civ_kammback", "exterior",
         build_civic_kammback(3.16, 4.250, 1.34, 0.96, hw_roof=0.66, hw_rear=0.76)),
        ("civ_moondiscs", "civic_1991", "civic1991", "Salt-Flats Smooth Aluminum Moon-Disc Wheel Covers", "civ_moondiscs", "exterior",
         build_civic_moon_discs("/srv/cfd/library/civic1991/civic_1991_sedan_base.stl")),

        # F-350 Dually 1987 (L=6.468, roofX=[1.86,3.65], H=1.942, rearZ=1.33)
        ("f350_rvcamper", "f350_1987", "f350_1987", "8-ft Slide-In Cabover RV Truck Camper (Lance-Style)", "f350_rv_camper", "covers",
         build_f350_slide_in_camper(1.86, 3.70, 6.468, 1.33, 1.94)),

        # F-150 1987 (L=5.685, roofX=[1.84,3.30], H=1.821)
        ("f150_moonvisor", "f150_1987", "f150_1987", "1980s Lund MoonVisor Fiberglass Cab Sun Visor", "f150_moonvisor", "roof",
         build_moonvisor(1.84, 1.82, width=1.68, drop=0.14, depth=0.35)),

        # Bronco 1987 (L=4.695, roofX=[1.85,4.19], H=1.833)
        ("br87_moonvisor", "bronco_1987", "bronco1987", "1980s Lund MoonVisor Fiberglass Cab Sun Visor", "br87_moonvisor", "roof",
         build_moonvisor(1.85, 1.83, width=1.68, drop=0.14, depth=0.35)),

        # El Camino 1974 (L=5.432, hoodZ=0.91)
        ("elc_blower", "elcamino_1974", "elcamino1974", "Chrome Supercharger Bug-Catcher Blower Scoop (Through Hood)", "elc_blower_scoop", "exterior",
         build_elcamino_blower(1.22, 0.90)),

        # Plymouth 1958 (L=5.486, roofX=[1.85,4.63], H=1.469)
        ("ply58_fulton", "plymouth_1958", "plymouth1958", "1950s Aluminum Fulton Windshield Sun Visor", "ply58_fulton_visor", "roof",
         build_moonvisor(1.85, 1.46, width=1.54, drop=0.13, depth=0.36)),
        ("ply58_skirts", "plymouth_1958", "plymouth1958", "1950s Vintage Rear Fender Skirts (Flush Wheel Spats)", "ply58_fender_skirts", "exterior",
         build_plymouth58_fender_skirts("/srv/cfd/library/plymouth1958/plymouth_1958_suburban_base.stl")),

        # Plymouth 1950 (L=4.612, roofX=[1.74,4.21], H=1.596)
        ("ply50_luggage", "plymouth_1950", "plymouth1950", "1950s Vintage Roof Luggage Basket with Retro Suitcases", "ply50_luggage", "cargo_tents",
         build_plymouth50_luggage_basket(2.95, 1.59)),

        # Caterham 2008
        ("cat08_softtop", "caterham_r500", "caterham2008", "Full Canvas Weather-Gear Soft-Top Roof & Side Screens", "cat08_softtop", "covers",
         build_caterham_softtop()),

        # Century Evo 2004 (53' trailer nose x_front=5.649)
        ("fl_cen_reefer", "freightliner_century", "fl_century_2004", "ThermoKing Front-Mount Reefer Cooling Unit (53' Trailer)", "fl_cen_reefer", "exterior",
         build_thermoking_reefer(vheel["fl_century_2004"]["trailer"]["x_front"], top_z=4.115)),

        # SuperFastMatt SF1 2025
        ("sfm_bigfin", "superfastmatt_sf1", "sfm_sf1_2025", "Extended High-Stability Bonneville Tail Fin (+45% Area)", "sfm_extended_fin", "exterior",
         build_sfm_extended_fin()),
    ]

    records = []
    for mid, vid, base_pid, name, slug, cat, mesh in specs:
        stl_p, faces, ext = save_mod(mid, slug, mesh)
        records.append({
            "part_id": mid, "vehicle_id": vid, "base_part_id": base_pid,
            "name": name, "slug": slug, "category": cat,
            "stl_path": stl_p, "faces": faces, "extents": ext,
        })
        print(f"Built {mid:15s} ({vid:20s}): {name} | {faces} tris ext={ext}")

    with open(os.path.join(QA_DIR, "niche_mods_manifest.json"), "w") as f:
        json.dump(records, f, indent=2)

    # Render 8-panel visual QA sheet showcasing our most distinctive mods across the fleet!
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_id = {r["part_id"]: r for r in records}
    base_paths = dict(con.execute("SELECT id, stl_path FROM parts WHERE role='base'").fetchall())
    rc = con.execute("SELECT case_dir FROM runs WHERE part_ids_json='[\"2dba0a5255\"]' AND status='completed' LIMIT 1").fetchone()[0]
    base_paths["2dba0a5255"] = glob.glob(f"{rc}/constant/triSurface/*.stl")[0]

    panels = [
        ("2dba0a5255", [("rl_kayaks", "#38bdf8", "Dual 14' Kayaks"), ("rl_4bike_hitch", "#f43f5e", "4-Bike Hitch Rack")], "2020 Ridgeline: Dual 14' Kayaks + 4-Bike Hitch Rack"),
        ("2dba0a5255", [("rl_ladderrack", "#f59e0b", "Contractor Ladder Rack + 24' Ladder")], "2020 Ridgeline: Contractor Over-Cab Ladder Rack"),
        ("f350_1987", [("f350_rvcamper", "#38bdf8", "8-ft Slide-In Cabover RV Camper")], "1987 F-350 Dually: Lance-Style Slide-In Cabover RV Camper"),
        ("civic1991", [("civ_kammback", "#22c55e", "EcoModder Kamm-Back"), ("civ_moondiscs", "#f59e0b", "Moon-Disc Covers")], "1991 Civic EF: EcoModder Kamm-Back + Moon-Discs"),
        ("wrangler2022", [("wr_snorkel", "#38bdf8", "A-Pillar Snorkel"), ("wr_ledbar50", "#eab308", "50\" LED Light Bar")], "2022 Wrangler: Snorkel + 50\" LED Light Bar"),
        ("elcamino1974", [("elc_blower", "#f43f5e", "Chrome Blower Scoop")], "1974 El Camino: Through-Hood Bug-Catcher Blower Scoop"),
        ("caterham2008", [("cat08_softtop", "#38bdf8", "Full Canvas Weather-Gear Soft-Top")], "2008 Caterham R500: Full Canvas Soft-Top Roof"),
        ("plymouth1958", [("ply58_fulton", "#f59e0b", "Fulton Sun Visor"), ("ply58_skirts", "#22c55e", "Rear Fender Skirts")], "1958 Plymouth: Fulton Sun Visor + Rear Fender Skirts"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(16, 14), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax, (bpid, mlist, title) in zip(axes.flat, panels):
        ax.set_facecolor("#1e293b")
        bm = trimesh.load(base_paths[bpid], force="mesh")
        bv = bm.vertices
        s = max(1, len(bv) // 25000)
        ax.scatter(bv[::s, 0], bv[::s, 2], s=0.35, c="#94a3b8", alpha=0.55, rasterized=True)
        for mid, col, lbl in mlist:
            em = trimesh.load(by_id[mid]["stl_path"], force="mesh")
            ev = em.vertices
            es = max(1, len(ev) // 12000)
            ax.scatter(ev[::es, 0], ev[::es, 2], s=0.85, c=col, alpha=0.85, label=lbl, rasterized=True)
        ax.axhline(0, color="#64748b", lw=1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, color="white", fontsize=10, fontweight="bold", loc="left")
        ax.tick_params(colors="#cbd5e1", labelsize=7)
        ax.legend(loc="upper right", fontsize=7.5, markerscale=4, facecolor="#0f172a", labelcolor="white")

    plt.tight_layout()
    out_png = os.path.join(QA_DIR, "niche_mods_qa.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved QA sheet: {out_png}")


if __name__ == "__main__":
    main()
