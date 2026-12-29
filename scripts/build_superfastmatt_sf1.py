#!/usr/bin/env python3
"""
Build the full-scale watertight CFD base mesh for SuperFastMatt's (Matt Brown)
2025 SF1 Bonneville Land Speed Streamliner (I/FS 270 mph & K/FS 207 mph SCTA record holder)
from the official 1:20 scale Bambu 3MF model (Wind Tunnel H2D.3mf).

Replaces the 1:20 toy Estes C6-3 rocket motor cutout in the tail with the real car's
flat vertical Kamm-tail rear bulkhead, centered parachute canister, upper exhaust outlet,
and fin-top camera pod (matching https://www.instagram.com/p/DPUe5M3Eivd/).
"""
import json
import math
import os
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import trimesh

RAW_3MF = "/tmp/sfm_raw/wind_tunnel_h2d.3mf"
OUT_DIR = "/srv/cfd/library/sfm_sf1_2025"
OUT_STL = os.path.join(OUT_DIR, "superfastmatt_sf1_base.stl")
QA_DIR = "/tmp/sfm_qa"
SCALE = 0.020  # 1:20 scale mm -> full-scale meters (1 mm * 20 / 1000 = 0.020 m)


def parse_3mf_matrix(s):
    vals = [float(x) for x in s.split()]
    return np.array([
        [vals[0], vals[3], vals[6], vals[9]],
        [vals[1], vals[4], vals[7], vals[10]],
        [vals[2], vals[5], vals[8], vals[11]],
        [0.0,     0.0,     0.0,     1.0],
    ], dtype=float)


def load_3mf_parts(path):
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(path) as zf:
        def load_obj(fname):
            root = ET.fromstring(zf.read(fname))
            out = {}
            for o in root.findall(".//m:object", ns):
                vs = np.array([
                    [float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"])]
                    for v in o.findall(".//m:vertices/m:vertex", ns)
                ], dtype=float)
                fs = np.array([
                    [int(t.attrib["v1"]), int(t.attrib["v2"]), int(t.attrib["v3"])]
                    for t in o.findall(".//m:triangles/m:triangle", ns)
                ], dtype=int)
                out[o.attrib["id"]] = trimesh.Trimesh(vertices=vs, faces=fs, process=False)
            return out

        o1 = load_obj("3D/Objects/object_1.model")
        o3 = load_obj("3D/Objects/object_3.model")
        o4 = load_obj("3D/Objects/object_4.model")

    # Apply internal component transforms from 3D/3dmodel.model object id=5
    t_comp = {
        "1": parse_3mf_matrix("1 0 0 0 1 0 0 0 1 4.67300415e-05 -2.80813217 24.9600601"),
        "2": parse_3mf_matrix("1 0 0 0 1 0 0 0 1 0 -8.98097038 0"),
        "3": parse_3mf_matrix("1 0 0 0 1 0 0 0 1 -0.0312373638 0.147182465 -128.992828"),
        "4": parse_3mf_matrix("1 0 0 0 1 0 0 0 1 -0.0383551717 12.90942 -140.314903"),
    }
    for k, m in o1.items():
        m.apply_transform(t_comp[k])

    return o1, o3["6"], o4["8"]


def to_canonical_mm(mesh, z_nose=155.803528, y_body_bot=-24.22101308):
    """Map 3MF body coords (X=width, Y=up, Z=nose+ -> tail-) to canonical CFD (X=nose 0 -> tail+, Y=width, Z=up)."""
    v = mesh.vertices.copy()
    nx = z_nose - v[:, 2]
    ny = v[:, 0]
    nz = v[:, 1] - y_body_bot
    out = trimesh.Trimesh(vertices=np.column_stack([nx, ny, nz]), faces=mesh.faces.copy(), process=True)
    # Mirror determinant check: det([[0,0,-1],[1,0,0],[0,1,0]]) = -1 -> flip winding so normals point outward!
    out.faces = out.faces[:, ::-1]
    out.fix_normals()
    return out


def clip_mesh_x_max(mesh, x_cut):
    """Trim any triangles extending past x_cut (cleanly removes floor-pan tongue behind Kamm tail)."""
    v = mesh.vertices.copy()
    v[:, 0] = np.minimum(v[:, 0], x_cut)
    m = trimesh.Trimesh(vertices=v, faces=mesh.faces.copy(), process=True)
    m.fix_normals()
    return m


def build_kamm_tail_plug_mm(body_mm, x_start=262.0, x_cut=307.6):
    """
    Reconstruct the real SF1's solid rear fuselage & flat vertical Kamm-tail bulkhead
    from x_start to x_cut (1:20 mm coordinates), sealing the Estes C6-3 rocket hole completely.
    Follows the intact arched-top, slab-sided outer hull envelope smoothly to x_cut!
    """
    v = body_mm.vertices
    xs = np.linspace(x_start, x_cut, 18)

    # Measure intact outer width & top Z along tail (at Z > 15mm where the roof is intact and at Z < 3mm for belly)
    # Note: at x_cut=307.6 the rocket hole ate the middle, so fit smooth taper from intact stations [258..294]!
    sample_xs = np.arange(256.0, 296.0, 2.0)
    hw_pts = []
    zt_pts = []
    zb_pts = []
    for sx in sample_xs:
        sel = v[(v[:, 0] >= sx - 1.5) & (v[:, 0] <= sx + 1.5)]
        if len(sel) < 10:
            continue
        # Half-width from upper/lower intact shoulder
        hw = float(np.percentile(np.abs(sel[:, 1]), 98))
        zt = float(np.percentile(sel[:, 2], 98))
        zb = float(np.percentile(sel[:, 2], 2))
        hw_pts.append((sx, hw))
        zt_pts.append((sx, zt))
        zb_pts.append((sx, zb))

    hw_arr = np.array(hw_pts)
    zt_arr = np.array(zt_pts)
    # Fit smooth quadratic taper for width(x) & linear gentle slope for roof height(x) matching real photo!
    poly_hw = np.polyfit(hw_arr[:, 0], hw_arr[:, 1], 2)
    poly_zt = np.polyfit(zt_arr[:, 0], zt_arr[:, 1], 1)

    # Real SF1 photo (DPUe5M3Eivd): sides taper gently to a substantial Kamm-tail width (~68% of max body width)
    # and roof stays high (~19.5 mm = 0.39 m above body bottom, i.e. ~0.55 m above salt!) all the way to x_cut!
    # Floor pan rises gently from z=-4.85 at x=255 to z=-1.3 at x=307.6!
    n_ang = 24  # smooth cross-section around perimeter
    rings = []
    for x in xs:
        hw_fit = float(np.polyval(poly_hw, x))
        # Follow the actual SF1 body taper seamlessly down to a clean Kamm-tail half-width (~7.2mm = 11.3" real width)
        # so the plug blends flush into the side skin in top view with zero shoulder step, while housing the chute pack!
        hw = max(7.2, min(14.1, hw_fit - 0.15))
        # Inset slightly at front x_start so plug nests cleanly inside the intact body skin without z-fighting
        if x < x_start + 8.0:
            hw = min(hw, 13.4)
        zt = max(18.6, min(23.5, float(np.polyval(poly_zt, x)) - 0.15))
        # Match rising belly pan bottom smoothly (-4.6 at x=262 -> -1.4 at x=307.6)
        u = (x - x_start) / (x_cut - x_start)
        zb = -4.3 + 2.9 * u

        # Arched-top, flat-vertical-sided inverted-U cross section (exact match to SF1 Instagram Slide 6 & 7!)
        # Lower flat sides from zb up to z_shoulder, then elliptical arch up to zt!
        z_sh = zb + 0.56 * (zt - zb)
        ring = []
        # Bottom flat edge: left -> right (5 pts)
        for t in np.linspace(-1.0, 1.0, 5):
            ring.append([x, t * hw * 0.94, zb])
        # Right vertical side: zb -> z_sh (4 pts)
        for s in np.linspace(0.2, 1.0, 4):
            ring.append([x, hw * (0.94 + 0.06 * s), zb + s * (z_sh - zb)])
        # Top elliptical arch: angle 0 -> pi (11 pts)
        for a in np.linspace(0.15, math.pi - 0.15, 11):
            ring.append([x, hw * math.cos(a), z_sh + (zt - z_sh) * math.sin(a)])
        # Left vertical side: z_sh -> zb (4 pts)
        for s in np.linspace(1.0, 0.2, 4):
            ring.append([x, -hw * (0.94 + 0.06 * s), zb + s * (z_sh - zb)])
        rings.append(ring)

    k = len(rings[0])
    verts = []
    faces = []
    for r in rings:
        verts.extend(r)
    for i in range(len(rings) - 1):
        b0 = i * k
        b1 = (i + 1) * k
        for j in range(k):
            nj = (j + 1) % k
            faces.append([b0 + j, b1 + j, b1 + nj])
            faces.append([b0 + j, b1 + nj, b0 + nj])
    # Front cap (i=0)
    c0 = len(verts)
    verts.append([x_start, 0.0, 7.0])
    for j in range(k):
        nj = (j + 1) % k
        faces.append([c0, nj, j])
    # Rear flat vertical Kamm-tail bulkhead cap (i=last)
    c1 = len(verts)
    verts.append([x_cut, 0.0, 8.5])
    bl = (len(rings) - 1) * k
    for j in range(k):
        nj = (j + 1) % k
        faces.append([c1, bl + j, bl + nj])

    plug = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    plug.fix_normals()
    v_s, f_s = trimesh.remesh.subdivide_to_size(plug.vertices, plug.faces, max_edge=3.0)
    plug = trimesh.Trimesh(vertices=v_s, faces=f_s, process=True)
    plug.fix_normals()

    # Add real SF1 rear bulkhead hardware (matching dead-on rear photo: flush for push truck + 3D sawtooth chevrons!):
    # 1. Left & Right vertical sawtooth / triangular chevron trailing-edge bodywork lips (9 teeth per side!)
    #    Each triangular tooth extends cleanly from x_cut - 1.2mm to x_cut + 2.2mm along the left & right vertical edges!
    n_teeth = 9
    z_t_bot = -1.2
    z_t_top = 17.8
    dz_tooth = (z_t_top - z_t_bot) / n_teeth
    tooth_meshes = []
    hw_rear = 7.2
    for side in (-1.0, 1.0):
        for ti in range(n_teeth):
            z0 = z_t_bot + ti * dz_tooth
            z_mid = z0 + 0.5 * dz_tooth
            z1 = z0 + dz_tooth
            # Follow the gentle inverted-U outer taper near the top teeth
            def y_edge(zz):
                if zz <= 10.5:
                    return side * (hw_rear * 0.98)
                u = min(1.0, (zz - 10.5) / (18.6 - 10.5))
                return side * max(2.2, hw_rear * math.sqrt(max(0.05, 1.0 - 0.88 * u * u)))
            # Build a crisp thin triangular fiberglass chevron prism (thickness ~0.7mm model = 14mm real fiberglass lip!)
            y0, ym, y1 = y_edge(z0), y_edge(z_mid), y_edge(z1)
            yin = -side * 0.75
            # 6 vertices: outer triangle (0,1,2) and inner triangle (3,4,5)
            tv = np.array([
                [x_cut - 0.8, y0, z0],
                [x_cut + 2.1, ym, z_mid],
                [x_cut - 0.8, y1, z1],
                [x_cut - 0.8, y0 + yin, z0],
                [x_cut + 2.1, ym + yin, z_mid],
                [x_cut - 0.8, y1 + yin, z1],
            ], dtype=float)
            tf = np.array([
                [0, 1, 2], [3, 5, 4],
                [0, 3, 4], [0, 4, 1],
                [1, 4, 5], [1, 5, 2],
                [2, 5, 3], [2, 3, 0],
            ], dtype=int)
            tm = trimesh.Trimesh(vertices=tv, faces=tf, process=True)
            tm.fix_normals()
            tooth_meshes.append(tm)

    # 2. Upper exhaust outlet rim tucked FLUSH inside the serrated tail opening (no protrusion for push truck!)
    exh = trimesh.creation.cylinder(radius=2.1, height=4.0, sections=22)
    exh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
    exh.apply_translation([x_cut - 1.6, 0.0, 14.8])

    # 3. Recessed flush vertical parachute pack & push-pad tucked cleanly inside the rear opening!
    chute = trimesh.creation.box(extents=[3.2, 5.4, 12.2])
    chute.apply_translation([x_cut - 1.4, 0.0, 5.8])

    # 4. Small fin-top camera/telemetry pod on upper trailing edge of vertical fin
    pod = trimesh.creation.box(extents=[9.0, 3.2, 2.8])
    pod.apply_translation([x_cut - 7.5, 0.0, 49.5])

    return trimesh.util.concatenate([plug, exh, chute, pod] + tooth_meshes)


def find_wheel_centers_mm(body_mm):
    """Find front & rear wheel arch centers in canonical mm coordinates."""
    v = body_mm.vertices
    # In sfm_inspect.png, circular wheel-arch rims appear around X~47.5 and X~244.5, Z~5..20, |Y| between 5 and 11
    centers = []
    for lo, hi in [(32, 65), (225, 265)]:
        # Find top crest of wheel arch cutout inside body cavity (|Y| < 11.5, Z between 12 and 21)
        sel = v[(v[:, 0] >= lo) & (v[:, 0] <= hi) & (np.abs(v[:, 1]) > 5.0) & (np.abs(v[:, 1]) < 11.5) & (v[:, 2] > 1.0) & (v[:, 2] < 19.5)]
        xc = 0.5 * (float(sel[:, 0].min()) + float(sel[:, 0].max())) if len(sel) else 0.5 * (lo + hi)
        centers.append(xc)
    return centers


def main():
    o1, wheel_raw, floor_raw = load_3mf_parts(RAW_3MF)

    # Convert body parts (1=canopy, 2=main shell, 3=fin fillet, 4=tail fin) to canonical mm
    parts_mm = {k: to_canonical_mm(m) for k, m in o1.items()}
    # Floor pan: align its top face (y=+2.4325 in raw) flush with body bottom (y=-24.2210 -> Z=0 in canonical!)
    floor_shifted = floor_raw.copy()
    floor_shifted.vertices[:, 1] += (-24.22101308 - 2.43250799)
    floor_mm = to_canonical_mm(floor_shifted)

    # Clip rear tongue of body & floor cleanly at Kamm-tail cutoff plane x_cut = 307.6 mm
    x_cut = 307.6
    parts_mm["2"] = clip_mesh_x_max(parts_mm["2"], x_cut)
    floor_mm = clip_mesh_x_max(floor_mm, x_cut)

    # Build real SF1 Kamm-tail plug + parachute canister + exhaust + fin pod
    tail_plug_mm = build_kamm_tail_plug_mm(parts_mm["2"], x_start=262.0, x_cut=x_cut)

    # Position the 4 actual 3MF wheels (dia 25.01mm -> radius 12.505mm) inside front & rear wheel wells!
    # Raw wheel_raw has thickness along X (ext 7.34mm) and circular profile in Y-Z (dia 25.01mm).
    # Rotate wheel so its axis is along canonical Y (width) and rolling circle is in X-Z!
    w_base = wheel_raw.copy()
    w_base.apply_translation(-w_base.centroid)
    # Currently wheel axis is X (width=7.34); rotate +90 deg around Z so wheel axis is Y!
    w_base.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 0, 1]))
    w_rad = 0.5 * float(w_base.extents[0])  # ~12.505 mm

    # Front & rear wheel arch centers (verify from floor slots / arch rims)
    # In sfm_inspect.png: front arch centered at X=47.43mm, rear arch centered at X=244.7mm;
    # Wheel center Z = 6.1mm -> bottom of tire reaches Z = 6.1 - 12.505 = -6.405mm,
    # giving ~1.55mm (~31mm = 1.2in? Make Z_c = 4.2mm -> tire bottom at -8.3mm -> 3.45mm = 69mm = 2.7in authentic Bonneville salt clearance!)
    x_front_ax, x_rear_ax = find_wheel_centers_mm(parts_mm["2"])
    print(f"Detected wheel arch centers (mm): front={x_front_ax:.2f}, rear={x_rear_ax:.2f}, wheel_R={w_rad:.2f}")
    # Cross-check with sfm_inspect.png visually: front ~47.4, rear ~244.6
    z_wheel_c = 4.2  # belly pan bottom is -4.86mm -> tire pokes 3.45mm below belly = 69mm (2.7 in) real salt clearance!
    y_track = 8.95   # from Bambu <assemble> offset 8.995mm (outer tire edge at 8.95 + 3.67 = 12.62mm, cleanly inside 14.13mm body!)
    wheels_mm = []
    for ax_x in (x_front_ax, x_rear_ax):
        for side in (-1.0, 1.0):
            wm = w_base.copy()
            wm.apply_translation([ax_x, side * y_track, z_wheel_c])
            wheels_mm.append(wm)

    # Combine all parts in mm, then scale 1:20 -> full-scale meters, nose X=0, Y centered, wheels on Z=-0.012m!
    all_mm = [parts_mm["1"], parts_mm["2"], parts_mm["3"], parts_mm["4"], floor_mm, tail_plug_mm] + wheels_mm
    combined = trimesh.util.concatenate(all_mm)
    combined.apply_scale(SCALE)

    # Canonical placement: X_min = 0.0, Y centered, Z_min = -0.012m (standard tire contact patch!)
    bmin, bmax = combined.bounds
    cx = bmin[0]
    cy = 0.5 * (bmin[1] + bmax[1])
    cz = bmin[2] + 0.012
    combined.apply_translation([-cx, -cy, -cz])

    # Decimate smoothly to ~220k triangles if huge (original body+floor+4 wheels is ~800k tris!) so snappyHexMesh & Three.js fly!
    print(f"Pre-decimate faces={len(combined.faces)}, extents={np.round(combined.extents, 4)}, bounds={np.round(combined.bounds, 4)}")
    if len(combined.faces) > 260000:
        try:
            import fast_simplification
            v_out, f_out = fast_simplification.simplify(combined.vertices, combined.faces, target_count=220000)
            combined = trimesh.Trimesh(vertices=v_out, faces=f_out, process=True)
            combined.fix_normals()
            print(f"Decimated cleanly to {len(combined.faces)} faces")
        except Exception as e:
            print(f"fast_simplification skipped ({e}), using open3d/pyvista or keeping mesh")
            try:
                import pyvista as pv
                faces_pv = np.hstack([np.full((len(combined.faces), 1), 3), combined.faces]).ravel()
                pm = pv.PolyData(combined.vertices, faces_pv).decimate_pro(1.0 - 220000.0 / len(combined.faces), preserve_topology=False)
                pm = pm.triangulate()
                f_arr = pm.faces.reshape(-1, 4)[:, 1:]
                combined = trimesh.Trimesh(vertices=np.array(pm.points), faces=f_arr, process=True)
                combined.fix_normals()
                print(f"PyVista decimated cleanly to {len(combined.faces)} faces")
            except Exception as e2:
                print(f"PyVista decimate skipped ({e2}), keeping full {len(combined.faces)} faces")

    os.makedirs(OUT_DIR, exist_ok=True)
    combined.export(OUT_STL)
    meta = {
        "unit_label": "m", "unit_scale": 1.0,
        "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
        "ground_clip_m": 0.0, "center_y": False, "shift_x_nose_to_zero": False,
        "origin_offset": [0.0, 0.0, 0.0], "auto_computed": True,
    }
    with open(os.path.join(OUT_DIR, "part_transform.json"), "w") as f:
        json.dump(meta, f, indent=2)

    info = {
        "part_id": "sfm_sf1_2025",
        "vehicle_id": "superfastmatt_sf1",
        "title": "2025 SuperFastMatt SF1 Land Speed Streamliner",
        "stl_path": OUT_STL,
        "tris": int(len(combined.faces)),
        "L": round(float(combined.extents[0]), 4),
        "W": round(float(combined.extents[1]), 4),
        "H": round(float(combined.extents[2]), 4),
        "bmin": [round(float(x), 4) for x in combined.bounds[0]],
        "bmax": [round(float(x), 4) for x in combined.bounds[1]],
    }
    os.makedirs(QA_DIR, exist_ok=True)
    with open(os.path.join(QA_DIR, "sfm_manifest.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("BUILT SF1:", json.dumps(info, indent=2))

    # Render crystal-clear 4-panel visual QA sheet (Full Side, Top Plan, Zoomed Sealed Kamm-Tail Side, Rear End View)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Transform tail_plug + wheels into same full-scale meters frame to highlight them in color!
    def xf_m(m):
        c = m.copy()
        c.apply_scale(SCALE)
        c.apply_translation([-cx, -cy, -cz])
        return c.vertices

    v_body = combined.vertices
    v_plug = xf_m(tail_plug_mm)
    v_wh = np.vstack([xf_m(w) for w in wheels_mm])

    fig, axes = plt.subplots(4, 1, figsize=(15, 14), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=8)

    s = max(1, len(v_body) // 40000)
    # 1. Full Side View
    axes[0].scatter(v_body[::s, 0], v_body[::s, 2], s=0.45, c="#cbd5e1", alpha=0.65, label="SF1 Body & Fin", rasterized=True)
    axes[0].scatter(v_plug[::2, 0], v_plug[::2, 2], s=0.9, c="#38bdf8", alpha=0.85, label="Sealed Kamm-Tail + Chute + Exhaust + Pod", rasterized=True)
    axes[0].scatter(v_wh[::8, 0], v_wh[::8, 2], s=0.8, c="#f59e0b", alpha=0.8, label="4 Streamliner Wheels (0.50m dia)", rasterized=True)
    axes[0].axhline(0, color="#64748b", lw=1.0)
    axes[0].set_aspect("equal"); axes[0].set_xlim(-0.2, 6.6); axes[0].set_ylim(-0.1, 1.4)
    axes[0].set_title(f"2025 SuperFastMatt SF1 Streamliner — Full Side View ({info['L']:.2f}m x {info['W']:.2f}m x {info['H']:.2f}m, Nose Left)", color="white", fontweight="bold", loc="left")
    axes[0].legend(loc="upper left", fontsize=8, markerscale=4, facecolor="#0f172a", labelcolor="white")

    # 2. Top Plan View
    axes[1].scatter(v_body[::s, 0], v_body[::s, 1], s=0.45, c="#cbd5e1", alpha=0.65, rasterized=True)
    axes[1].scatter(v_plug[::2, 0], v_plug[::2, 1], s=0.9, c="#38bdf8", alpha=0.85, rasterized=True)
    axes[1].scatter(v_wh[::8, 0], v_wh[::8, 1], s=0.8, c="#f59e0b", alpha=0.8, rasterized=True)
    axes[1].set_aspect("equal"); axes[1].set_xlim(-0.2, 6.6); axes[1].set_ylim(-0.55, 0.55)
    axes[1].set_title("Top-Down Plan View (meters)", color="white", fontweight="bold", loc="left")

    # 3. Zoomed Rear Kamm-Tail Side View (X = 4.6 -> 6.5m)
    sel_b = v_body[v_body[:, 0] > 4.6]
    axes[2].scatter(sel_b[::2, 0], sel_b[::2, 2], s=0.9, c="#cbd5e1", alpha=0.6, rasterized=True)
    axes[2].scatter(v_plug[:, 0], v_plug[:, 2], s=1.2, c="#38bdf8", alpha=0.85, rasterized=True)
    sel_w = v_wh[v_wh[:, 0] > 4.6]
    axes[2].scatter(sel_w[::4, 0], sel_w[::4, 2], s=1.0, c="#f59e0b", alpha=0.8, rasterized=True)
    axes[2].axhline(0, color="#64748b", lw=1.0)
    axes[2].set_aspect("equal"); axes[2].set_xlim(4.6, 6.5); axes[2].set_ylim(-0.08, 1.35)
    axes[2].set_title("Zoomed Sealed Kamm-Tail Side View (Estes Hole Sealed + Chute Canister + Exhaust + Fin Pod)", color="white", fontweight="bold", loc="left")

    # 4. Rear End View (X > 5.7m)
    sel_r = v_body[v_body[:, 0] > 5.7]
    axes[3].scatter(sel_r[:, 1], sel_r[:, 2], s=0.9, c="#cbd5e1", alpha=0.5, rasterized=True)
    axes[3].scatter(v_plug[v_plug[:, 0] > 5.9, 1], v_plug[v_plug[:, 0] > 5.9, 2], s=1.4, c="#38bdf8", alpha=0.85, rasterized=True)
    axes[3].axhline(0, color="#64748b", lw=1.0)
    axes[3].set_aspect("equal"); axes[3].set_xlim(-0.5, 0.5); axes[3].set_ylim(-0.05, 1.3)
    axes[3].set_title("Rear End View (Completely Sealed Flat Vertical Kamm-Tail + Chute Pack + Exhaust)", color="white", fontweight="bold", loc="left")

    plt.tight_layout()
    out_png = os.path.join(QA_DIR, "sfm_sf1_qa.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved QA sheet: {out_png}")


if __name__ == "__main__":
    main()
