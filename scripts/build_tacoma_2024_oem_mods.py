#!/usr/bin/env python3
"""Generate watertight 3D STL accessories for the 2024 Toyota Tacoma TRD Sport (5-ft Short Bed, Double Cab)
in exact canonical Tacoma meters (nose X=0, centerline Y=0, ground Z=0) and render a 4-panel fitment check.

Parts built:
  1. tac24tonneau  — Toyota OEM Hard Tri-Fold Tonneau Cover (PT954-35240)
  2. tac24predator — Toyota OEM Predator Tube Steps w/ 4 Drop Hoops (PT925-35244)
  3. tac24boards   — Toyota OEM Cast Aluminum Running Boards 5.5" Flush (PT738-35240)
  4. tac24oval     — Toyota OEM 5" Oval Tube Nerf Bars (PT767-35241)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

IDENTITY_TF = {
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
    "base_part_id": "tacoma2024",
}


def box(cx: float, cy: float, cz: float, lx: float, ly: float, lz: float) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=[lx, ly, lz])
    m.apply_translation([cx, cy, cz])
    return m


def cyl_x(x0: float, x1: float, cy: float, cz: float, ry: float, rz: float | None = None, segs: int = 28) -> trimesh.Trimesh:
    """Horizontal cylinder/elliptical tube along X from x0 to x1."""
    rz = ry if rz is None else rz
    L = abs(x1 - x0)
    m = trimesh.creation.cylinder(radius=1.0, height=L, sections=segs)
    # Default cylinder is along Z -> rotate +90 deg around Y so axis is along X
    R = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0])
    m.apply_transform(R)
    v = m.vertices.copy()
    v[:, 1] *= ry
    v[:, 2] *= rz
    m.vertices = v
    m.apply_translation([0.5 * (x0 + x1), cy, cz])
    return m


def build_oem_tonneau() -> trimesh.Trimesh:
    """Toyota OEM Hard Tri-Fold Tonneau Cover (PT954-35240) for 2024 Tacoma 5-ft bed.
    Bed measured: X=3.68..5.25, rail top Z=1.334, inner |Y|=0.741, outer |Y|=0.964.
    """
    parts: list[trimesh.Trimesh] = []
    # 3 rigid hard panels spanning X=3.70 to 5.24 (60.6" overall cover length), Y=-0.845..+0.845 (66.5" over inner rail lip)
    x_start, x_end = 3.705, 5.245
    width_y = 1.690  # overlaps inner bed rail top cleanly (~10 cm on each rail)
    z_bot = 1.326    # sits snugly into rail gasket seal
    z_top = 1.356    # flush low-profile (~22 mm above bed rail, matches tailgate cap 1.349m)
    panel_gap = 0.008
    total_len = x_end - x_start
    p_len = (total_len - 2 * panel_gap) / 3.0

    for i in range(3):
        px0 = x_start + i * (p_len + panel_gap)
        pxc = px0 + 0.5 * p_len
        # Main panel
        parts.append(box(pxc, 0.0, 0.5 * (z_bot + z_top), p_len, width_y, z_top - z_bot))
        # Subtle raised top skin bevel
        parts.append(box(pxc, 0.0, z_top + 0.003, p_len - 0.025, width_y - 0.04, 0.006))

    # Recessed rubber hinge strips bridging the two tri-fold seams
    for i in range(2):
        hx = x_start + (i + 1) * p_len + (i + 0.5) * panel_gap
        parts.append(box(hx, 0.0, z_top - 0.006, panel_gap + 0.018, width_y - 0.02, 0.016))

    # Front bulkhead weatherstrip + perimeter side trim rails
    parts.append(box(x_start + 0.015, 0.0, z_bot + 0.012, 0.032, width_y + 0.014, 0.028))
    for sgn in (-1.0, 1.0):
        parts.append(box(0.5 * (x_start + x_end), sgn * (0.5 * width_y + 0.006), z_bot + 0.011, total_len, 0.018, 0.024))

    # Interior sub-rail sealing flange (ensures zero air leak into bed cavity!)
    parts.append(box(0.5 * (x_start + x_end), 0.0, z_bot - 0.012, total_len - 0.04, 1.50, 0.028))

    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_oem_predator_steps() -> trimesh.Trimesh:
    """Toyota OEM Predator Tube Steps (PT925-35244) — 3" main aluminum tube + 4 signature drop-hoop steps.
    Rocker measured: X=1.48..3.58 between wheel arches, rocker low Z=0.456, outer |Y|=0.906.
    """
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.54, 3.50  # 77.2" clean Double Cab span between arches
    y_tube = 0.945       # protrudes ~1.5" past lower door edge
    z_tube = 0.390       # tucked neatly below rocker sill (0.456m)
    r_tube = 0.038       # 3.0" OD main tube

    # Front & rear door drop-step X positions (aligned under front & rear cab doors)
    step_centers_x = [2.02, 3.06]
    step_w_x = 0.34      # 13.4" wide drop step opening
    step_drop_z = 0.095  # hangs ~3.75" below main tube center -> bottom at Z ~ 0.28m
    step_depth_y = 0.095 # ~3.75" step pad depth

    for sgn in (-1.0, 1.0):
        cy = sgn * y_tube
        # Main longitudinal 3" tube
        parts.append(cyl_x(x0, x1, cy, z_tube, r_tube, r_tube))
        # Tapered angled end caps (front & rear)
        for ex, d in [(x0, -1), (x1, 1)]:
            cap = box(ex + d * 0.035, cy - sgn * 0.03, z_tube + 0.01, 0.09, 0.08, 0.068)
            parts.append(cap)
        # 3 heavy mounting brackets into rocker pinch-weld / frame
        for bx in (1.72, 2.54, 3.34):
            parts.append(box(bx, sgn * 0.85, z_tube + 0.045, 0.065, 0.22, 0.038))
            parts.append(box(bx, sgn * 0.76, z_tube + 0.085, 0.065, 0.04, 0.09))
        # 2 signature Predator Drop Hoops per side (4 total!)
        for sx in step_centers_x:
            z_pad = z_tube - step_drop_z
            y_pad = sgn * (y_tube + 0.025)
            # Lower flat serrated step tread plate
            parts.append(box(sx, y_pad, z_pad, step_w_x, step_depth_y, 0.024))
            # Front & rear angled drop-hoop legs connecting pad back up to main tube
            for leg_sgn in (-1.0, 1.0):
                lx = sx + leg_sgn * (0.5 * step_w_x + 0.018)
                leg = box(lx, y_pad, 0.5 * (z_tube + z_pad), 0.038, step_depth_y * 0.85, step_drop_z + 0.02)
                # Slight 18-deg flare outward at top like real Predator steps
                ang = -leg_sgn * np.radians(16.0)
                R = trimesh.transformations.rotation_matrix(ang, [0, 1, 0], point=[lx, y_pad, 0.5 * (z_tube + z_pad)])
                leg.apply_transform(R)
                parts.append(leg)

    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_oem_cast_boards() -> trimesh.Trimesh:
    """Toyota OEM Cast Aluminum Running Boards (PT738-35240) — wide 5.5" flat flush aerodynamic board."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.50, 3.54  # 80.3" full cab span
    L = x1 - x0
    xc = 0.5 * (x0 + x1)
    board_w_y = 0.140    # 5.5" wide flat board
    board_h_z = 0.042    # sleek 1.65" thick cast aluminum profile
    z_ctr = 0.392        # flush-tucked right beneath rocker sill (0.456m)
    y_ctr = 0.945        # inner edge 0.875m (tucked under sill), outer edge 1.015m

    for sgn in (-1.0, 1.0):
        # Main flat cast board
        parts.append(box(xc, sgn * y_ctr, z_ctr, L - 0.10, board_w_y, board_h_z))
        # Tapered aerodynamic front & rear molded endcaps
        for ex, d in [(x0 + 0.03, -1), (x1 - 0.03, 1)]:
            parts.append(box(ex, sgn * (y_ctr - 0.015), z_ctr + 0.004, 0.09, board_w_y * 0.82, board_h_z * 0.88))
        # Inner splash skirt closing gap to rocker pinch weld (gives OEM flush boards their aero advantage!)
        parts.append(box(xc, sgn * (y_ctr - 0.062), z_ctr + 0.032, L - 0.16, 0.022, 0.056))
        # 3 frame mounting brackets per side
        for bx in (1.72, 2.52, 3.32):
            parts.append(box(bx, sgn * 0.84, z_ctr + 0.035, 0.06, 0.18, 0.032))

    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_oem_oval_steps() -> trimesh.Trimesh:
    """Toyota OEM 5" Oval Tube Steps (PT767-35241) — 5.0" wide x 2.8" tall oval nerf bar w/ step pads."""
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.54, 3.50
    y_ctr = 0.955
    z_ctr = 0.368
    ry = 0.064  # 5.0" wide oval
    rz = 0.036  # 2.8" tall oval

    for sgn in (-1.0, 1.0):
        cy = sgn * y_ctr
        # Main 5" oval tube
        parts.append(cyl_x(x0 + 0.06, x1 - 0.06, cy, z_ctr, ry, rz, segs=32))
        # Curved inward-swept end caps
        for ex, d in [(x0 + 0.04, -1), (x1 - 0.04, 1)]:
            end = cyl_x(ex - 0.05, ex + 0.05, cy - sgn * 0.03, z_ctr + 0.008, ry * 0.85, rz * 0.9, segs=20)
            R = trimesh.transformations.rotation_matrix(sgn * d * np.radians(24.0), [0, 0, 1], point=[ex, cy, z_ctr])
            end.apply_transform(R)
            parts.append(end)
        # 2 raised non-slip step pads per side (front & rear door entry)
        for sx in (2.02, 3.06):
            parts.append(box(sx, cy, z_ctr + rz + 0.004, 0.44, 0.096, 0.010))
        # 3 chassis mounting brackets per side
        for bx in (1.74, 2.52, 3.30):
            parts.append(box(bx, sgn * 0.84, z_ctr + 0.048, 0.055, 0.22, 0.032))
            parts.append(box(bx, sgn * 0.76, z_ctr + 0.088, 0.055, 0.04, 0.085))

    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def main() -> None:
    lib = Path("/srv/cfd/library")
    specs = [
        ("tac24tonneau", "tacoma_2024_oem_hard_tonneau.stl", "Toyota OEM Hard Tri-Fold Tonneau (PT954-35240)", build_oem_tonneau),
        ("tac24predator", "tacoma_2024_oem_predator_steps.stl", "Toyota OEM Predator Tube Steps (PT925-35244)", build_oem_predator_steps),
        ("tac24boards", "tacoma_2024_oem_cast_boards.stl", "Toyota OEM Cast Aluminum Running Boards (PT738-35240)", build_oem_cast_boards),
        ("tac24oval", "tacoma_2024_oem_oval_steps.stl", "Toyota OEM 5in Oval Tube Steps (PT767-35241)", build_oem_oval_steps),
    ]

    built: dict[str, tuple[str, trimesh.Trimesh]] = {}
    for pid, fname, title, fn in specs:
        d = lib / pid
        d.mkdir(parents=True, exist_ok=True)
        mesh = fn()
        stl_p = d / fname
        mesh.export(str(stl_p))
        (d / "part_transform.json").write_text(json.dumps(IDENTITY_TF, indent=2), encoding="utf-8")
        built[pid] = (title, mesh)
        print(f"Built {pid:14s}: {len(mesh.faces):6,d} tris | bounds={mesh.bounds.round(4).tolist()} -> {stl_p}", flush=True)

    # Render 4-panel PyVista fitment verification on the 2024 Tacoma TRD Sport base + air dam!
    base_body = trimesh.load(str(lib / "tacoma2024" / "stance_body.stl"), force="mesh")
    base_rims = trimesh.load(str(lib / "tacoma2024" / "stance_rims.stl"), force="mesh")
    base_tires = trimesh.load(str(lib / "tacoma2024" / "stance_tires.stl"), force="mesh")
    airdam = trimesh.load(str(lib / "tac24airdam" / "tacoma_2024_oem_air_dam.stl"), force="mesh")

    def to_pv(tm: trimesh.Trimesh) -> pv.PolyData:
        f = np.hstack([np.full((len(tm.faces), 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
        return pv.PolyData(tm.vertices.astype(np.float32), f)

    pv_body = to_pv(base_body)
    pv_rims = to_pv(base_rims)
    pv_tires = to_pv(base_tires)
    pv_dam = to_pv(airdam)

    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, shape=(2, 2), window_size=(1440, 960))
    pl.set_background("#0b101b")

    panels = [
        ((0, 0), "tac24tonneau", (8.2, -4.0, 2.5), (3.8, 0.0, 1.1), "#38bdf8"),
        ((0, 1), "tac24predator", (2.6, -5.0, 0.85), (2.5, 0.0, 0.65), "#f59e0b"),
        ((1, 0), "tac24boards", (1.2, -4.6, 0.90), (2.5, 0.0, 0.65), "#22c55e"),
        ((1, 1), "tac24oval", (1.2, -4.6, 0.90), (2.5, 0.0, 0.65), "#a855f7"),
    ]
    for (r, c), pid, pos, foc, col in panels:
        title, mesh = built[pid]
        pl.subplot(r, c)
        pl.add_mesh(pv_body, color="#cbd5e1", smooth_shading=False)
        pl.add_mesh(pv_rims, color="#94a3b8", smooth_shading=True)
        pl.add_mesh(pv_tires, color="#1e293b", smooth_shading=True)
        pl.add_mesh(pv_dam, color="#475569", smooth_shading=False)
        pl.add_mesh(to_pv(mesh), color=col, smooth_shading=False)
        pl.add_text(title, font_size=10, color="#f8fafc")
        pl.camera_position = [pos, foc, (0, 0, 1)]

    out_png = lib / "tacoma2024" / "oem_mods_fitment_4panel.png"
    pl.screenshot(str(out_png))
    pl.close()
    print("Saved 4-panel fitment check:", out_png, flush=True)


if __name__ == "__main__":
    main()
