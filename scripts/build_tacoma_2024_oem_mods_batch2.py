#!/usr/bin/env python3
"""Generate Batch 2 of genuine 2024 Toyota Tacoma TRD Sport OEM accessories in canonical Tacoma meters
and render a 6-panel PyVista fitment verification image:

  1. tac24mudflaps — Toyota OEM Mud Guards / Splash Guards (4pc, PK389-35R00-P1)
  2. tac24roofrack — Toyota OEM / ARB Trailhunter Roof Rack (PT970-35240)
  3. tac24bugshield — Toyota OEM Hood Air Deflector / Bug Shield (PT427-35240)
  4. tac24rockrails — Toyota OEM Rock Rails / TRD Pro Sliders (PT925-35243)
  5. tac24ext_in   — Toyota OEM Bed Extender (Stowed Inside Bed, PT392-35240)
  6. tac24ext_out  — Toyota OEM Bed Extender (Flipped Out +16in, PT392-35240)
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


def cyl_axis(p0, p1, r: float, segs: int = 20) -> trimesh.Trimesh:
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    vec = p1 - p0
    L = float(np.linalg.norm(vec))
    if L < 1e-6:
        return box(p0[0], p0[1], p0[2], r, r, r)
    m = trimesh.creation.cylinder(radius=r, height=L, sections=segs)
    z = np.array([0.0, 0.0, 1.0])
    d = vec / L
    cross = np.cross(z, d)
    dot = float(np.clip(np.dot(z, d), -1.0, 1.0))
    if np.linalg.norm(cross) > 1e-6:
        ang = np.arccos(dot)
        R = trimesh.transformations.rotation_matrix(ang, cross / np.linalg.norm(cross))
        m.apply_transform(R)
    elif dot < 0:
        R = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
        m.apply_transform(R)
    m.apply_translation(0.5 * (p0 + p1))
    return m


def build_oem_mudflaps() -> trimesh.Trimesh:
    """Toyota OEM Molded Splash Guards / Mud Flaps (4pc, PK389-35R00-P1)."""
    parts: list[trimesh.Trimesh] = []
    # Front pair right behind front tires (X=1.355m), Rear pair right behind rear tires (X=4.745m)
    for fx, z_bot, z_top in [(1.355, 0.225, 0.515), (4.745, 0.225, 0.525)]:
        h = z_top - z_bot
        zc = 0.5 * (z_bot + z_top)
        for sgn in (-1.0, 1.0):
            # Main wide mud guard blade spanning tire width |Y|=0.73..1.02
            parts.append(box(fx, sgn * 0.875, zc, 0.018, 0.290, h))
            # Outer contoured fender-flare wrap flange
            parts.append(box(fx - 0.022, sgn * 1.005, zc + 0.04, 0.048, 0.032, h * 0.72))
            # Inner wheel-liner mounting lip
            parts.append(box(fx - 0.018, sgn * 0.745, zc + 0.05, 0.042, 0.028, h * 0.65))
    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_oem_roof_rack() -> trimesh.Trimesh:
    """Toyota OEM / ARB Trailhunter Cab Roof Rack (PT970-35240).
    Roof gutter measured: X=2.05..3.45, Z=1.712, crown Z=1.787.
    """
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.96, 3.56  # 63" cab-length flat rack
    L = x1 - x0
    xc = 0.5 * (x0 + x1)
    y_rail = 0.620       # 48.8" wide side rails
    z_rail = 1.835       # low-profile 2" above roof crown (1.787m)

    # Left & Right extruded aluminum side rails + 4 drip-rail mounting feet per side
    for sgn in (-1.0, 1.0):
        parts.append(box(xc, sgn * y_rail, z_rail, L, 0.022, 0.068))
        # Upper outer grab lip
        parts.append(box(xc, sgn * (y_rail + 0.010), z_rail + 0.030, L - 0.08, 0.024, 0.014))
        for fx in (2.14, 2.58, 3.02, 3.42):
            parts.append(box(fx, sgn * (y_rail - 0.020), 1.765, 0.085, 0.042, 0.095))

    # 5 extruded slotted aluminum crossbars
    for bx in np.linspace(2.14, 3.46, 5):
        parts.append(box(float(bx), 0.0, z_rail - 0.004, 0.065, 2.0 * y_rail - 0.02, 0.028))

    # Swept front aluminum wind deflector fairing angled cleanly down toward windshield header
    fairing = box(x0 - 0.035, 0.0, z_rail - 0.022, 0.016, 2.0 * y_rail - 0.01, 0.115)
    R = trimesh.transformations.rotation_matrix(np.radians(42.0), [0, 1, 0], point=[x0 - 0.035, 0.0, z_rail - 0.022])
    fairing.apply_transform(R)
    parts.append(fairing)

    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_oem_bug_shield() -> trimesh.Trimesh:
    """Toyota OEM Hood Air Deflector / Bug Shield (PT427-35240) hugging the 2024 Tacoma hood nose."""
    parts: list[trimesh.Trimesh] = []
    # Contoured 7-segment wrap-around dark acrylic hood deflector (X=0.17..0.32, Z=1.24..1.31, |Y|<=0.68)
    ys = np.linspace(-0.67, 0.67, 9)
    for i in range(len(ys) - 1):
        y0, y1 = float(ys[i]), float(ys[i + 1])
        ym = 0.5 * (y0 + y1)
        dy = y1 - y0
        # Slight rear sweep toward fender corners following Tacoma's squared nose
        sweep_x = 0.065 * (abs(ym) / 0.67) ** 2
        xc = 0.215 + sweep_x
        zc = 1.272 - 0.018 * (abs(ym) / 0.67) ** 2
        seg = box(xc, ym, zc, 0.012, dy + 0.008, 0.078)
        # Sweep back 44 deg to deflect airflow up over windshield
        R = trimesh.transformations.rotation_matrix(np.radians(44.0), [0, 1, 0], point=[xc, ym, zc])
        seg.apply_transform(R)
        parts.append(seg)
        # Lower hood-lip mounting flange
        parts.append(box(xc - 0.016, ym, zc - 0.030, 0.045, dy + 0.006, 0.014))

    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_oem_rock_rails() -> trimesh.Trimesh:
    """Toyota OEM Rock Rails / TRD Pro & Trailhunter Sliders (PT925-35243).
    High-clearance tubular steel sliders tucked tight to rocker sill (no hanging drop steps!).
    """
    parts: list[trimesh.Trimesh] = []
    x0, x1 = 1.54, 3.48
    z_main = 0.432  # 1.65" higher ground clearance than Predator steps!
    y_inner = 0.895
    y_outer = 0.965

    for sgn in (-1.0, 1.0):
        # Inner main square/rectangular frame rail
        parts.append(box(0.5 * (x0 + x1), sgn * y_inner, z_main, x1 - x0 - 0.04, 0.052, 0.052))
        # Outer 2.25" tubular kick-out rub rail angled slightly upward (+12 deg)
        parts.append(cyl_axis([x0 + 0.10, sgn * y_outer, z_main + 0.012],
                              [x1 - 0.10, sgn * y_outer, z_main + 0.012], r=0.028, segs=22))
        # Angled front & rear kick-in legs joining outer tube to inner rail
        parts.append(cyl_axis([x0 + 0.02, sgn * y_inner, z_main],
                              [x0 + 0.12, sgn * y_outer, z_main + 0.012], r=0.026, segs=18))
        parts.append(cyl_axis([x1 - 0.02, sgn * y_inner, z_main],
                              [x1 - 0.12, sgn * y_outer, z_main + 0.012], r=0.026, segs=18))
        # 4 heavy gusseted cross-struts & frame outriggers
        for bx in (1.76, 2.26, 2.76, 3.26):
            parts.append(cyl_axis([bx, sgn * y_inner, z_main], [bx, sgn * y_outer, z_main + 0.012], r=0.022, segs=14))
            parts.append(box(bx, sgn * 0.78, z_main + 0.022, 0.055, 0.22, 0.036))

    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def build_oem_bed_extender(flipped_out: bool) -> trimesh.Trimesh:
    """Toyota OEM Tubular Aluminum Bed Extender (PT392-35240) — Stowed Inside or Flipped Out +16in."""
    parts: list[trimesh.Trimesh] = []
    # Pivot brackets at rear bed pillars X=5.16m, |Y|=0.715m
    x_piv = 5.16
    depth = 0.44  # 17.3" U-cage reach
    x_end = (x_piv + depth) if flipped_out else (x_piv - depth)
    y_side = 0.705
    z_bot, z_mid, z_top = 0.90, 1.10, 1.30
    r = 0.018

    # 3 horizontal U-bars (bottom, mid, top)
    for z in (z_bot, z_mid, z_top):
        # Left & right side arms
        for sgn in (-1.0, 1.0):
            parts.append(cyl_axis([x_piv, sgn * y_side, z], [x_end, sgn * (y_side - 0.06), z], r=r, segs=16))
        # Rear cross-bar spanning across truck width
        parts.append(cyl_axis([x_end, -(y_side - 0.06), z], [x_end, +(y_side - 0.06), z], r=r, segs=16))

    # Vertical upright stanchions (4 across rear bar + 2 at pivots)
    for yv in np.linspace(-(y_side - 0.08), +(y_side - 0.08), 4):
        parts.append(cyl_axis([x_end, float(yv), z_bot], [x_end, float(yv), z_top], r=0.016, segs=14))
    for sgn in (-1.0, 1.0):
        parts.append(cyl_axis([x_piv, sgn * y_side, z_bot], [x_piv, sgn * y_side, z_top], r=0.020, segs=14))

    out = trimesh.util.concatenate(parts)
    out.fix_normals()
    return out


def main() -> None:
    lib = Path("/srv/cfd/library")
    specs = [
        ("tac24mudflaps", "tacoma_2024_oem_mud_guards.stl", "Toyota OEM Mud Guards (4pc)", build_oem_mudflaps),
        ("tac24roofrack", "tacoma_2024_oem_trailhunter_roof_rack.stl", "Toyota OEM / ARB Trailhunter Roof Rack", build_oem_roof_rack),
        ("tac24bugshield", "tacoma_2024_oem_hood_deflector.stl", "Toyota OEM Hood Bug Shield", build_oem_bug_shield),
        ("tac24rockrails", "tacoma_2024_oem_rock_rails.stl", "Toyota OEM Rock Rails / Sliders", build_oem_rock_rails),
        ("tac24ext_in", "tacoma_2024_oem_bed_extender_stowed.stl", "Toyota OEM Bed Extender (Stowed)", lambda: build_oem_bed_extender(False)),
        ("tac24ext_out", "tacoma_2024_oem_bed_extender_flipped.stl", "Toyota OEM Bed Extender (Flipped Out)", lambda: build_oem_bed_extender(True)),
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
        print(f"Built {pid:15s}: {len(mesh.faces):6,d} tris | bounds={mesh.bounds.round(4).tolist()} -> {stl_p}", flush=True)

    # 6-panel PyVista fitment verification render!
    base_body = trimesh.load(str(lib / "tacoma2024" / "stance_body.stl"), force="mesh")
    base_rims = trimesh.load(str(lib / "tacoma2024" / "stance_rims.stl"), force="mesh")
    base_tires = trimesh.load(str(lib / "tacoma2024" / "stance_tires.stl"), force="mesh")
    airdam = trimesh.load(str(lib / "tac24airdam" / "tacoma_2024_oem_air_dam.stl"), force="mesh")

    def to_pv(tm: trimesh.Trimesh) -> pv.PolyData:
        f = np.hstack([np.full((len(tm.faces), 1), 3, dtype=np.int64), tm.faces.astype(np.int64)]).ravel()
        return pv.PolyData(tm.vertices.astype(np.float32), f)

    pv_body, pv_rims, pv_tires, pv_dam = to_pv(base_body), to_pv(base_rims), to_pv(base_tires), to_pv(airdam)
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, shape=(2, 3), window_size=(1620, 920))
    pl.set_background("#0b101b")

    panels = [
        ((0, 0), "tac24mudflaps",  (2.7, -6.2, 0.85), (2.7, 0.0, 0.70), "#f43f5e"),
        ((0, 1), "tac24roofrack",  (0.2, -3.8, 2.85), (2.7, 0.0, 1.55), "#38bdf8"),
        ((0, 2), "tac24bugshield", (-2.4, -2.2, 1.85), (0.6, 0.0, 1.15), "#f59e0b"),
        ((1, 0), "tac24rockrails", (1.4, -4.6, 0.85), (2.5, 0.0, 0.65), "#22c55e"),
        ((1, 1), "tac24ext_in",    (8.0, -3.5, 2.75), (4.4, 0.0, 1.10), "#a855f7"),
        ((1, 2), "tac24ext_out",   (8.5, -3.6, 2.45), (4.8, 0.0, 1.10), "#ec4899"),
    ]
    for (r, c), pid, pos, foc, col in panels:
        title, mesh = built[pid]
        pl.subplot(r, c)
        pl.add_mesh(pv_body, color="#cbd5e1", smooth_shading=False)
        pl.add_mesh(pv_rims, color="#94a3b8", smooth_shading=True)
        pl.add_mesh(pv_tires, color="#1e293b", smooth_shading=True)
        pl.add_mesh(pv_dam, color="#475569", smooth_shading=False)
        pl.add_mesh(to_pv(mesh), color=col, smooth_shading=False)
        pl.add_text(title, font_size=9, color="#f8fafc")
        pl.camera_position = [pos, foc, (0, 0, 1)]

    out_png = lib / "tacoma2024" / "oem_mods_batch2_fitment_6panel.png"
    pl.screenshot(str(out_png))
    pl.close()
    print("Saved 6-panel fitment check:", out_png, flush=True)


if __name__ == "__main__":
    main()
