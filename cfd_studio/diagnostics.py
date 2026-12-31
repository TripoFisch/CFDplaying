"""Zero-recompute CFD visual & diagnostic pack:
  1. 9-Slice MRI Stack (4 Horizontal Z-levels + 5 Vertical Y-cuts)
  2. 5 Toggleable 3D Smoke-Wand Streamline Rakes (incl. Under-Rack Gap Zoom)
  3. Solution Hunter (3D Local Drag Density N/m^2, 3D Wake Loss Balloons, automated Top Hotspots)
"""
from __future__ import annotations

import base64
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .acoustics import compute_proudman_acoustic_power_db
from .config import AIR_DENSITY, find_openfoam_bashrc
from .postprocess import _find_latest_cutting_planes, _find_surface_file, _render_2d_slice

FOAM_DICT_HEADER = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      diagnosticsDict;
}
"""


def _classify_multi_rig(meta: dict[str, Any]) -> tuple[bool, bool, list[dict[str, Any]]]:
    """Distinguish Highway Drafting / 3-Truck Platoon convoys from Side-by-Side Passing scenarios,
    even when crosswind yaw makes a long convoy's Y-span exceed 4.2m."""
    parts = [p for p in (meta.get("parts") or []) if p.get("bounds_min") and p.get("bounds_max")]
    bmin = meta.get("truck_bounds_min") or [0.0, -1.0, 0.0]
    bmax = meta.get("truck_bounds_max") or [5.3, 1.0, 1.9]
    L = float(bmax[0] - bmin[0])
    W = float(bmax[1] - bmin[1])
    tag_str = " ".join(f"{p.get('id','')} {p.get('slug','')} {p.get('name','')}".lower() for p in parts)
    is_drafting = ("draft" in tag_str) or ("platoon" in tag_str) or (L > 25.0 and W <= 3.8)
    is_passing = (not is_drafting) and (("pass_" in tag_str or "passing_" in tag_str) or (len(parts) >= 2 and W > 4.2 and L < 28.0))
    # Sort distinct vehicles in convoy order (frontmost X_min first)
    ordered = sorted(parts, key=lambda p: float(p["bounds_min"][0]))
    return is_drafting, is_passing, ordered


def compute_9_slice_planes(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Compute 4 Horizontal (Z) + 5 Vertical (Y) slice positions, preserving pickup defaults
    and auto-scaling proportionally for compact track cars, Class 8 semis, passing pairs & 3-truck platoons."""
    bmin = meta["truck_bounds_min"]
    bmax = meta["truck_bounds_max"]
    cx = round(0.5 * (bmin[0] + bmax[0]), 3)
    cy = round(0.5 * (bmin[1] + bmax[1]), 3)
    cz = round(0.5 * (max(0.0, bmin[2]) + bmax[2]), 3)

    L = float(bmax[0] - bmin[0])
    W = float(bmax[1] - bmin[1])
    z_top = float(bmax[2])
    H = max(0.5, z_top - max(0.0, float(bmin[2])))
    is_drafting, is_passing, convoy_parts = _classify_multi_rig(meta)
    use_scaled = (L > 7.2) or (W > 2.40) or (H > 2.45) or (H < 1.32)

    if is_drafting:
        # Highway Drafting & 3-Truck Platoon Convoy (straight 0° OR crosswind yawed!):
        # 4 horizontal plan slices show full wake & crosswind deflection across ALL trucks + 3 longitudinal vertical + 2 gap cross-sections!
        yaw_abs = abs(float(meta.get("yaw_deg", 0.0)))
        if len(convoy_parts) >= 2:
            y_v1 = round(0.5 * (convoy_parts[0]["bounds_min"][1] + convoy_parts[0]["bounds_max"][1]), 3)
            y_vlast = round(0.5 * (convoy_parts[-1]["bounds_min"][1] + convoy_parts[-1]["bounds_max"][1]), 3)
            x_g1 = round(0.5 * (convoy_parts[0]["bounds_max"][0] + convoy_parts[1]["bounds_min"][0]), 3)
            if len(convoy_parts) >= 3:
                x_g2 = round(0.5 * (convoy_parts[1]["bounds_max"][0] + convoy_parts[2]["bounds_min"][0]), 3)
                x_g2_label = f"X2 (Cross-Section): Gap 2 Between Truck 2 & Truck 3 (X={x_g2:.1f}m)"
                x_g2_short = "Cross: Gap 2 Vortex"
            else:
                x_g2 = round(float(bmax[0]) + 1.5, 3)
                x_g2_label = f"X2 (Cross-Section): Trailing Wake Behind Follower (X={x_g2:.1f}m)"
                x_g2_short = "Cross: Tail Wake"
        else:
            y_v1, y_vlast = 0.0, 0.0
            x_g1 = round(float(bmin[0]) + 24.5, 3)
            x_g2 = round(float(bmax[0]) + 1.5, 3)
            x_g2_label = f"X2 (Cross-Section): Trailing Wake (X={x_g2:.1f}m)"
            x_g2_short = "Cross: Tail Wake"

        if yaw_abs >= 2.0 and abs(y_vlast - y_v1) > 0.6:
            y_a, y_b, y_c = y_v1, cy, y_vlast
            y_la, y_lb, y_lc = (
                f"Y1: Lead Truck Plane (Y={y_a:+.2f}m)",
                f"Y2: Convoy Mid-Span Plane (Y={y_b:+.2f}m)",
                f"Y3: Tail Vehicle Plane (Y={y_c:+.2f}m)",
            )
        else:
            y_a, y_b, y_c = round(cy - 1.15, 3), cy, round(cy + 1.15, 3)
            y_la, y_lb, y_lc = (
                f"Y1: Driver-Side Convoy Edge (Y={y_a:+.2f}m)",
                f"Y2: Full-Convoy Centerline — Truck 1 → Gaps → Tail (Y={y_b:+.2f}m)",
                f"Y3: Passenger-Side Convoy Edge (Y={y_c:+.2f}m)",
            )
        return {
            "z4_wheels": {"group": "horizontal", "order": 1, "label": "Z1: Car Hood / Bumper Height Plan — Slipstream Core (Z=0.90m)", "short": "Plan: Car / Bumper", "axis": 2, "val": 0.90, "point": [cx, cy, 0.90], "normal": [0, 0, 1]},
            "z3_doors": {"group": "horizontal", "order": 2, "label": "Z2: Cab Doors / SUV Roof Plan — Crosswind Wake Shift (Z=1.75m)", "short": "Plan: Cab / SUV", "axis": 2, "val": 1.75, "point": [cx, cy, 1.75], "normal": [0, 0, 1]},
            "z2_windows": {"group": "horizontal", "order": 3, "label": "Z3: Mid-Trailer Height Plan — Convoy Wake Channel (Z=2.75m)", "short": "Plan: Mid-Trailer", "axis": 2, "val": 2.75, "point": [cx, cy, 2.75], "normal": [0, 0, 1]},
            "z1_roof": {"group": "horizontal", "order": 4, "label": "Z4: Trailer Roofline Plan — Top Shear Layer (Z=3.95m)", "short": "Plan: Trailer Roof", "axis": 2, "val": 3.95, "point": [cx, cy, 3.95], "normal": [0, 0, 1]},
            "y1_driver_outer": {"group": "vertical", "order": 1, "label": y_la, "short": "Convoy Y1", "axis": 1, "val": y_a, "point": [cx, y_a, cz], "normal": [0, 1, 0]},
            "y3_centerline": {"group": "vertical", "order": 2, "label": y_lb, "short": "Convoy Centerline", "axis": 1, "val": y_b, "point": [cx, y_b, cz], "normal": [0, 1, 0]},
            "y5_pass_outer": {"group": "vertical", "order": 3, "label": y_lc, "short": "Convoy Y3", "axis": 1, "val": y_c, "point": [cx, y_c, cz], "normal": [0, 1, 0]},
            "x1_gap1": {"group": "vertical", "order": 4, "label": f"X1 (Cross-Section): Gap 1 Vortex Core Behind Lead Semi (X={x_g1:.1f}m)", "short": "Cross: Gap 1 Vortex", "axis": 0, "val": x_g1, "point": [x_g1, cy, cz], "normal": [1, 0, 0]},
            "x2_gap2_wake": {"group": "vertical", "order": 5, "label": x_g2_label, "short": x_g2_short, "axis": 0, "val": x_g2, "point": [x_g2, cy, cz], "normal": [1, 0, 0]},
        }

    if is_passing:
        # Multi-Vehicle Passing Scenario (Semi @ Y~0, Passing Vehicle @ Y~+3.65m):
        # Heavy focus on VERTICAL slices (4 transverse highway cross-sections + 3 longitudinal lane-gap vertical cuts) + 2 key horizontal plan slices!
        y_semi = 0.0
        y_gap = round(0.5 * (float(bmin[1]) + float(bmax[1])), 3)  # ~+1.8-2.0m right in the Venturi lane gap!
        y_car = round(float(bmax[1]) - min(1.25, 0.22 * W), 3)
        x_nose = round(float(bmin[0]) + 1.2, 3)
        x_cgap = round(float(bmin[0]) + 4.8, 3)
        x_mid = round(float(bmin[0]) + 0.50 * L, 3)
        x_wake = round(float(bmax[0]) + 0.8, 3)
        return {
            "z3_doors": {
                "group": "horizontal", "order": 1,
                "label": "Z1: Passing-Car Height Plan View — Bow Wave & Venturi Gap (Z=0.90m)",
                "short": "Plan: Car Bow Wave", "axis": 2, "val": 0.90,
                "point": [cx, cy, 0.90], "normal": [0, 0, 1],
            },
            "z2_windows": {
                "group": "horizontal", "order": 2,
                "label": "Z2: Mid-Trailer & High-Roof Plan View (Z=2.20m)",
                "short": "Plan: Mid-Trailer", "axis": 2, "val": 2.20,
                "point": [cx, cy, 2.20], "normal": [0, 0, 1],
            },
            "y1_semi_center": {
                "group": "vertical", "order": 1,
                "label": "Y1: Semi-Truck Centerline (Y=0.00m)",
                "short": "Semi Centerline", "axis": 1, "val": y_semi,
                "point": [cx, y_semi, cz], "normal": [0, 1, 0],
            },
            "y2_lane_gap": {
                "group": "vertical", "order": 2,
                "label": f"Y2: Lane-Gap Venturi Channel Between Vehicles (Y=+{y_gap:.2f}m)",
                "short": "Lane-Gap Channel", "axis": 1, "val": y_gap,
                "point": [cx, y_gap, cz], "normal": [0, 1, 0],
            },
            "y3_car_center": {
                "group": "vertical", "order": 3,
                "label": f"Y3: Passing Vehicle Centerline (Y=+{y_car:.2f}m)",
                "short": "Passing Vehicle CL", "axis": 1, "val": y_car,
                "point": [cx, y_car, cz], "normal": [0, 1, 0],
            },
            "x1_bow_wave": {
                "group": "vertical", "order": 4,
                "label": f"X1 (Cross-Section): Semi Cab Bow-Wave Plane (X={x_nose:.1f}m)",
                "short": "Cross: Cab Bow Wave", "axis": 0, "val": x_nose,
                "point": [x_nose, cy, cz], "normal": [1, 0, 0],
            },
            "x2_cab_gap": {
                "group": "vertical", "order": 5,
                "label": f"X2 (Cross-Section): Semi Cab-to-Trailer Gap Jet (X={x_cgap:.1f}m)",
                "short": "Cross: Cab-Trailer Gap", "axis": 0, "val": x_cgap,
                "point": [x_cgap, cy, cz], "normal": [1, 0, 0],
            },
            "x3_mid_squeeze": {
                "group": "vertical", "order": 6,
                "label": f"X3 (Cross-Section): Mid-Trailer Venturi Squeeze (X={x_mid:.1f}m)",
                "short": "Cross: Mid Venturi", "axis": 0, "val": x_mid,
                "point": [x_mid, cy, cz], "normal": [1, 0, 0],
            },
            "x4_rear_wake": {
                "group": "vertical", "order": 7,
                "label": f"X4 (Cross-Section): Rear Trailer Wake Vortices (X={x_wake:.1f}m)",
                "short": "Cross: Trailer Wake", "axis": 0, "val": x_wake,
                "point": [x_wake, cy, cz], "normal": [1, 0, 0],
            },
        }

    if use_scaled:
        z_roof = round(max(0.35, z_top - min(0.28, 0.08 * H)), 3)
        z_win = round(0.74 * H, 3)
        z_door = round(0.50 * H, 3)
        z_wheel = round(0.20 * H, 3)
        half_w = round(0.46 * W, 3)
        y_qtr = round(0.28 * W, 3)
        y_pass_out = round(0.46 * W, 3)
    else:
        z_roof = round(max(1.92, z_top - 0.17), 3) if z_top > 1.95 else round(z_top - 0.12, 3)
        z_win = 1.52
        z_door = 1.08
        z_wheel = 0.40
        half_w = round(min(0.96, 0.45 * W), 3)
        y_qtr = 0.58
        y_pass_out = 0.88

    return {
        # 4 Horizontal (Top-Down) Z-levels
        "z1_roof": {
            "group": "horizontal",
            "order": 1,
            "label": f"Z1: Roof / Upper Fairing / Top Box (Z={z_roof:.2f}m)",
            "short": "Top: Roof & Rack",
            "axis": 2,
            "val": z_roof,
            "point": [cx, cy, z_roof],
            "normal": [0, 0, 1],
        },
        "z2_windows": {
            "group": "horizontal",
            "order": 2,
            "label": f"Z2: Upper Cabin / Trailer Mid-High (Z={z_win:.2f}m)",
            "short": "Mid-Windows",
            "axis": 2,
            "val": z_win,
            "point": [cx, cy, z_win],
            "normal": [0, 0, 1],
        },
        "z3_doors": {
            "group": "horizontal",
            "order": 3,
            "label": f"Z3: Mid Cabin Doors, Mirrors & Wake (Z={z_door:.2f}m)",
            "short": "Mid-Doors / Body",
            "axis": 2,
            "val": z_door,
            "point": [cx, cy, z_door],
            "normal": [0, 0, 1],
        },
        "z4_wheels": {
            "group": "horizontal",
            "order": 4,
            "label": f"Z4: Mid Wheels, Axles & Underbody (Z={z_wheel:.2f}m)",
            "short": "Mid-Wheels / Skirts",
            "axis": 2,
            "val": z_wheel,
            "point": [cx, cy, z_wheel],
            "normal": [0, 0, 1],
        },
        # 5 Vertical (Side) Y-cuts across the width of the vehicle
        "y1_driver_outer": {
            "group": "vertical",
            "order": 1,
            "label": f"Y1: Driver Outside Edge / Mirror (Y={-half_w:.2f}m)",
            "short": "Driver Outer",
            "axis": 1,
            "val": round(-half_w, 3),
            "point": [cx, round(-half_w, 3), cz],
            "normal": [0, 1, 0],
        },
        "y2_driver_quarter": {
            "group": "vertical",
            "order": 2,
            "label": f"Y2: Driver 1/4 Track (Y={-y_qtr:.2f}m)",
            "short": "Driver 1/4",
            "axis": 1,
            "val": round(-y_qtr, 3),
            "point": [cx, round(-y_qtr, 3), cz],
            "normal": [0, 1, 0],
        },
        "y3_centerline": {
            "group": "vertical",
            "order": 3,
            "label": "Y3: Centerline — Nose → Roof → Rear Wake (Y=0.00m)",
            "short": "Centerline",
            "axis": 1,
            "val": 0.0,
            "point": [cx, 0.0, cz],
            "normal": [0, 1, 0],
        },
        "y4_pass_quarter": {
            "group": "vertical",
            "order": 4,
            "label": f"Y4: Passenger 3/4 Track (Y=+{y_qtr:.2f}m)",
            "short": "Pass 3/4",
            "axis": 1,
            "val": round(y_qtr, 3),
            "point": [cx, round(y_qtr, 3), cz],
            "normal": [0, 1, 0],
        },
        "y5_pass_outer": {
            "group": "vertical",
            "order": 5,
            "label": f"Y5: Passenger Outside Edge (Y=+{y_pass_out:.2f}m)",
            "short": "Pass Outer",
            "axis": 1,
            "val": round(y_pass_out, 3),
            "point": [cx, round(y_pass_out, 3), cz],
            "normal": [0, 1, 0],
        },
    }


def compute_smoke_rakes(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Define 7 Full-Height Vertical + 6 Horizontal/Zone 3D smoke-wand rakes.
    Preserves exact pickup-truck coordinates for standard passenger/pickup vehicles and
    scales proportionally for compact low-slung sports cars and Class 8 semi-trucks (with or without trailer)."""
    bmin = meta.get("truck_bounds_min") or [0.0, -1.0, 0.0]
    bmax = meta.get("truck_bounds_max") or [5.3, 1.0, 1.9]
    L = float(bmax[0] - bmin[0])
    W = float(bmax[1] - bmin[1])
    z_top = float(bmax[2])
    H = max(0.5, z_top - max(0.0, float(bmin[2])))
    is_drafting, is_passing, convoy_parts = _classify_multi_rig(meta)
    use_scaled = (L > 7.2) or (W > 2.40) or (H > 2.45) or (H < 1.32) or (L < 3.6)

    if is_passing:
        # Multi-Vehicle Passing Scenario: DENSE VERTICAL STREAMER CURTAINS across semi edge, lane gap & passing car!
        x_lead = round(float(bmin[0]) - 2.4, 3)
        x_mid = round(float(bmin[0]) + 0.45 * L, 3)
        x_wake = round(float(bmax[0]) + 0.25, 3)
        y_semi_edge = 1.35
        y_gap_lo = 1.75
        y_gap_hi = 2.25
        y_car_in = round(float(bmax[1]) - min(2.15, 0.36 * W), 3)
        y_car_cl = round(float(bmax[1]) - min(1.25, 0.22 * W), 3)
        y_car_out = round(float(bmax[1]) - 0.10, 3)
        z_hi_semi = round(z_top + 0.45, 3)
        z_hi_car = round(min(z_top, 2.75), 3)
        return {
            "rake_v1_semi_cl": {"label": "V1: Semi Centerline Curtain (Y=0.0m)", "start": [x_lead, 0.0, 0.25], "end": [x_lead, 0.0, z_hi_semi], "n_points": 22},
            "rake_v2_semi_pass_edge": {"label": "V2: Semi Passing-Lane Corner (Y=+1.35m)", "start": [x_lead, y_semi_edge, 0.20], "end": [x_lead, y_semi_edge, z_hi_semi], "n_points": 26},
            "rake_v3_gap_semi_side": {"label": "V3: Lane-Gap Venturi (Semi Side, Y=+1.75m)", "start": [x_lead, y_gap_lo, 0.18], "end": [x_lead, y_gap_lo, z_hi_semi], "n_points": 26},
            "rake_v4_gap_car_side": {"label": "V4: Lane-Gap Venturi (Car Side, Y=+2.25m)", "start": [x_lead, y_gap_hi, 0.18], "end": [x_lead, y_gap_hi, z_hi_car], "n_points": 24},
            "rake_v5_car_right": {"label": f"V5: Passing Car Truck-Side Door (Y=+{y_car_in:.2f}m)", "start": [x_lead, y_car_in, 0.15], "end": [x_lead, y_car_in, z_hi_car], "n_points": 24},
            "rake_v6_car_cl": {"label": f"V6: Passing Car Centerline (Y=+{y_car_cl:.2f}m)", "start": [x_lead, y_car_cl, 0.15], "end": [x_lead, y_car_cl, z_hi_car], "n_points": 24},
            "rake_v7_car_outer": {"label": f"V7: Passing Car Outer Edge (Y=+{y_car_out:.2f}m)", "start": [x_lead, y_car_out, 0.15], "end": [x_lead, y_car_out, z_hi_car], "n_points": 20},
            "rake_v8_mid_gap_curtain": {"label": "V8: Mid-Rig Venturi Gap Vertical Curtain", "start": [x_mid, 1.95, 0.20], "end": [x_mid, 1.95, z_hi_semi], "n_points": 24, "direction": "bidirectional"},
            "rake_v9_rear_gap_wake": {"label": "V9: Rear Trailer-Corner Vertical Wake Curtain", "start": [x_wake, 1.45, 0.25], "end": [x_wake, 1.45, z_hi_semi], "n_points": 24, "direction": "bidirectional"},
            "rake_h1_car_bow": {"label": "H1: Car-Height Horizontal Bow Wave (Z=0.85m)", "start": [x_lead, -1.2, 0.85], "end": [x_lead, round(float(bmax[1]) + 0.4, 3), 0.85], "n_points": 26},
            "rake_h2_mid_trailer": {"label": "H2: Mid-Trailer Horizontal Shear (Z=2.10m)", "start": [x_lead, -1.2, 2.10], "end": [x_lead, round(float(bmax[1]) + 0.4, 3), 2.10], "n_points": 22},
            "rake_h4_bed": {"label": "H3: Rear Trailer Wake Vortex (Z=2.0m)", "start": [x_wake, -1.3, 2.0], "end": [x_wake, round(float(bmax[1]), 3), 2.0], "n_points": 22, "direction": "bidirectional"},
        }

    if is_drafting:
        # Highway Drafting & 3-Truck Platoon Convoy (0° straight OR crosswind yawed!):
        # Uses EXACT rotated per-vehicle bounds from meta["parts"] so streamers track every truck & gap cleanly!
        z_hi = round(z_top + 0.45, 3)
        yaw_deg = float(meta.get("yaw_deg", 0.0))
        if len(convoy_parts) >= 2:
            p0 = convoy_parts[0]
            p_last = convoy_parts[-1]
            x_lead = round(float(p0["bounds_min"][0]) - 2.4, 3)
            y0_c = round(0.5 * (float(p0["bounds_min"][1]) + float(p0["bounds_max"][1])), 3)
            y_all_lo = round(float(bmin[1]) - 0.8, 3)
            y_all_hi = round(float(bmax[1]) + 0.8, 3)
            x_wake = round(float(p_last["bounds_max"][0]) + 0.45, 3)
            y_last_c = round(0.5 * (float(p_last["bounds_min"][1]) + float(p_last["bounds_max"][1])), 3)
        else:
            x_lead = round(float(bmin[0]) - 2.4, 3)
            y0_c = round(0.5 * (float(bmin[1]) + float(bmax[1])), 3)
            y_all_lo, y_all_hi = round(y0_c - 1.55, 3), round(y0_c + 1.55, 3)
            x_wake = round(float(bmax[0]) + 0.45, 3)
            y_last_c = y0_c

        rakes_out: dict[str, dict[str, Any]] = {
            "rake_v1_driver_outer": {"label": f"V1: Lead Semi Left Edge (Y={y0_c - 1.28:+.2f}m)", "start": [x_lead, round(y0_c - 1.28, 3), 0.25], "end": [x_lead, round(y0_c - 1.28, 3), z_hi], "n_points": 20},
            "rake_v2_driver_quarter": {"label": f"V2: Lead Quarter-Track Left (Y={y0_c - 0.65:+.2f}m)", "start": [x_lead, round(y0_c - 0.65, 3), 0.25], "end": [x_lead, round(y0_c - 0.65, 3), z_hi], "n_points": 22},
            "rake_v3_centerline": {"label": "V3: Full-Convoy Centerline (Truck 1 → Gaps → Tail)", "start": [x_lead, y0_c, 0.20], "end": [x_lead, y0_c, round(z_hi + 0.25, 3)], "n_points": 28},
            "rake_v4_pass_quarter": {"label": f"V4: Lead Quarter-Track Right (Y={y0_c + 0.65:+.2f}m)", "start": [x_lead, round(y0_c + 0.65, 3), 0.25], "end": [x_lead, round(y0_c + 0.65, 3), z_hi], "n_points": 22},
            "rake_v5_pass_outer": {"label": f"V5: Lead Semi Right Edge (Y={y0_c + 1.28:+.2f}m)", "start": [x_lead, round(y0_c + 1.28, 3), 0.25], "end": [x_lead, round(y0_c + 1.28, 3), z_hi], "n_points": 20},
            "rake_h1_car_height": {"label": "H1: Bumper / Car-Hood Height Horizontal Sheet (Z=1.05m)", "start": [x_lead, y_all_lo if abs(yaw_deg) >= 2.0 else round(y0_c - 1.55, 3), 1.05], "end": [x_lead, y_all_hi if abs(yaw_deg) >= 2.0 else round(y0_c + 1.55, 3), 1.05], "n_points": 28},
            "rake_h2_mid_trailer": {"label": "H2: Mid-Trailer Horizontal Shear Sheet (Z=2.45m)", "start": [x_lead, y_all_lo if abs(yaw_deg) >= 2.0 else round(y0_c - 1.55, 3), 2.45], "end": [x_lead, y_all_hi if abs(yaw_deg) >= 2.0 else round(y0_c + 1.55, 3), 2.45], "n_points": 26},
            "rake_h_roofline": {"label": "H3: Convoy Roofline Overhead Ribbon (Z=4.08m)", "start": [x_lead, round(y0_c - 1.35, 3), 4.08], "end": [x_lead, round(y0_c + 1.35, 3), 4.08], "n_points": 22},
        }

        # Add dedicated gap curtains for EVERY inter-vehicle gap (Gap 1 for 2-rig; Gap 1 + Gap 2 for 3-Truck Platoon!)
        if len(convoy_parts) >= 2:
            for gi in range(len(convoy_parts) - 1):
                pa, pb = convoy_parts[gi], convoy_parts[gi + 1]
                # Rear edge of vehicle A & nose of vehicle B
                xa_rear = float(pa["bounds_max"][0])
                xb_nose = float(pb["bounds_min"][0])
                xg_mid = round(0.5 * (xa_rear + xb_nose), 3)
                ya_c = 0.5 * (float(pa["bounds_min"][1]) + float(pa["bounds_max"][1]))
                yb_c = 0.5 * (float(pb["bounds_min"][1]) + float(pb["bounds_max"][1]))
                yg_mid = round(0.5 * (ya_c + yb_c), 3)
                z_lip = round(min(float(pa["bounds_max"][2]), 4.10) + 0.05, 3)
                gnum = gi + 1
                rakes_out[f"rake_d{gnum}_roof_lip"] = {
                    "label": f"G{gnum}a: Truck {gnum} Rear Roof-Lip Shear (X={xa_rear:.1f}m)",
                    "start": [round(xa_rear, 3), round(yg_mid - 1.25, 3), z_lip],
                    "end": [round(xa_rear, 3), round(yg_mid + 1.25, 3), z_lip],
                    "n_points": 22, "direction": "bidirectional",
                }
                rakes_out[f"rake_d{gnum}_gap_v"] = {
                    "label": f"G{gnum}b: Gap {gnum} Centerline Vortex Curtain (X={xg_mid:.1f}m)",
                    "start": [xg_mid, yg_mid, 0.20],
                    "end": [xg_mid, yg_mid, 4.15],
                    "n_points": 28, "direction": "bidirectional",
                }
                rakes_out[f"rake_d{gnum}_gap_h"] = {
                    "label": f"G{gnum}c: Gap {gnum} Horizontal Wake Sheet (X={xg_mid:.1f}m, Z=1.35m)",
                    "start": [xg_mid, round(yg_mid - 1.45, 3), 1.35],
                    "end": [xg_mid, round(yg_mid + 1.45, 3), 1.35],
                    "n_points": 24, "direction": "bidirectional",
                }

        rakes_out["rake_h4_bed"] = {
            "label": f"W1: Final Trailing Wake Behind Tail Vehicle (X={x_wake:.1f}m)",
            "start": [x_wake, round(y_last_c - 1.40, 3), 1.85],
            "end": [x_wake, round(y_last_c + 1.40, 3), 1.85],
            "n_points": 24, "direction": "bidirectional",
        }
        return rakes_out

    tag_str_all = " ".join(
        f"{p.get('id','')} {p.get('slug','')} {p.get('name','')}".lower()
        for p in (meta.get("parts") or [])
    )
    is_pickup_body = any(k in tag_str_all for k in (
        "ridgeline", "tacoma", "raptor", "silverado", "gladiator",
        "f150", "f-150", "f350", "f-350", "el_camino", "el camino", "pickup",
    ))
    has_closed_topper = any(k in tag_str_all for k in (
        "camper", "topper", "shell", "softopper", "wildtop", "are/leer", "cabover rv",
    ))
    is_open_pickup = is_pickup_body and (not has_closed_topper)
    is_sprinter_or_van = ("sprinter" in tag_str_all) or ("van" in tag_str_all and L < 9.0)

    if not use_scaled:
        if is_open_pickup:
            x_bed = round(float(bmin[0]) + (0.72 * L if L > 5.7 else 0.67 * L), 3)
            z_bed = round(max(1.05, 0.76 * H) if H < 1.55 else max(1.45, 0.78 * H), 3)
            bed_rake = {
                "label": f"H6: Pickup Bed Vortex (X={x_bed:.2f}m, Z={z_bed:.2f}m)",
                "start": [x_bed, -round(0.38 * W, 3), z_bed],
                "end": [x_bed, round(0.38 * W, 3), z_bed],
                "n_points": 18,
            }
        else:
            x_tail = round(float(bmax[0]) + 0.18, 3)
            z_tail = round(0.55 * H, 3)
            y_tail = round(0.42 * W, 3)
            cy_ns = round(0.5 * (float(bmin[1]) + float(bmax[1])), 3)
            bed_rake = {
                "label": f"H6: Rear Tailgate / Bumper Wake Vortex (X={x_tail:.2f}m, Z={z_tail:.2f}m)",
                "start": [x_tail, round(cy_ns - y_tail, 3), z_tail],
                "end": [x_tail, round(cy_ns + y_tail, 3), z_tail],
                "n_points": 20,
                "direction": "bidirectional",
            }
        return {
            # 7 Full-Height Vertical Smoke Curtains (Ground Z=0.12m -> Above Roof Box Z=2.28m, ahead of front bumper)
            "rake_v1_driver_outer": {
                "label": "V1: Driver Outer (Tires / Mirror / Nerf)",
                "start": [-0.55, -0.94, 0.14],
                "end": [-0.55, -0.94, 2.22],
                "n_points": 18,
            },
            "rake_v2_driver_quarter": {
                "label": "V2: Driver 1/4 (5.7° Water Tank & Rack)",
                "start": [-0.55, -0.58, 0.14],
                "end": [-0.55, -0.58, 2.24],
                "n_points": 20,
            },
            "rake_v2a_driver_inner": {
                "label": "V2a: Driver Mid-Roof / Box Shoulder (Y=-0.30m)",
                "start": [-0.55, -0.30, 0.14],
                "end": [-0.55, -0.30, 2.26],
                "n_points": 20,
            },
            "rake_v3_centerline": {
                "label": "V3: Centerline (Ground → Hood → Box)",
                "start": [-0.55, 0.0, 0.12],
                "end": [-0.55, 0.0, 2.28],
                "n_points": 22,
            },
            "rake_v4a_pass_inner": {
                "label": "V4a: Pass Mid-Roof / Box Shoulder (Y=+0.30m)",
                "start": [-0.55, 0.30, 0.14],
                "end": [-0.55, 0.30, 2.26],
                "n_points": 20,
            },
            "rake_v4_pass_quarter": {
                "label": "V4: Pass 3/4 (Box Edge & Rack Rail)",
                "start": [-0.55, 0.58, 0.14],
                "end": [-0.55, 0.58, 2.24],
                "n_points": 20,
            },
            "rake_v5_pass_outer": {
                "label": "V5: Pass Outer (78in Awning & Tires)",
                "start": [-0.55, 0.88, 0.14],
                "end": [-0.55, 0.88, 2.22],
                "n_points": 18,
            },
            # 6 Horizontal / Zone Smoke Rakes (Underbody -> Lower Bumper/Hubs -> Mid-Grille -> Upper Doors -> Roof/Rack -> Bed Vortex)
            "rake_h1_underbody": {
                "label": "H1: Underbody, Wheels & Nerf Bars (Z=0.28m)",
                "start": [-0.55, -1.08, 0.28],
                "end": [-0.55, 1.08, 0.28],
                "n_points": 20,
            },
            "rake_h_bumper": {
                "label": "H2: Lower Bumper, Wheel Hubs & Hitch Step (Z=0.50m)",
                "start": [-0.55, -1.08, 0.50],
                "end": [-0.55, 1.08, 0.50],
                "n_points": 22,
            },
            "rake_h_grille": {
                "label": "H3: Mid-Grille, Headlights & Lower Doors (Z=0.72m)",
                "start": [-0.55, -1.08, 0.72],
                "end": [-0.55, 1.08, 0.72],
                "n_points": 22,
            },
            "rake_h2_doors": {
                "label": "H4: Upper Doors, Mirrors & Bed Rail (Z=1.08m)",
                "start": [-0.55, -1.08, 1.08],
                "end": [-0.55, 1.08, 1.08],
                "n_points": 18,
            },
            "rake_h3_rack_gaps": {
                "label": "H5: Mid-Windscreen → Roof & Rack (Z=1.44m)",
                "start": [-0.55, -0.95, 1.44],
                "end": [-0.55, 0.95, 1.44],
                "n_points": 20,
            },
            "rake_h4_bed": bed_rake,
        }

    # Proportionally scaled rakes for Class 8 semis (bobtail or 53' trailer) & compact track cars
    cy = round(0.5 * (bmin[1] + bmax[1]), 3)
    x_lead = round(float(bmin[0]) - max(0.50, min(2.4, 0.12 * L)), 3)
    y_out = round(0.47 * W, 3)
    y_qtr = round(0.29 * W, 3)
    y_in = round(0.14 * W, 3)
    y_hspan = round(0.56 * W, 3)
    z_lo = round(max(0.08, 0.06 * H), 3)
    z_hi = round(1.18 * H, 3)

    z_h1 = round(max(0.10, 0.14 * H), 3)
    z_h2 = round(0.27 * H, 3)
    z_h3 = round(0.42 * H, 3)
    z_h4 = round(0.64 * H, 3)
    z_h5 = round(0.86 * H, 3)

    # H6 Wake / Bed Rake:
    # - For 18-wheelers with trailer (L > 10m): start right behind the back of the trailer in the middle!
    # - For bobtail semi tractors (H > 2.35m and NOT a closed van like Sprinter): start behind cab / fifth-wheel.
    # - For all closed-roof cars, Porsches, Sprinter vans & track cars: start right behind the rear bumper/tailgate!
    if L > 10.0:
        x_wake = round(float(bmax[0]) + 0.18, 3)
        z_wake = round(0.52 * H, 3)
        y_wake = round(0.45 * W, 3)
        h6_label = f"H6: Rear Trailer Wake Vortex (X={x_wake:.1f}m, Z={z_wake:.2f}m)"
        h6_dir = "bidirectional"
    elif H > 2.35 and not is_sprinter_or_van:
        x_wake = round(float(bmin[0]) + 0.68 * L, 3)
        z_wake = round(0.52 * H, 3)
        y_wake = round(0.42 * W, 3)
        h6_label = f"H6: Behind-Cab / Fifth-Wheel Wake (Z={z_wake:.2f}m)"
        h6_dir = "forward"
    else:
        x_wake = round(float(bmax[0]) + 0.18, 3)
        z_wake = round(0.55 * H, 3)
        y_wake = round(0.42 * W, 3)
        h6_label = f"H6: Rear Bumper / Tail Wake Vortex (X={x_wake:.2f}m, Z={z_wake:.2f}m)"
        h6_dir = "bidirectional"

    return {
        "rake_v1_driver_outer": {
            "label": f"V1: Driver Outer (Y={cy - y_out:.2f}m)",
            "start": [x_lead, round(cy - y_out, 3), z_lo],
            "end": [x_lead, round(cy - y_out, 3), round(z_hi - 0.04 * H, 3)],
            "n_points": 20,
        },
        "rake_v2_driver_quarter": {
            "label": f"V2: Driver 1/4 (Y={cy - y_qtr:.2f}m)",
            "start": [x_lead, round(cy - y_qtr, 3), z_lo],
            "end": [x_lead, round(cy - y_qtr, 3), round(z_hi - 0.02 * H, 3)],
            "n_points": 22,
        },
        "rake_v2a_driver_inner": {
            "label": f"V2a: Driver Mid-Roof Shoulder (Y={cy - y_in:.2f}m)",
            "start": [x_lead, round(cy - y_in, 3), z_lo],
            "end": [x_lead, round(cy - y_in, 3), z_hi],
            "n_points": 22,
        },
        "rake_v3_centerline": {
            "label": f"V3: Centerline (Ground → Roof → Wake, Z≤{z_hi:.1f}m)",
            "start": [x_lead, cy, z_lo],
            "end": [x_lead, cy, round(z_hi + 0.04 * H, 3)],
            "n_points": 24,
        },
        "rake_v4a_pass_inner": {
            "label": f"V4a: Pass Mid-Roof Shoulder (Y={cy + y_in:.2f}m)",
            "start": [x_lead, round(cy + y_in, 3), z_lo],
            "end": [x_lead, round(cy + y_in, 3), z_hi],
            "n_points": 22,
        },
        "rake_v4_pass_quarter": {
            "label": f"V4: Pass 3/4 (Y={cy + y_qtr:.2f}m)",
            "start": [x_lead, round(cy + y_qtr, 3), z_lo],
            "end": [x_lead, round(cy + y_qtr, 3), round(z_hi - 0.02 * H, 3)],
            "n_points": 22,
        },
        "rake_v5_pass_outer": {
            "label": f"V5: Pass Outer (Y={cy + y_out:.2f}m)",
            "start": [x_lead, round(cy + y_out, 3), z_lo],
            "end": [x_lead, round(cy + y_out, 3), round(z_hi - 0.04 * H, 3)],
            "n_points": 20,
        },
        "rake_h1_underbody": {
            "label": f"H1: Underbody, Axles & Tires (Z={z_h1:.2f}m)",
            "start": [x_lead, round(cy - y_hspan, 3), z_h1],
            "end": [x_lead, round(cy + y_hspan, 3), z_h1],
            "n_points": 20,
        },
        "rake_h_bumper": {
            "label": f"H2: Bumper, Hubs & Lower Skirts (Z={z_h2:.2f}m)",
            "start": [x_lead, round(cy - y_hspan, 3), z_h2],
            "end": [x_lead, round(cy + y_hspan, 3), z_h2],
            "n_points": 22,
        },
        "rake_h_grille": {
            "label": f"H3: Mid-Grille & Lower Side Body (Z={z_h3:.2f}m)",
            "start": [x_lead, round(cy - y_hspan, 3), z_h3],
            "end": [x_lead, round(cy + y_hspan, 3), z_h3],
            "n_points": 22,
        },
        "rake_h2_doors": {
            "label": f"H4: Cab Doors, Mirrors & Trailer Mid (Z={z_h4:.2f}m)",
            "start": [x_lead, round(cy - y_hspan, 3), z_h4],
            "end": [x_lead, round(cy + y_hspan, 3), z_h4],
            "n_points": 18,
        },
        "rake_h3_rack_gaps": {
            "label": f"H5: Upper Windshield → Cab/Trailer Roof (Z={z_h5:.2f}m)",
            "start": [x_lead, round(cy - 0.50 * W, 3), z_h5],
            "end": [x_lead, round(cy + 0.50 * W, 3), z_h5],
            "n_points": 20,
        },
        "rake_h4_bed": {
            "label": h6_label,
            "start": [x_wake, round(cy - y_wake, 3), z_wake],
            "end": [x_wake, round(cy + y_wake, 3), z_wake],
            "n_points": 20,
            "direction": h6_dir,
        },
    }


def run_zero_recompute_diagnostics(case_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Run OpenFOAM postProcess (multiSlice + streamlines + wake iso-surface) on an already-solved case."""
    bashrc = find_openfoam_bashrc()
    if not bashrc:
        raise RuntimeError("OpenFOAM not installed")

    n_cores = int(meta.get("n_cores", 16))
    is_parallel = (case_dir / "processor0").exists()
    # Count actual processor dirs in case it differs
    if is_parallel:
        n_cores = len(list(case_dir.glob("processor*")))
    solver = "pimpleFoam" if meta.get("transient") else "simpleFoam"
    speed_ms = float(meta.get("speed_ms", 31.29))
    speed_mph = float(meta.get("speed_mph", 70.0))

    slices = compute_9_slice_planes(meta)
    rakes = compute_smoke_rakes(meta)

    # 1. Run 3 isolated OpenFOAM postProcess dicts (Slices, Wake Balloon, Streamlines)
    #    so an issue in any single functionObject never blocks the other two.
    slice_blocks = []
    for sname, sinfo in slices.items():
        px, py, pz = sinfo["point"]
        nx, ny, nz = sinfo["normal"]
        slice_blocks.append(
            f"""            {sname}
            {{
                type        cuttingPlane;
                planeType   pointAndNormal;
                pointAndNormalDict
                {{
                    point   ({px} {py} {pz});
                    normal  ({nx} {ny} {nz});
                }}
                interpolate true;
            }}"""
        )

    slices_dict = FOAM_DICT_HEADER + f"""
functions
{{
    multiSlices
    {{
        type            surfaces;
        libs            (sampling);
        surfaceFormat   vtk;
        fields          (p U k omega);
        interpolationScheme cellPoint;
        surfaces
        (
{chr(10).join(slice_blocks)}
        );
    }}
}}
"""

    # Incompressible kinematic total pressure: pTotal = p + 0.5*|U|^2
    # Freestream pTotal = 0.5*U_inf^2; 45% energy-loss wake boundary = 0.55 * 0.5 * U_inf^2
    p_tot_iso_val = round(0.5 * (speed_ms ** 2) * 0.55, 3)

    bmin_w = meta["truck_bounds_min"]
    bmax_w = meta["truck_bounds_max"]
    Lw = float(bmax_w[0] - bmin_w[0])
    Ww = float(bmax_w[1] - bmin_w[1])
    Hw = max(0.5, float(bmax_w[2]) - max(0.0, float(bmin_w[2])))
    wb_xmin = round(float(bmin_w[0]) - max(0.5, 0.12 * Lw), 2)
    wb_xmax = round(float(bmax_w[0]) + max(3.5, 0.65 * Lw), 2)
    wb_ymin = round(float(bmin_w[1]) - max(1.1, 0.65 * Ww), 2)
    wb_ymax = round(float(bmax_w[1]) + max(1.1, 0.65 * Ww), 2)
    wb_zmax = round(float(bmax_w[2]) + max(1.0, 0.45 * Hw), 2)

    wake_dict = FOAM_DICT_HEADER + f"""
functions
{{
    totalPressureField
    {{
        type            pressure;
        libs            (fieldFunctionObjects);
        mode            total;
        result          pTotal;
        U               U;
        p               p;
        rho             rhoInf;
        rhoInf          1.0;
        pRef            0.0;
    }}

    wakeBalloon
    {{
        type            surfaces;
        libs            (sampling);
        surfaceFormat   vtk;
        fields          (U p);
        interpolationScheme cellPoint;
        surfaces
        (
            wake_loss_iso
            {{
                type        isoSurface;
                isoField    pTotal;
                isoValue    {p_tot_iso_val};
                interpolate true;
                bounds      ({wb_xmin} {wb_ymin} 0.08) ({wb_xmax} {wb_ymax} {wb_zmax});
            }}
        );
    }}
}}
"""

    stream_lifetime = 55000 if Lw > 55.0 else (32000 if Lw > 25.0 else (12000 if Lw > 10.0 else 5000))
    stream_blocks = []
    for rname, rinfo in rakes.items():
        s0 = rinfo["start"]
        s1 = rinfo["end"]
        sdir = rinfo.get("direction", "forward")
        stream_blocks.append(
            f"""    {rname}
    {{
        type            streamLine;
        libs            (fieldFunctionObjects);
        setFormat       vtk;
        U               U;
        fields          (U p);
        lifeTime        {stream_lifetime};
        nSubCycle       5;
        cloud           {rname}Cloud;
        direction       {sdir};
        seedSampleSet
        {{
            type        uniform;
            axis        distance;
            start       ({s0[0]} {s0[1]} {s0[2]});
            end         ({s1[0]} {s1[1]} {s1[2]});
            nPoints     {rinfo['n_points']};
        }}
    }}"""
        )

    streams_dict = FOAM_DICT_HEADER + f"""
functions
{{
{chr(10).join(stream_blocks)}
}}
"""

    logs: list[str] = []
    for dname, content in [
        ("diagnosticsSlicesDict", slices_dict),
        ("diagnosticsWakeDict", wake_dict),
        ("diagnosticsStreamsDict", streams_dict),
    ]:
        (case_dir / "system" / dname).write_text(content, encoding="utf-8", newline="\n")
        if is_parallel:
            cmd = (
                f'source "{bashrc}" && cd "{case_dir}" && '
                f'mpirun --allow-run-as-root --use-hwthread-cpus --oversubscribe -np {n_cores} '
                f'{solver} -postProcess -parallel -dict system/{dname} -latestTime </dev/null'
            )
        else:
            cmd = f'source "{bashrc}" && cd "{case_dir}" && {solver} -postProcess -dict system/{dname} -latestTime'
        res = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=300)
        logs.append(f"=== {dname} (rc={res.returncode}) ===\n{res.stdout}\n{res.stderr}\n")

    (case_dir / "log.diagnostics").write_text("\n".join(logs), encoding="utf-8")

    # 2. Render 2D MRI Slice Gallery (Velocity + Cp + Noise for all 9 slices)
    import pyvista as pv

    ms_root = case_dir / "postProcessing" / "multiSlices"
    ms_time_dir = None
    if ms_root.exists():
        tdirs = sorted(
            [d for d in ms_root.iterdir() if d.is_dir()],
            key=lambda d: float(d.name) if d.name.replace(".", "", 1).isdigit() else 0.0,
        )
        if tdirs:
            ms_time_dir = tdirs[-1]

    cp_dir = _find_latest_cutting_planes(case_dir)
    surf_vtk_ref = _find_surface_file(cp_dir, "truck_surface") if cp_dir else None

    bmin = meta["truck_bounds_min"]
    bmax = meta["truck_bounds_max"]
    L = float(meta["truck_length_m"])
    W = float(meta["truck_width_m"])
    H = float(meta["truck_height_m"])
    dom_zmin = float(meta["domain_bounds"]["min"][2])
    xlim_side = (bmin[0] - 0.55 * L, bmax[0] + 1.15 * L)
    ylim_side = (dom_zmin, bmax[2] + 0.85 * H)
    xlim_top = (bmin[0] - 0.35 * L, bmax[0] + 0.85 * L)
    ylim_top = (bmin[1] - 0.65 * W, bmax[1] + 0.65 * W)

    slices_dir = case_dir / "renders" / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)
    rendered_slices: dict[str, dict[str, Any]] = {}

    if ms_time_dir:
        # Load truck_surface.vtp ONCE in memory instead of 27 separate disk reads!
        surf_mesh_ref = pv.read(str(surf_vtk_ref)) if (surf_vtk_ref and surf_vtk_ref.exists()) else None

        for sname, sinfo in slices.items():
            vtp = _find_surface_file(ms_time_dir, sname)
            if not vtp:
                continue
            m = pv.read(str(vtp))
            if m.n_points < 3:
                continue
            m_tri = m.triangulate()
            is_horiz = sinfo["group"] == "horizontal"
            is_cross = int(sinfo.get("axis", 1)) == 0
            if is_horiz:
                axis_h, axis_v = 0, 1
                xlim, ylim = xlim_top, ylim_top
                xlabel, ylabel = "X [m]", "Y [m]"
            elif is_cross:
                axis_h, axis_v = 1, 2
                xlim = (round(float(bmin[1]) - 2.2, 2), round(float(bmax[1]) + 2.2, 2))
                ylim = (0.0, round(float(bmax[2]) + 2.0, 2))
                xlabel, ylabel = "Y [m] (Semi Right ← Lane Gap → Passing Left)", "Z [m]"
            else:
                axis_h, axis_v = 0, 2
                xlim, ylim = xlim_side, ylim_side
                xlabel, ylabel = "X [m]", "Z [m]"
            files_map: dict[str, str] = {}

            # Pre-slice white silhouette ONCE per plane and reuse across Velocity, Cp & Noise
            outline_pts = None
            if surf_mesh_ref is not None:
                try:
                    normal = [0.0, 0.0, 0.0]
                    origin = [0.0, 0.0, 0.0]
                    normal[sinfo["axis"]] = 1.0
                    origin[sinfo["axis"]] = float(sinfo["val"])
                    sl = surf_mesh_ref.slice(normal=normal, origin=origin)
                    if sl.n_points > 0:
                        outline_pts = sl.points[:, [axis_h, axis_v]]
                except Exception:
                    pass

            if "U" in m.array_names:
                u_mag = np.linalg.norm(np.asarray(m["U"], dtype=np.float64), axis=1)
                fn = f"{sname}_u_mag.png"
                if _render_2d_slice(
                    vtp, axis_h, axis_v, u_mag,
                    f"{sinfo['label']} — Velocity ({speed_mph:.0f} mph)",
                    "Velocity |U| [m/s]", "turbo", 0.0, speed_ms * 1.45,
                    slices_dir / fn, xlim=xlim, ylim=ylim,
                    xlabel=xlabel, ylabel=ylabel,
                    preloaded_mesh=m, preloaded_tri=m_tri, precomputed_outline_pts=outline_pts,
                ):
                    files_map["u_mag"] = f"slices/{fn}"

            if "p" in m.array_names:
                cp_vals = np.asarray(m["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
                fn = f"{sname}_cp.png"
                if _render_2d_slice(
                    vtp, axis_h, axis_v, cp_vals,
                    f"{sinfo['label']} — Pressure Cp ({speed_mph:.0f} mph)",
                    "Pressure Coeff Cp [-]", "RdBu_r", -0.75, 0.75,
                    slices_dir / fn, xlim=xlim, ylim=ylim,
                    xlabel=xlabel, ylabel=ylabel,
                    preloaded_mesh=m, preloaded_tri=m_tri, precomputed_outline_pts=outline_pts,
                ):
                    files_map["cp"] = f"slices/{fn}"

            if "k" in m.array_names and "omega" in m.array_names:
                lw_db = compute_proudman_acoustic_power_db(
                    np.asarray(m["k"], dtype=np.float64),
                    np.asarray(m["omega"], dtype=np.float64),
                )
                vmax_db = max(65.0, float(np.percentile(lw_db, 99.5)))
                vmin_db = max(0.0, vmax_db - 45.0)
                fn = f"{sname}_noise_db.png"
                if _render_2d_slice(
                    vtp, axis_h, axis_v, lw_db,
                    f"{sinfo['label']} — Broadband Wind Noise ({speed_mph:.0f} mph)",
                    "Acoustic Power Level Lw [dB]", "inferno", vmin_db, vmax_db,
                    slices_dir / fn, xlim=xlim, ylim=ylim,
                    xlabel=xlabel, ylabel=ylabel,
                    preloaded_mesh=m, preloaded_tri=m_tri, precomputed_outline_pts=outline_pts,
                ):
                    files_map["noise_db"] = f"slices/{fn}"

            rendered_slices[sname] = {**sinfo, "images": files_map}

    # 3. Extract 3D Streamlines into compact JSON for Three.js WebGL
    streamlines_out = _extract_streamlines_json(case_dir, rakes, speed_ms, meta=meta)
    (case_dir / "streamlines_3d.json").write_text(json.dumps(streamlines_out), encoding="utf-8")

    # 4. Run Solution Hunter Hotspot Diagnosis
    hunter = build_solution_hunter_report(case_dir, meta, surf_vtk_ref)
    (case_dir / "solution_hunter.json").write_text(json.dumps(hunter, indent=2), encoding="utf-8")

    summary = {
        "available": True,
        "slices": rendered_slices,
        "streamlines_rakes": {k: {"label": v["label"], "n_lines": len(v["lines"])} for k, v in streamlines_out.get("rakes", {}).items()},
        "has_wake_balloon": find_wake_balloon_vtp(case_dir) is not None,
        "solution_hunter": hunter,
    }
    (case_dir / "diagnostics_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _extract_streamlines_json(
    case_dir: Path,
    rakes: dict[str, dict[str, Any]],
    speed_ms: float,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read OpenFOAM streamLine VTK polylines and convert into compact speed-colored 3D line segments."""
    import pyvista as pv

    if meta and meta.get("truck_bounds_min") and meta.get("truck_bounds_max"):
        bm0 = meta["truck_bounds_min"]
        bm1 = meta["truck_bounds_max"]
        L_m = float(bm1[0] - bm0[0])
        x_clip_lo = float(bm0[0]) - max(1.5, min(4.0, 0.25 * L_m))
        x_clip_hi = float(bm1[0]) + max(4.0, 0.65 * L_m)
    else:
        x_clip_lo, x_clip_hi = -1.5, 9.2

    cmap = plt.get_cmap("turbo")
    vmax = speed_ms * 1.45
    out_rakes: dict[str, Any] = {}

    for rname, rinfo in rakes.items():
        r_root = case_dir / "postProcessing" / "sets" / rname
        if not r_root.exists():
            r_root = case_dir / "postProcessing" / rname
        if not r_root.exists():
            continue

        # Find latest VTK polyline file inside r_root
        vtk_files = sorted(list(r_root.rglob("*.vtk")) + list(r_root.rglob("*.vtp")))
        if not vtk_files:
            continue
        mesh = pv.read(str(vtk_files[-1]))
        if mesh.n_points < 2:
            continue

        pts = np.asarray(mesh.points, dtype=np.float64)
        if "U" in mesh.point_data:
            u_mag = np.linalg.norm(np.asarray(mesh.point_data["U"], dtype=np.float64), axis=1)
        else:
            u_mag = np.full(len(pts), speed_ms, dtype=np.float64)

        lines_data = []
        raw_lines = np.asarray(mesh.lines, dtype=np.int64)
        idx = 0
        while idx < len(raw_lines):
            count = int(raw_lines[idx])
            pt_ids = raw_lines[idx + 1 : idx + 1 + count]
            idx += 1 + count
            if count < 4:
                continue
            # Subsample densely integrated OpenFOAM streamlines (more points on 70-125m 3-truck convoys!)
            target_pts = 140 if (meta and float(meta["truck_bounds_max"][0] - meta["truck_bounds_min"][0]) > 50.0) else (110 if (meta and float(meta["truck_bounds_max"][0] - meta["truck_bounds_min"][0]) > 25.0) else 75)
            step = max(1, count // target_pts)
            sel = pt_ids[::step]
            if sel[-1] != pt_ids[-1]:
                sel = np.append(sel, pt_ids[-1])
            l_pts = pts[sel]
            # Clip very far downstream tail proportionally so streamers stay centered around vehicle + wake
            keep = (l_pts[:, 0] >= x_clip_lo) & (l_pts[:, 0] <= x_clip_hi)
            if keep.sum() < 3:
                continue
            l_pts = l_pts[keep]
            l_u = u_mag[sel][keep]
            norm = np.clip(l_u / max(vmax, 1e-6), 0.0, 1.0)
            rgb = np.clip(cmap(norm)[:, :3] * 255.0, 0, 255).astype(np.uint8)
            lines_data.append(
                {
                    "pts": np.round(l_pts, 3).ravel().tolist(),
                    "rgb": rgb.ravel().tolist(),
                }
            )

        out_rakes[rname] = {"label": rinfo["label"], "lines": lines_data}

    stops_rgba = cmap(np.linspace(0.0, 1.0, 9))
    cmap_stops = ["#{:02x}{:02x}{:02x}".format(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)) for c in stops_rgba]
    return {"rakes": out_rakes, "vmin": 0.0, "vmax": round(vmax, 2), "unit": "m/s", "cmap_stops": cmap_stops}


def find_wake_balloon_vtp(case_dir: Path) -> Path | None:
    wb_root = case_dir / "postProcessing" / "wakeBalloon"
    if not wb_root.exists():
        return None
    files = sorted(list(wb_root.rglob("wake_loss_iso.vt*")))
    return files[-1] if files else None


def find_multislice_vtp(case_dir: Path, slice_name: str) -> Path | None:
    ms_root = case_dir / "postProcessing" / "multiSlices"
    if not ms_root.exists():
        return None
    tdirs = sorted(
        [d for d in ms_root.iterdir() if d.is_dir()],
        key=lambda d: float(d.name) if d.name.replace(".", "", 1).isdigit() else 0.0,
    )
    if not tdirs:
        return None
    return _find_surface_file(tdirs[-1], slice_name)


def extract_wake_balloon_payload(case_dir: Path) -> dict[str, Any]:
    """Extract 3D Total-Pressure Loss iso-surface ('Drag Wake Balloon') for Three.js WebGL."""
    import pyvista as pv

    vtp = find_wake_balloon_vtp(case_dir)
    if not vtp:
        raise FileNotFoundError("Wake balloon iso-surface not generated yet")
    mesh = pv.read(str(vtp))
    tri = mesh.extract_surface().triangulate() if not isinstance(mesh, pv.PolyData) else mesh.triangulate()
    if tri.n_cells > 90_000:
        try:
            tri = tri.decimate_pro(min(0.85, 1.0 - 75_000.0 / tri.n_cells), preserve_topology=False)
        except Exception:
            pass
    pts = np.asarray(tri.points, dtype=np.float32)
    indices = np.asarray(tri.faces, dtype=np.int64).reshape(-1, 4)[:, 1:4].astype(np.uint32).ravel()
    rgb = np.full((len(pts), 3), [168, 85, 247], dtype=np.uint8)  # vivid translucent purple wake cloud
    return {
        "surface": "wake_balloon",
        "label": "Total Pressure Loss Wake (Cp_total = -0.35)",
        "n_vertices": int(len(pts)),
        "n_triangles": int(len(indices) // 3),
        "positions_b64": base64.b64encode(pts.tobytes()).decode("ascii"),
        "indices_b64": base64.b64encode(indices.tobytes()).decode("ascii"),
        "colors_b64": base64.b64encode(rgb.tobytes()).decode("ascii"),
    }


def compute_surface_drag_density_pa(tri_pv) -> np.ndarray:
    """Compute local streamwise pressure drag density d_x = (p * rho) * n_x [N/m^2] at each vertex.
    Positive (red) = pushing backward (creating drag); Negative (blue) = forward suction thrust.
    Note: OpenFOAM surface normals point outward from fluid or body; verify sign against overall drag!
    """
    with_n = tri_pv.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=False)
    normals = np.asarray(with_n.point_data["Normals"], dtype=np.float64)
    p_pa = np.asarray(tri_pv.point_data["p"], dtype=np.float64) * AIR_DENSITY
    # Check sign: high positive pressure on front bumper (min X) should yield POSITIVE drag density!
    pts = np.asarray(tri_pv.points, dtype=np.float64)
    front_mask = pts[:, 0] < (pts[:, 0].min() + 0.35)
    raw_dx = p_pa * normals[:, 0]
    if front_mask.any() and float(np.mean(raw_dx[front_mask])) < 0:
        raw_dx = -raw_dx
    return raw_dx


def _part_specific_guidance(part_name: str, subzone: str) -> str:
    """Return genuinely tailored aerodynamic guidance for the actual mounted accessory."""
    n = part_name.lower()
    if "sunroof" in n or "moonroof" in n:
        return "Acrylic visor sits directly in accelerated windshield-to-roof transition flow — check Detailed 2x / side-view Cp slices to see whether it trips separation or reattaches smoothly downstream."
    if "hood" in n or "bug" in n:
        return "Upright hood deflector kicks boundary-layer air upward into a detached bubble (deflects bugs, but adds ~0.5–0.9 MPG pressure drag at 70 mph)."
    if "tonneau" in n:
        return "Hard tonneau cover seals the pickup bed vortex cleanly — residual drag here is minor hinge-gap or tailgate-lip separation."
    if "fiberglass" in n or "are" in n or "leer" in n:
        return "Smooth cab-height topper streamlines bed flow — high drag density at the rear corner/trailing edge is normal base-wake suction; a subtle rear lip spoiler or tighter cab-to-cap seal can trim it further."
    if "milesrunner" in n or "flated" in n:
        return "Rounded inflatable drop-stitch shell transitions airflow smoothly over the bed — hotspot marks local shoulder/rear-corner wake separation or cab-gap transition."
    if "wildtop" in n:
        return "Exposed external overhead rack bars and sharp canvas corners sit in fast roof-level air — smoothing the leading rack bar or running closed sides vs. Safari Mode significantly shifts this wake."
    if "gaia" in n or "camper" in n:
        return "Cab-over camper nose & side shoulders create high-altitude stagnation and wake — check the cab-to-camper roof gap and keep leading edges smoothly faired."
    if "wedge rtt" in n:
        return "Clamshell wedge RTT drag depends strongly on height above the cab — tucking the tent low behind the cab (12.5\" rack) cuts drag dramatically vs. mounting cab-over (24.5\")."
    if "soft-shell" in n or "softshell" in n:
        return "Tall boxy soft-shell RTT + top ladder creates strong bluff-body separation — lowering the mounting rack or switching to a slim aluminum wedge cuts ~2–3 MPG at 70 mph."
    if "trukd" in n or "vantech" in n:
        return "Bare bed-rack crossbars and tall uprights slice directly through the cab-to-bed shear layer — capping open holes, fairing the bars, or mounting a low wedge tent/tonneau cuts vortex drag."
    if "cleaver" in n or "roof rack" in n:
        return "Roof rack leading fairing, side rails, and open T-slots sit in the fastest airflow on the truck — sealing open T-slots and the fairing-to-roof gap cuts both drag and high-pitched whistling."
    if "crossbar" in n or "roof rail" in n:
        return "Factory aero crossbars sit cleanly in roof flow — remove crossbars when unused or keep channels capped to minimize whistle and minor drag."
    if "basket" in n:
        return "Open tubular roof basket creates heavy bluff-body turbulence and loud roof wind roar even when empty — remove when not hauling gear or move cargo to a rear hitch carrier."
    if "grandtour" in n or "cargo box" in n:
        return "Streamlined roof box nose / tail interaction with upstream rack fairing — sliding the box slightly fore/aft or sealing the fairing gap helps guide airflow smoothly over the lid."
    if "awning" in n:
        return "Blunt rectangular awning front face creates strong side-roof separation — adding a tapered nose cone or tucking behind upstream shelter cuts drag significantly."
    if "water tank" in n:
        return "High-mounted water tank sits in upper-side shear flow — test straight vs. angled alignment or lower bed mounting to reduce both drag and CG height."
    if "ditch light" in n:
        return "Square LED pods sit right in the fastest accelerating A-pillar / windshield-corner airflow — compact flush/low-profile pods or hood-tucked mounts trim this wake."
    if "bull bar" in n:
        return "Tubular front bull bar & skid plate sit directly in freestream stagnation — keep tube profile tight to the grille to avoid disturbing front bumper air curtains."
    if "bike" in n:
        return "Mountain bike tires and wide handlebars poke outside the tailgate wake into fast side airflow — turning/lowering bars or tucking bikes tighter reduces rear drag."
    if "hitch cargo" in n:
        return "Hitch cargo carrier sits inside the tailgate's low-pressure wake (minimal highway drag penalty vs. roof baskets) — keep tall totes below tailgate height for cleanest flow."
    if "rain guard" in n or "vent visor" in n:
        return "Window vent visors sit in the A-pillar and mirror shear layer — low-profile in-channel designs keep side-window wind noise and drag minimal."
    if "mud flap" in n or "splash guard" in n:
        return "Wheel-arch mud flaps catch lower tire-spray airflow while partially shielding rear tire wake — net drag impact is small."
    if "nerf" in n or "step" in n:
        return "Round rocker side steps sit in lower-body shear and front-wheel wake — compare with vs. without steps in Multi-Compare."
    if "extender" in n:
        return "Bed extender tubes disrupt open-bed recirculation — stowed inside acts like a gentle rear-bed baffle."
    return f"High local pressure drag on {part_name} ({subzone}) — inspect adjacent Side & Top-Down slices in 3D to see local separation and wake."


def _classify_zone(pos: list[float], meta: dict[str, Any]) -> tuple[str, str]:
    """Map a 3D (x, y, z) hotspot coordinate accurately to the ACTUAL mounted part or Base Ridgeline body zone."""
    x, y, z = pos
    side_tag = "Driver Side" if y < -0.18 else ("Passenger Side" if y > 0.18 else "Center")

    # 1. Check all actually mounted MOD parts in this run's case_meta.json first!
    best_mod = None
    best_dist = 0.11  # within 11 cm of a mounted mod part's bounding box
    for p in (meta.get("parts") or []):
        if p.get("role") != "mod":
            continue
        b0 = p.get("bounds_min")
        b1 = p.get("bounds_max")
        if not b0 or not b1:
            continue
        # Signed distance to part's 3D AABB (0 if inside)
        dx = max(b0[0] - x, 0.0, x - b1[0])
        dy = max(b0[1] - y, 0.0, y - b1[1])
        dz = max(b0[2] - z, 0.0, z - b1[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < best_dist:
            best_dist = dist
            best_mod = p

    if best_mod is not None:
        b0 = best_mod["bounds_min"]
        b1 = best_mod["bounds_max"]
        span_x = max(b1[0] - b0[0], 0.05)
        fx = (x - b0[0]) / span_x
        if fx < 0.28:
            subzone = "Leading Edge / Front"
        elif fx > 0.72:
            subzone = "Trailing Edge / Rear"
        else:
            subzone = "Mid / Side Section"
        pname = best_mod["name"]
        label = f"{pname} — {subzone} ({side_tag})"
        return label, _part_specific_guidance(pname, subzone)

    # 2. Otherwise accurately classify the Base Honda Ridgeline body/wheel zone!
    if x < 0.75:
        return (
            f"Base Truck — Front Bumper / Grille ({side_tag})",
            "Baseline OEM front stagnation pressure on the Ridgeline nose (not caused by aftermarket add-ons).",
        )
    if 0.55 <= x <= 1.48 and abs(y) > 0.68 and z < 0.88:
        return (
            f"Base Truck — Front Wheel Arch & Tire Wake ({side_tag})",
            "Front wheel-well separation and tire-shoulder wake — wider tires or lift kits directly amplify drag in this zone.",
        )
    if 1.35 <= x <= 2.15 and abs(y) > 0.72 and 1.05 <= z <= 1.65:
        return (
            f"Base Truck — Side Mirror & A-Pillar Wake ({side_tag})",
            "High-speed airflow wrapping around the A-pillar and OEM side mirror housing — a primary baseline source of cabin wind noise.",
        )
    if 1.45 <= x <= 2.45 and z >= 1.62:
        return (
            f"Base Truck — Windshield Header / Front Roof ({side_tag})",
            "Fast flow acceleration over the top of the windshield onto the cab roof — any roof fairing or visor sits directly in this peak-velocity zone.",
        )
    if 2.45 < x <= 3.60 and z >= 1.62:
        return (
            f"Base Truck — Cab Roof / Rear Drop-Off ({side_tag})",
            "Roof boundary layer separating off the rear cab edge into the bed/topper gap.",
        )
    if 3.65 <= x <= 4.60 and abs(y) > 0.68 and z < 0.88:
        return (
            f"Base Truck — Rear Wheel Arch & Tire Wake ({side_tag})",
            "Rear tire and wheel-arch turbulence along the quarter panel.",
        )
    if x > 3.55 and z >= 1.10:
        return (
            f"Base Truck — Bed / Tailgate Wake ({side_tag})",
            "Recirculation behind the cab and over the tailgate — adding a hard tonneau cover or smooth cab-height topper dramatically reduces this wake.",
        )
    if z < 0.52:
        return (
            f"Base Truck — Lower Rocker / Underbody Shear ({side_tag})",
            "Underbody and lower-rocker airflow — suspension lifts expose more underbody area here.",
        )
    return (
        f"Base Truck — Side Body / Door Shear ({side_tag})",
        "Baseline vehicle side-body flow transition — inspect adjacent Side & Top-Down slices in 3D.",
    )


def build_solution_hunter_report(case_dir: Path, meta: dict[str, Any], surf_vtk: Path | None) -> dict[str, Any]:
    """Automatically pinpoint the Top Drag & Noise Hotspots with 3D callout pins and actionable recommendations."""
    import pyvista as pv

    metrics_path = case_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    part_breakdown = metrics.get("part_breakdown") or []

    hotspots: list[dict[str, Any]] = []
    if surf_vtk and surf_vtk.exists():
        m = pv.read(str(surf_vtk))
        tri = m.extract_surface().triangulate() if not isinstance(m, pv.PolyData) else m.triangulate()
        if "p" in tri.point_data and tri.n_points > 50:
            dx_pa = compute_surface_drag_density_pa(tri)
            pts = np.asarray(tri.points, dtype=np.float64)

            # Focus Solution Hunter on all mounted MOD parts (anywhere on truck!) + upper/rear/lower body (skip OEM front grille x<0.65 unless a front mod is mounted there)
            mod_mask = (pts[:, 0] > 0.65) & ((pts[:, 2] > 1.25) | (pts[:, 2] < 0.45) | (pts[:, 0] > 4.85))
            for p in (meta.get("parts") or []):
                if p.get("role") != "mod":
                    continue
                b0, b1 = p.get("bounds_min"), p.get("bounds_max")
                if b0 and b1:
                    pad = 0.08
                    in_mod = (
                        (pts[:, 0] >= b0[0] - pad) & (pts[:, 0] <= b1[0] + pad)
                        & (pts[:, 1] >= b0[1] - pad) & (pts[:, 1] <= b1[1] + pad)
                        & (pts[:, 2] >= b0[2] - pad) & (pts[:, 2] <= b1[2] + pad)
                    )
                    mod_mask |= in_mod

            cand_idx = np.where(mod_mask)[0]
            if len(cand_idx) > 20:
                order = cand_idx[np.argsort(dx_pa[cand_idx])[::-1]]
                picked: list[np.ndarray] = []
                for idx in order:
                    pt = pts[idx]
                    val = float(dx_pa[idx])
                    if val < 40.0:
                        break
                    # Non-maximum suppression: keep hotspots >= 0.70m apart AND skip exact L/R symmetric twins so all 5 cards show distinct features!
                    if any(np.linalg.norm(pt - prev) < 0.70 for prev in picked):
                        continue
                    if any(abs(pt[0] - prev[0]) < 0.25 and abs(pt[2] - prev[2]) < 0.25 and abs(pt[1] + prev[1]) < 0.25 for prev in picked):
                        continue
                    picked.append(pt)
                    zone, rec = _classify_zone(pt.tolist(), meta)
                    hotspots.append(
                        {
                            "rank": len(hotspots) + 1,
                            "kind": "drag",
                            "zone": zone,
                            "pos": [round(float(pt[0]), 3), round(float(pt[1]), 3), round(float(pt[2]), 3)],
                            "severity": f"{val:.0f} N/m²",
                            "recommendation": rec,
                        }
                    )
                    if len(hotspots) >= 5:
                        break

        # Add top broadband noise hotspot from truck_surface k/omega
        if "k" in tri.point_data and "omega" in tri.point_data:
            lw = compute_proudman_acoustic_power_db(
                np.asarray(tri.point_data["k"], dtype=np.float64),
                np.asarray(tri.point_data["omega"], dtype=np.float64),
            )
            pts = np.asarray(tri.points, dtype=np.float64)
            hi = np.where(pts[:, 0] > 1.2)[0]
            if len(hi) > 0:
                top_i = hi[int(np.argmax(lw[hi]))]
                pt = pts[top_i]
                zone, rec = _classify_zone(pt.tolist(), meta)
                hotspots.append(
                    {
                        "rank": len(hotspots) + 1,
                        "kind": "noise",
                        "zone": f"Peak Noise Source — {zone}",
                        "pos": [round(float(pt[0]), 3), round(float(pt[1]), 3), round(float(pt[2]), 3)],
                        "severity": f"{float(lw[top_i]):.1f} dB",
                        "recommendation": rec,
                    }
                )

    # Pair with top add-on drag components from force breakdown
    mod_villains = sorted(
        [p for p in part_breakdown if p.get("role") == "mod" and p.get("drag_n", 0) > 2.0],
        key=lambda x: x["drag_n"],
        reverse=True,
    )

    return {
        "hotspots": hotspots,
        "top_mod_villains": mod_villains[:6],
    }
