#!/usr/bin/env python3
"""Export all completed TruckCFD Studio runs into a self-contained, zero-compute static website.

Runs on cfd-compute (where /srv/cfd/cases & /srv/cfd/library live) and outputs a complete
static bundle ready for Tripofisch.com (/srv/tripofisch/current/windtunnel-app/):
  - Full Faceted 6-Column Configurator + Pin-to-Multi-Compare
  - All 27 MRI Flow Slices per run (WebP) + Lightbox
  - Full Interactive 3D Viewer: truck_surface (Cp, Drag Density, U_edge, Solid),
    Y & Z flow slices (|U|, Cp, Noise), 3D Wake Balloon, and all 13 Smoke-Wand Streamer Rakes
  - Solution Hunter Hotspots & Aeroacoustics FFT + Virtual Mic WAV audio
  - 100% Client-Side Aircraft-Style Weight & Balance / Crosswind Tip-Over Physics

Usage (on cfd-compute):
    /opt/cfd-studio/.venv/bin/python /opt/cfd-studio/scripts/export_static_site.py \
        --frontend /opt/cfd-studio/static_app \
        --out /srv/cfd/static_export
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfd_studio.config import AIR_DENSITY
from cfd_studio.db import get_setting, list_parts, list_runs
from cfd_studio.diagnostics import (
    compute_surface_drag_density_pa,
    find_multislice_vtp,
    find_wake_balloon_vtp,
)
from cfd_studio.postprocess import (
    _find_latest_cutting_planes,
    _find_surface_file,
    compute_proudman_acoustic_power_db,
)
from cfd_studio.stability import (
    BASE_VEHICLE_DEFAULTS,
    VEHICLE_SPECS,
    _compute_part_geo_props,
    default_weight_for_part,
    infer_vehicle_id_for_part,
)


def _cmap_rgb_and_stops(vals: np.ndarray, cmap_name: str, vmin: float, vmax: float) -> tuple[np.ndarray, list[str]]:
    cmap = plt.get_cmap(cmap_name)
    norm = np.clip((vals - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    if cmap_name == "RdBu_r":
        s = (norm - 0.5) * 2.0
        norm = 0.5 + 0.5 * np.sign(s) * (np.abs(s) ** 0.78)
    rgba = cmap(norm)
    rgb = np.clip(rgba[:, :3] * 255.0, 0, 255).astype(np.uint8)
    stops_rgba = cmap(np.linspace(0.0, 1.0, 9))
    stops = [
        "#{:02x}{:02x}{:02x}".format(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
        for c in stops_rgba
    ]
    return rgb, stops


def _decimate_polydata(mesh, target_tris: int):
    import pyvista as pv

    if len(mesh.point_data.keys()) == 0 and len(mesh.cell_data.keys()) > 0:
        mesh = mesh.cell_data_to_point_data()
    tri = mesh.extract_surface().triangulate() if not isinstance(mesh, pv.PolyData) else mesh.triangulate()
    if tri.n_cells > target_tris:
        reduction = min(0.92, max(0.05, 1.0 - (float(target_tris) / float(tri.n_cells))))
        try:
            dec = tri.decimate_pro(
                reduction,
                preserve_topology=False,
                boundary_vertex_deletion=True,
                splitting=True,
            )
            if dec.n_cells >= 100 and dec.n_points >= 50:
                tri = dec.triangulate()
        except Exception:
            try:
                dec = tri.decimate(reduction)
                if dec.n_cells >= 100:
                    tri = dec.triangulate()
            except Exception:
                pass
    return tri


def _clip_slice_mesh(mesh, meta: dict[str, Any]):
    bmin = meta["truck_bounds_min"]
    bmax = meta["truck_bounds_max"]
    L = float(meta["truck_length_m"])
    W = float(meta["truck_width_m"])
    H = float(meta["truck_height_m"])
    dom_zmin = float(meta["domain_bounds"]["min"][2])
    clip_box = (
        bmin[0] - 0.65 * L,
        bmax[0] + 1.35 * L,
        bmin[1] - 0.85 * W,
        bmax[1] + 0.85 * W,
        dom_zmin - 0.05,
        bmax[2] + 0.95 * H,
    )
    clipped = mesh.clip_box(clip_box, invert=False)
    return clipped if clipped.n_cells > 0 else mesh


def _append_aligned(buf: bytearray, data: bytes, align: int = 4) -> tuple[int, int]:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))
    offset = len(buf)
    buf.extend(data)
    return offset, len(data)


def _export_single_run(task: dict[str, Any]) -> dict[str, Any]:
    """Export one completed run's WebP slices, audio, compact streamlines, and packed 3D binary."""
    import pyvista as pv

    run_id = task["id"]
    case_dir = Path(task["case_dir"])
    run_out = Path(task["out_dir"]) / "data" / "runs" / run_id
    force = bool(task["force"])

    slices_out = run_out / "slices"
    slices_out.mkdir(parents=True, exist_ok=True)

    # 1. Convert all 2D slices + surface_cp PNGs -> WebP
    renders_dir = case_dir / "renders"
    available_slices: dict[str, str] = {}
    if renders_dir.exists():
        png_jobs: list[tuple[Path, str]] = []
        sl_dir = renders_dir / "slices"
        if sl_dir.exists():
            for p in sorted(sl_dir.glob("*.png")):
                png_jobs.append((p, p.stem))
        for extra in ("surface_cp", "centerline_velocity", "centerline_cp", "centerline_noise", "roof_plan_velocity"):
            ep = renders_dir / f"{extra}.png"
            if ep.exists():
                png_jobs.append((ep, extra))

        for src_png, stem in png_jobs:
            dst_webp = slices_out / f"{stem}.webp"
            if force or not dst_webp.exists() or dst_webp.stat().st_mtime < src_png.stat().st_mtime:
                with Image.open(src_png) as im:
                    if im.mode not in ("RGB", "RGBA"):
                        im = im.convert("RGB")
                    im.save(dst_webp, format="WEBP", quality=84, method=4)
            available_slices[stem] = f"data/runs/{run_id}/slices/{stem}.webp"

    # 2. Copy Virtual Microphone WAV audio files (ULTIMATE / Whistle Hunter runs)
    audio_files: dict[str, str] = {}
    audio_src = renders_dir / "audio"
    if audio_src.exists():
        audio_out = run_out / "audio"
        audio_out.mkdir(parents=True, exist_ok=True)
        for wav in sorted(audio_src.glob("*.wav")):
            dst = audio_out / wav.name
            if force or not dst.exists():
                shutil.copy2(wav, dst)
            audio_files[wav.stem] = f"data/runs/{run_id}/audio/{wav.name}"

    # 3. Compact 3D Streamlines JSON (round coordinates to 3 decimals to shrink ~45%)
    stream_src = case_dir / "streamlines_3d.json"
    stream_dst = run_out / "streamlines.json"
    has_streamlines = False
    if stream_src.exists():
        has_streamlines = True
        if force or not stream_dst.exists() or stream_dst.stat().st_mtime < stream_src.stat().st_mtime:
            raw_s = json.loads(stream_src.read_text(encoding="utf-8"))
            slim_rakes = {}
            for rkey, rval in (raw_s.get("rakes") or {}).items():
                slim_lines = []
                for ln in (rval.get("lines") or []):
                    pts = [round(float(x), 3) for x in (ln.get("pts") or [])]
                    rgb = [int(c) for c in (ln.get("rgb") or [])]
                    slim_lines.append({"pts": pts, "rgb": rgb})
                slim_rakes[rkey] = {"label": rval.get("label", rkey), "lines": slim_lines}
            out_s = {
                "unit": raw_s.get("unit", "m/s"),
                "vmin": raw_s.get("vmin", 0.0),
                "vmax": raw_s.get("vmax", 43.0),
                "cmap_stops": raw_s.get("cmap_stops", []),
                "rakes": slim_rakes,
            }
            stream_dst.write_text(json.dumps(out_s, separators=(",", ":")), encoding="utf-8")

    # 4. Packed 3D Binary Mesh (truck_surface + y3_centerline + z1_roof + wake_balloon)
    mesh_json_path = run_out / "mesh3d.json"
    mesh_bin_path = run_out / "mesh3d.bin"
    meta_path = case_dir / "case_meta.json"
    has_3d = False
    if meta_path.exists():
        if not force and mesh_json_path.exists() and mesh_bin_path.exists():
            has_3d = True
        else:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            speed_ms = float(meta.get("speed_ms", 31.29))
            cp_dir = _find_latest_cutting_planes(case_dir)
            bin_buf = bytearray()
            surfaces_hdr: dict[str, Any] = {}

            def pack_surface(surf_key: str, vtp_path: Path | None, target_tris: int, clip: bool, fields_to_pack: list[str]):
                if vtp_path is None or not vtp_path.exists():
                    return
                mesh = pv.read(str(vtp_path))
                if mesh.n_points < 3 or mesh.n_cells < 1:
                    return
                if clip:
                    mesh = _clip_slice_mesh(mesh, meta)
                tri = _decimate_polydata(mesh, target_tris)
                pts = np.asarray(tri.points, dtype=np.float32)
                faces_raw = np.asarray(tri.faces, dtype=np.int64).reshape(-1, 4)
                indices = faces_raw[:, 1:4].astype(np.uint32).ravel()
                pos_off, pos_len = _append_aligned(bin_buf, pts.tobytes(), 4)
                idx_off, idx_len = _append_aligned(bin_buf, indices.tobytes(), 4)

                f_meta: dict[str, Any] = {}
                for f in fields_to_pack:
                    if f == "cp" and "p" in tri.point_data:
                        vals = np.asarray(tri.point_data["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
                        rgb, stops = _cmap_rgb_and_stops(vals, "RdBu_r", -0.85, 0.85)
                        c_off, c_len = _append_aligned(bin_buf, rgb.tobytes(), 4)
                        f_meta["cp"] = {
                            "label": "Pressure Coefficient Cp", "unit": "Cp",
                            "vmin": -0.85, "vmax": 0.85, "cmap_stops": stops,
                            "offset": c_off, "length": c_len,
                        }
                    elif f == "drag_density" and surf_key == "truck_surface" and "p" in tri.point_data:
                        vals = compute_surface_drag_density_pa(tri)
                        q_pa = 0.5 * AIR_DENSITY * (speed_ms ** 2)
                        vmax = round(q_pa * 0.50, 1)
                        rgb, stops = _cmap_rgb_and_stops(vals, "RdBu_r", -vmax, vmax)
                        c_off, c_len = _append_aligned(bin_buf, rgb.tobytes(), 4)
                        f_meta["drag_density"] = {
                            "label": "Local Surface Drag Density (+Red = Drag)", "unit": "N/m²",
                            "vmin": -vmax, "vmax": vmax, "cmap_stops": stops,
                            "offset": c_off, "length": c_len,
                        }
                    elif f == "u_mag" and ("U" in tri.point_data or "p" in tri.point_data):
                        if surf_key == "truck_surface" and "p" in tri.point_data:
                            cp_arr = np.asarray(tri.point_data["p"], dtype=np.float64) / max(0.5 * speed_ms ** 2, 1e-6)
                            vals = speed_ms * np.sqrt(np.clip(1.0 - cp_arr, 0.0, 2.5))
                            lbl = "Near-Surface Flow Speed |U_edge|"
                        else:
                            vals = np.linalg.norm(np.asarray(tri.point_data["U"], dtype=np.float64), axis=1)
                            lbl = "Velocity Magnitude |U|"
                        vmax = round(speed_ms * 1.38, 2)
                        rgb, stops = _cmap_rgb_and_stops(vals, "turbo", 0.0, vmax)
                        c_off, c_len = _append_aligned(bin_buf, rgb.tobytes(), 4)
                        f_meta["u_mag"] = {
                            "label": lbl, "unit": "m/s",
                            "vmin": 0.0, "vmax": vmax, "cmap_stops": stops,
                            "offset": c_off, "length": c_len,
                        }
                    elif f == "noise_db" and "k" in tri.point_data and "omega" in tri.point_data:
                        vals = compute_proudman_acoustic_power_db(
                            np.asarray(tri.point_data["k"], dtype=np.float64),
                            np.asarray(tri.point_data["omega"], dtype=np.float64),
                        )
                        vmax = round(max(65.0, float(np.percentile(vals, 99.5))), 1)
                        vmin = round(max(0.0, vmax - 36.0), 1)
                        rgb, stops = _cmap_rgb_and_stops(vals, "inferno", vmin, vmax)
                        c_off, c_len = _append_aligned(bin_buf, rgb.tobytes(), 4)
                        f_meta["noise_db"] = {
                            "label": "Broadband Wind Noise Lw", "unit": "dB",
                            "vmin": vmin, "vmax": vmax, "cmap_stops": stops,
                            "offset": c_off, "length": c_len,
                        }

                b = tri.bounds
                surfaces_hdr[surf_key] = {
                    "n_vertices": int(tri.n_points),
                    "n_triangles": int(tri.n_cells),
                    "bounds": [round(float(x), 4) for x in b],
                    "pos_offset": pos_off, "pos_length": pos_len,
                    "idx_offset": idx_off, "idx_length": idx_len,
                    "fields": f_meta,
                }

            truck_vtp = _find_surface_file(cp_dir, "truck_surface") if cp_dir else None
            y_vtp = find_multislice_vtp(case_dir, "y3_centerline") or (_find_surface_file(cp_dir, "centerline_y0") if cp_dir else None)
            z_vtp = find_multislice_vtp(case_dir, "z1_roof") or (_find_surface_file(cp_dir, "roof_z") if cp_dir else None)
            wake_vtp = find_wake_balloon_vtp(case_dir)

            pack_surface("truck_surface", truck_vtp, target_tris=36_000, clip=False, fields_to_pack=["cp", "drag_density", "u_mag"])
            pack_surface("y3_centerline", y_vtp, target_tris=14_000, clip=True, fields_to_pack=["u_mag", "cp", "noise_db"])
            pack_surface("z1_roof", z_vtp, target_tris=14_000, clip=True, fields_to_pack=["u_mag", "cp", "noise_db"])
            pack_surface("wake_balloon", wake_vtp, target_tris=12_000, clip=False, fields_to_pack=[])

            if surfaces_hdr:
                mesh_bin_path.write_bytes(bytes(bin_buf))
                hdr = {
                    "run_id": run_id,
                    "bin_file": f"data/runs/{run_id}/mesh3d.bin",
                    "bin_bytes": len(bin_buf),
                    "probes": meta.get("probes", []),
                    "surfaces": surfaces_hdr,
                }
                mesh_json_path.write_text(json.dumps(hdr, separators=(",", ":")), encoding="utf-8")
                has_3d = True

    # 5. Load Solution Hunter & Diagnostics metadata
    sh_data = None
    sh_path = case_dir / "solution_hunter.json"
    if sh_path.exists():
        try:
            sh_data = json.loads(sh_path.read_text(encoding="utf-8"))
        except Exception:
            sh_data = None

    diag_meta = None
    dm_path = case_dir / "diagnostics_meta.json"
    if dm_path.exists():
        try:
            diag_meta = json.loads(dm_path.read_text(encoding="utf-8"))
        except Exception:
            diag_meta = None

    return {
        "id": run_id,
        "available_slices": available_slices,
        "audio_files": audio_files,
        "has_3d": has_3d,
        "has_streamlines": has_streamlines,
        "solution_hunter": sh_data,
        "diagnostics_meta": diag_meta,
    }


def slim_metrics_for_static(m: dict[str, Any], run_id: str, audio_files: dict[str, str]) -> dict[str, Any]:
    out = dict(m or {})
    out.pop("renders", None)
    ac = out.get("acoustics")
    if isinstance(ac, dict):
        ac_copy = dict(ac)
        # Keep downsampled FFT spectra & 1/3-octave bands for charts, remap audio URLs to static paths
        if isinstance(ac_copy.get("probes"), list):
            slim_probes = []
            for pr in ac_copy["probes"]:
                p2 = dict(pr)
                pname = p2.get("name", "")
                if pname in audio_files:
                    p2["audio_url"] = audio_files[pname]
                else:
                    p2.pop("audio_url", None)
                # Downsample dense FFT curve to ~220 points max for lightweight manifest
                freqs = p2.get("freqs_hz") or []
                spl = p2.get("spl_dba") or []
                if len(freqs) > 220:
                    idxs = np.linspace(0, len(freqs) - 1, 220, dtype=int)
                    p2["freqs_hz"] = [round(float(freqs[i]), 1) for i in idxs]
                    p2["spl_dba"] = [round(float(spl[i]), 2) for i in idxs]
                else:
                    p2["freqs_hz"] = [round(float(x), 1) for x in freqs]
                    p2["spl_dba"] = [round(float(x), 2) for x in spl]
                slim_probes.append(p2)
            ac_copy["probes"] = slim_probes
        out["acoustics"] = ac_copy
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TruckCFD Studio dataset into a zero-compute static website.")
    parser.add_argument("--frontend", type=Path, default=REPO_ROOT / "static_app", help="Static frontend source directory")
    parser.add_argument("--out", type=Path, default=Path("/srv/cfd/static_export"), help="Output directory")
    parser.add_argument("--workers", type=int, default=8, help="Parallel export workers")
    parser.add_argument("--force", action="store_true", help="Force re-export of existing WebP/3D assets")
    args = parser.parse_args()

    t0 = time.time()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy static frontend shell + shared faceted.js + vendor libs
    if args.frontend.exists():
        for src in args.frontend.rglob("*"):
            if src.is_file():
                rel = src.relative_to(args.frontend)
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    faceted_src = REPO_ROOT / "web" / "faceted.js"
    if faceted_src.exists():
        shutil.copy2(faceted_src, out_dir / "faceted.js")

    # 2. Compute exact 3D STL centroids & side sail areas for every part (for 100% client-side W&B!)
    from cfd_studio.geometry import resolve_part_transform

    parts = list_parts()
    base_tf = get_setting("base_transform") or {}
    manifest_parts = []
    parts_by_id = {}
    for p in parts:
        def_w, is_roof = default_weight_for_part(p)
        vid = infer_vehicle_id_for_part(p)
        geo = None
        if p.get("role") == "mod" and Path(p["stl_path"]).exists():
            try:
                eff_tf = resolve_part_transform(Path(p["stl_path"]), base_tf, p)
                geo = _compute_part_geo_props(p, eff_tf)
            except Exception as exc:
                print(f"[warn] geo failed for {p['id']} ({p['name']}): {exc}")
        p_rec = {
            "id": p["id"],
            "name": p["name"],
            "role": p["role"],
            "category": p["category"],
            "vehicle_id": vid,
            "default_weight_lbs": round(float(def_w), 1),
            "is_roof_load": bool(is_roof),
            "geo": geo,
        }
        manifest_parts.append(p_rec)
        parts_by_id[p["id"]] = p_rec

    # Copy any per-vehicle 4-view preview images into static export data/vehicles/
    vehicles_out = []
    veh_img_dir = out_dir / "data" / "vehicles"
    veh_img_dir.mkdir(parents=True, exist_ok=True)
    for vid, vspec in VEHICLE_SPECS.items():
        vcopy = dict(vspec)
        base_pid = vspec.get("base_part_id")
        base_p = next((p for p in parts if p["id"] == base_pid), None)
        if base_p:
            prev = Path(base_p["stl_path"]).parent / "preview_4view.png"
            if prev.exists():
                dst_prev = veh_img_dir / f"{vid}_preview.webp"
                if not dst_prev.exists() or dst_prev.stat().st_mtime < prev.stat().st_mtime:
                    Image.open(prev).convert("RGB").save(dst_prev, "WEBP", quality=86)
                vcopy["preview_img"] = f"data/vehicles/{vid}_preview.webp"
        vehicles_out.append(vcopy)

    # 3. Export all completed runs in parallel
    runs = [r for r in list_runs() if r.get("status") == "completed" and (r.get("metrics") or {}).get("cd") is not None]
    print(f"Exporting {len(runs)} completed runs using {args.workers} workers -> {out_dir}")

    tasks = [
        {"id": r["id"], "case_dir": r["case_dir"], "out_dir": str(out_dir), "force": args.force}
        for r in runs
    ]
    results_by_id: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, res in enumerate(pool.map(_export_single_run, tasks), 1):
            results_by_id[res["id"]] = res
            print(f"  [{i:2d}/{len(runs)}] {res['id']} — {len(res['available_slices'])} slices, 3D={res['has_3d']}, streamers={res['has_streamlines']}, audio={len(res['audio_files'])}")

    index_runs = []
    for r in runs:
        ex = results_by_id[r["id"]]
        rid = r["id"]
        slim_m = slim_metrics_for_static(r.get("metrics") or {}, rid, ex["audio_files"])
        ac = slim_m.get("acoustics") or {}
        # Per-run lazy detail.json (fetched on demand only when inspecting a build or comparing components/acoustics)
        detail_payload = {
            "id": rid,
            "part_breakdown": slim_m.get("part_breakdown") or [],
            "slices": ex["available_slices"],
            "audio": ex["audio_files"],
            "acoustics": ac,
        }
        detail_path = out_dir / "data" / "runs" / rid / "detail.json"
        detail_path.parent.mkdir(parents=True, exist_ok=True)
        detail_path.write_text(json.dumps(detail_payload, separators=(",", ":")), encoding="utf-8")

        # Ultra-compact index record (~150 bytes/run -> scales cleanly to 3,000–10,000+ builds!)
        core_m = {
            k: slim_m[k]
            for k in (
                "cd", "cda_m2", "cda_ft2", "drag_n", "drag_lbf", "lift_n", "cl", "cs",
                "side_force_n", "cm_roll", "cm_pitch", "cm_yaw",
                "ref_area_m2", "aero_power_hp", "aero_power_kw", "aero_gal_per_100mi",
                "cell_count", "rotating_wheels", "yaw_deg",
            )
            if k in slim_m and slim_m[k] is not None
        }
        core_m["acoustics"] = {
            "available": bool(ac.get("available")),
            "max_oaspl_dba": ac.get("max_oaspl_dba"),
            "broadband_roof_peak_db": ac.get("broadband_roof_peak_db"),
            "top_whistle": ac.get("top_whistle"),
        }
        preview_img = (
            ex["available_slices"].get("surface_cp")
            or ex["available_slices"].get("y3_centerline_u_mag")
            or ""
        )
        run_pids = r.get("part_ids") or []
        run_vid = "ridgeline_mk2"
        for pid in run_pids:
            prec = parts_by_id.get(pid)
            if prec and prec.get("role") == "base":
                run_vid = prec["vehicle_id"]
                break
        index_runs.append({
            "id": rid,
            "vehicle_id": run_vid,
            "preset": r["preset"],
            "status": "completed",
            "part_ids": run_pids,
            "config": r.get("config") or {},
            "metrics": core_m,
            "preview_img": preview_img,
            "has_3d": ex["has_3d"],
            "has_streamlines": ex["has_streamlines"],
            "created_at": r.get("created_at"),
        })

    index_doc = {
        "schema_version": 3,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "vehicle_defaults": BASE_VEHICLE_DEFAULTS,
        "vehicles": vehicles_out,
        "parts": manifest_parts,
        "runs": index_runs,
    }
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    index_path = data_dir / "index.json"
    index_path.write_text(json.dumps(index_doc, separators=(",", ":")), encoding="utf-8")

    # 4. Generate SEO & AI-crawlable static assets (CSV, zero-JS HTML table, llms.txt, Dataset JSON-LD)
    generate_seo_and_ai_assets(out_dir, index_doc, parts_by_id)

    # Compute total bundle size
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(f"\nExport complete in {time.time() - t0:.1f}s!")
    print(f"  Lightweight index.json: {index_path.stat().st_size / 1024:.1f} KB ({len(index_runs)} runs, {len(manifest_parts)} parts)")
    print(f"  Total static bundle size: {total_bytes / (1024 * 1024):.2f} MB")


def _classify_part_facet_py(name: str) -> str:
    n = (name or "").lower()
    if any(k in n for k in ("tonneau", "camper", "fiberglass", "wildtop", "milesrunner", "flated", "gaia", "softopper", "toolbox", "bed extender")):
        return "covers"
    if any(k in n for k in ("trukd", "vantech", "slimline", "over-bed")):
        return "bed_racks"
    if any(k in n for k in ("cleaver", "roof rails", "crossbar", "plateau", "wingbar", "locknload", "trailhunter", "roof rack")):
        return "roof_racks"
    if any(k in n for k in ("rtt", "grandtour", "motion 3", "cargo box", "roof basket", "awning", "gazelle", "water tank", "tent")):
        return "cargo_tents"
    return "exterior_hitch"


def _stance_label_py(cfg: dict[str, Any], vid: str) -> str:
    st = (cfg or {}).get("stance") or {}
    lift = round(float(st.get("lift_in") or 0.0) * 4.0) / 4.0
    tire = str(st.get("tire_size") or st.get("tire_preset") or "stock")
    tire_map = {
        "stock": "Stock Tires",
        "at_30_5": '30.5" A/T Tires',
        "at_31_6": '31.6" A/T Tires',
        "mt_32_5": '32.5" M/T Tires',
        "at_33_0": '33.0" A/T Tires',
        "mt_35_0": '35.0" M/T Tires',
    }
    if lift <= 0.001 and tire == "stock":
        return ""
    stock_od_map = {
        "ridgeline_mk2": '29.6"',
        "tacoma_2024": '31.6"',
        "civic_1991": '21.6"',
        "wrangler_2022": '33.5"',
        "forester_2017": '27.5"',
        "raptor_2022": '36.1"',
        "silverado_2022": '35.4"',
        "gladiator_2020": '36.6"',
        "bronco_1987": '29.7"',
        "f150_1987": '29.7"',
        "f350_1987": '31.6"',
        "cherokee_1984": '28.3"',
        "elcamino_1974": '26.0"',
        "plymouth_1958": '26.5"',
        "plymouth_1950": '27.3"',
        "caterham_r500": '22.8"',
        "kenworth_k100": '41.5"',
        "freightliner_fla": '41.5"',
        "freightliner_century": '41.5"',
        "freightliner_coronado": '41.5"',
        "freightliner_cascadia": '41.5"',
        "superfastmatt_sf1": '19.7"',
    }
    stock_od = stock_od_map.get(vid, '29.6"')
    parts = []
    if lift > 0.001:
        parts.append(f'{lift:.1f}" Lift' if lift == int(lift) else f'{lift}" Lift')
    if tire != "stock":
        parts.append(tire_map.get(tire, tire))
    elif lift > 0.001:
        parts.append(f"Stock {stock_od} Tires")
    return " + ".join(parts)


def generate_seo_and_ai_assets(
    out_dir: Path,
    index_doc: dict[str, Any],
    parts_by_id: dict[str, dict[str, Any]],
) -> None:
    """Generate crawlable static HTML Mega Chart, static CSV dataset, llms.txt, and Schema.org Dataset JSON-LD."""
    import csv
    import html as html_lib

    base_url = "https://tripofisch.com/boxfish/app"
    vehicles = {v["id"]: v for v in index_doc.get("vehicles") or []}
    runs = index_doc.get("runs") or []
    generated_iso = index_doc.get("generated_at") or datetime.now(timezone.utc).isoformat()

    preset_short = {
        "quick_aero": "Quick Aero",
        "eng_aero": "Detailed 2x",
        "fine_aero": "Ultra-Fine",
        "ultimate": "ULTIMATE",
    }

    def _is_air_dam(p: dict[str, Any] | None) -> bool:
        return bool(p and "front chin air dam" in (p.get("name") or "").lower())

    def _mod_ids(r: dict[str, Any]) -> list[str]:
        out = []
        for pid in r.get("part_ids") or []:
            p = parts_by_id.get(pid)
            if p and p.get("role") != "base":
                out.append(pid)
        return sorted(out)

    def _find_stock_base(vid: str, preset: str, target_speed: int) -> dict[str, Any] | None:
        cands = []
        for r in runs:
            if (r.get("vehicle_id") or "ridgeline_mk2") != vid:
                continue
            m = r.get("metrics") or {}
            if m.get("drag_n") is None:
                continue
            cfg = r.get("config") or {}
            spd = round(float(cfg.get("speed_mph") or 70))
            yaw = abs(float(cfg.get("yaw_deg") or 0))
            if spd != target_speed or yaw >= 0.5:
                continue
            if _stance_label_py(cfg, vid):
                continue
            mids = _mod_ids(r)
            non_dam = [pid for pid in mids if not _is_air_dam(parts_by_id.get(pid))]
            if non_dam:
                continue
            is_factory = (len(mids) == 1) if vid == "tacoma_2024" else (len(mids) == 0)
            tier_rank = 0 if r.get("preset") == preset else (1 if r.get("preset") == "eng_aero" else (2 if r.get("preset") == "quick_aero" else 3))
            cands.append((0 if is_factory else 1, tier_rank, r))
        if not cands:
            return None
        cands.sort(key=lambda x: (x[0], x[1]))
        return cands[0][2]

    rows = []
    for r in runs:
        vid = r.get("vehicle_id") or "ridgeline_mk2"
        vspec = vehicles.get(vid) or {"short_name": vid, "ref_mpg": 21.0}
        m = r.get("metrics") or {}
        cfg = r.get("config") or {}
        preset = r.get("preset") or "quick_aero"
        ac = m.get("acoustics") or {}
        spd = round(float(cfg.get("speed_mph") or 70))
        yaw = round(float(cfg.get("yaw_deg") or 0), 1)
        if abs(yaw) < 0.05:
            yaw = 0.0

        buckets: dict[str, list[str]] = {
            "covers": [], "bed_racks": [], "roof_racks": [], "cargo_tents": [], "exterior_hitch": [],
        }
        mids = _mod_ids(r)
        for pid in mids:
            p = parts_by_id.get(pid)
            if p:
                buckets[_classify_part_facet_py(p["name"])].append(p["name"])
        for k in buckets:
            buckets[k].sort()

        stance_txt = _stance_label_py(cfg, vid)
        ref_mpg = float(vspec.get("ref_mpg") or 21.0)
        ref_gal100 = 100.0 / ref_mpg
        same_base = _find_stock_base(vid, preset, spd)
        base70 = same_base if spd == 70 else _find_stock_base(vid, preset, 70)

        delta_drag = None
        drag_reason = ""
        if m.get("drag_n") is None:
            drag_reason = "Not run"
        elif not same_base or (same_base.get("metrics") or {}).get("drag_n") is None:
            drag_reason = f"Base {spd}mph not run"
        else:
            delta_drag = 0.0 if same_base["id"] == r["id"] else (float(m["drag_n"]) - float(same_base["metrics"]["drag_n"]))

        est_mpg = None
        delta_mpg = None
        mpg_reason = ""
        if spd != 70:
            mpg_reason = f"N/A ({spd} mph)"
        elif abs(yaw) > 45.5:
            mpg_reason = f"N/A ({yaw:+.0f} deg yaw)"
        elif not base70 or (base70.get("metrics") or {}).get("aero_gal_per_100mi") is None:
            mpg_reason = "Base not run"
        elif m.get("aero_gal_per_100mi") is None:
            mpg_reason = "Not run"
        elif base70["id"] == r["id"]:
            est_mpg = ref_mpg
            delta_mpg = 0.0
        else:
            tot_gal = ref_gal100 + (float(m["aero_gal_per_100mi"]) - float(base70["metrics"]["aero_gal_per_100mi"]))
            if tot_gal > 1.5:
                est_mpg = 100.0 / tot_gal
                delta_mpg = est_mpg - ref_mpg
            else:
                mpg_reason = "Out of range"

        if preset == "ultimate" or ac.get("available"):
            method = "RANS + Transient IDDES (L4 + 3 Prism)"
        elif preset == "fine_aero":
            method = "Steady k-w SST RANS (Ultra-Fine + Prism)"
        elif preset == "eng_aero":
            method = "Steady k-w SST RANS (2x + 3 Prism)"
        else:
            method = "Steady k-w SST RANS (Quick Screen)"

        noise_db = ac.get("max_oaspl_dba") if ac.get("max_oaspl_dba") is not None else ac.get("broadband_roof_peak_db")
        rows.append({
            "run_id": r["id"],
            "vehicle": vspec.get("short_name") or vspec.get("name") or vid,
            "mesh_tier": preset_short.get(preset, preset),
            "analysis_solver": method,
            "cells_m": round(float(m["cell_count"]) / 1e6, 2) if m.get("cell_count") is not None else None,
            "road_wheels": "Moving Road + Spinning Wheels" if m.get("rotating_wheels") else "Static Road / Wheels",
            "acoustics": "IDDES Virtual Mics (WAV)" if ac.get("available") else ("Proudman Broadband Est." if ac.get("broadband_roof_peak_db") is not None else "Not run"),
            "speed_mph": spd,
            "yaw_deg": yaw,
            "stance": stance_txt,
            "covers": ", ".join(buckets["covers"]),
            "bed_racks": ", ".join(buckets["bed_racks"]),
            "roof_racks": ", ".join(buckets["roof_racks"]),
            "cargo_tents": ", ".join(buckets["cargo_tents"]),
            "exterior_hitch": ", ".join(buckets["exterior_hitch"]),
            "est_mpg": round(est_mpg, 2) if est_mpg is not None else None,
            "delta_mpg": round(delta_mpg, 2) if delta_mpg is not None else None,
            "mpg_reason": mpg_reason,
            "drag_n": round(float(m["drag_n"]), 1) if m.get("drag_n") is not None else None,
            "delta_drag_n": round(delta_drag, 1) if delta_drag is not None else None,
            "drag_reason": drag_reason,
            "drag_lbf": round(float(m["drag_lbf"]), 1) if m.get("drag_lbf") is not None else (round(float(m["drag_n"]) * 0.224809, 1) if m.get("drag_n") is not None else None),
            "cd": round(float(m["cd"]), 4) if m.get("cd") is not None else None,
            "cda_m2": round(float(m["cda_m2"]), 3) if m.get("cda_m2") is not None else None,
            "ref_area_m2": round(float(m["ref_area_m2"]), 3) if m.get("ref_area_m2") is not None else None,
            "aero_power_hp": round(float(m["aero_power_hp"]), 1) if m.get("aero_power_hp") is not None else None,
            "lift_n": round(float(m["lift_n"]), 1) if m.get("lift_n") is not None else None,
            "cl": round(float(m["cl"]), 4) if m.get("cl") is not None else None,
            "side_force_n": round(float(m["side_force_n"]), 1) if m.get("side_force_n") is not None else None,
            "cs": round(float(m["cs"]), 4) if m.get("cs") is not None else None,
            "noise_db": round(float(noise_db), 1) if noise_db is not None else None,
            "url": f"{base_url}/#run={r['id']}",
        })

    rows.sort(key=lambda x: (x["vehicle"], x["drag_n"] if x["drag_n"] is not None else 1e9))

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Static CSV Dataset (data/boxfish_cfd_results.csv)
    csv_cols = [
        ("run_id", "Run ID"),
        ("vehicle", "Vehicle"),
        ("mesh_tier", "Mesh Tier"),
        ("analysis_solver", "Analysis / Solver"),
        ("cells_m", "Cells (M)"),
        ("road_wheels", "Road & Wheels"),
        ("acoustics", "Acoustics"),
        ("speed_mph", "Speed (mph)"),
        ("yaw_deg", "Yaw (deg)"),
        ("stance", "Stance (Lift & Tires)"),
        ("covers", "Bed Cover / Camper"),
        ("bed_racks", "Bed Rack"),
        ("roof_racks", "Roof Rack"),
        ("cargo_tents", "Tent / Cargo"),
        ("exterior_hitch", "Exterior / Armor / Hitch"),
        ("est_mpg", "Est. Hwy MPG"),
        ("delta_mpg", "MPG Delta"),
        ("drag_n", "Drag (N)"),
        ("delta_drag_n", "Drag Delta (N)"),
        ("drag_lbf", "Drag (lbf)"),
        ("cd", "Cd"),
        ("cda_m2", "CdA (m^2)"),
        ("ref_area_m2", "Frontal Area (m^2)"),
        ("aero_power_hp", "Aero Power (HP)"),
        ("lift_n", "Lift (N)"),
        ("cl", "Cl"),
        ("side_force_n", "Side Force (N)"),
        ("cs", "Cs"),
        ("noise_db", "Wind Noise (dB)"),
        ("url", "Interactive 3D & Slices URL"),
    ]
    csv_path = data_dir / "boxfish_cfd_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([lbl for _, lbl in csv_cols])
        for row in rows:
            out_row = []
            for key, _ in csv_cols:
                v = row.get(key)
                if v is None or v == "":
                    if key in ("est_mpg", "delta_mpg") and row["mpg_reason"]:
                        out_row.append(row["mpg_reason"])
                    elif key == "delta_drag_n" and row["drag_reason"]:
                        out_row.append(row["drag_reason"])
                    elif key in ("stance", "covers", "bed_racks", "roof_racks", "cargo_tents", "exterior_hitch"):
                        out_row.append("-")
                    else:
                        out_row.append("Not run")
                else:
                    out_row.append(v)
            w.writerow(out_row)

    # 2. Schema.org Dataset + WebApplication JSON-LD
    veh_names = [v.get("short_name") or v.get("name") for v in index_doc.get("vehicles") or []]
    jsonld_obj = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "Dataset",
                "name": "Boxfish — OpenFOAM 3D Truck Wind Tunnel CFD Aerodynamics Dataset",
                "description": (
                    f"Full-scale OpenFOAM ESI v2606 3D computational fluid dynamics (CFD) wind tunnel measurements "
                    f"covering {len(rows)} completed runs across {', '.join(veh_names)} with aftermarket bed covers, "
                    f"campers, bed racks, roof racks, rooftop tents, lift kits, oversized tires, running boards, and crosswind yaw sweeps."
                ),
                "url": f"{base_url}/#megachart",
                "sameAs": f"{base_url}/data/mega-chart.html",
                "isAccessibleForFree": True,
                "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                "creator": {"@type": "Organization", "@id": "https://tripofisch.com/#organization", "name": "TripoFisch", "url": "https://tripofisch.com/"},
                "publisher": {"@id": "https://tripofisch.com/#organization"},
                "dateModified": generated_iso,
                "keywords": [
                    "OpenFOAM CFD", "vehicle aerodynamics", "Honda Ridgeline drag coefficient",
                    "2024 Toyota Tacoma aerodynamics", "1991 Honda Civic drag coefficient",
                    "2022 Jeep Wrangler aerodynamics", "tonneau cover MPG", "roof rack drag",
                    "rooftop tent aerodynamics", "crosswind yaw CFD", "CdA", "Boxfish",
                ],
                "variableMeasured": [
                    "Drag Coefficient (Cd)", "Drag Area (CdA m^2)", "Aerodynamic Drag Force (N)",
                    "Estimated Highway Fuel Economy (MPG)", "Aerodynamic Power (HP)",
                    "Lift Coefficient (Cl)", "Crosswind Side Force Coefficient (Cs)",
                    "Aeroacoustic Wind Noise (dBA / dB)", "Finite-Volume Mesh Cell Count",
                ],
                "distribution": [
                    {
                        "@type": "DataDownload",
                        "encodingFormat": "text/csv",
                        "contentUrl": f"{base_url}/data/boxfish_cfd_results.csv",
                        "name": "Boxfish Mega Chart of Doom (Full CSV)",
                    },
                    {
                        "@type": "DataDownload",
                        "encodingFormat": "application/json",
                        "contentUrl": f"{base_url}/data/index.json",
                        "name": "Boxfish Structured CFD Index (JSON)",
                    },
                    {
                        "@type": "DataDownload",
                        "encodingFormat": "text/html",
                        "contentUrl": f"{base_url}/data/mega-chart.html",
                        "name": "Boxfish Full CFD Results Table (Static HTML)",
                    },
                ],
            },
            {
                "@type": "WebApplication",
                "name": "Boxfish 3D Truck Wind Tunnel Explorer",
                "url": f"{base_url}/",
                "applicationCategory": "EngineeringApplication",
                "operatingSystem": "Web Browser (WebGL)",
                "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
            },
        ],
    }
    jsonld_tag = f'<script type="application/ld+json">\n{json.dumps(jsonld_obj, indent=2)}\n</script>'

    # Inject live JSON-LD into exported index.html
    idx_html_path = out_dir / "index.html"
    if idx_html_path.exists():
        raw_html = idx_html_path.read_text(encoding="utf-8")
        if "<!-- BOXFISH_JSONLD -->" in raw_html:
            idx_html_path.write_text(raw_html.replace("<!-- BOXFISH_JSONLD -->", jsonld_tag), encoding="utf-8")

    # 3. Pure Semantic Zero-JS HTML5 Table (data/mega-chart.html)
    esc = html_lib.escape
    th_cells = "".join(f'<th scope="col">{esc(lbl)}</th>' for _, lbl in csv_cols[:-1]) + '<th scope="col">Interactive 3D &amp; Slices</th>'
    tr_lines = []
    for row in rows:
        tds = []
        for key, _ in csv_cols[:-1]:
            v = row.get(key)
            if v is None or v == "":
                if key in ("est_mpg", "delta_mpg") and row["mpg_reason"]:
                    tds.append(f'<td class="na">{esc(row["mpg_reason"])}</td>')
                elif key == "delta_drag_n" and row["drag_reason"]:
                    tds.append(f'<td class="na">{esc(row["drag_reason"])}</td>')
                elif key in ("stance", "covers", "bed_racks", "roof_racks", "cargo_tents", "exterior_hitch"):
                    tds.append('<td class="abs">—</td>')
                else:
                    tds.append('<td class="na">Not run</td>')
            else:
                tds.append(f"<td>{esc(str(v))}</td>")
        tds.append(f'<td><a href="../#run={esc(row["run_id"])}">Open 3D &amp; Slices →</a></td>')
        tr_lines.append("<tr>" + "".join(tds) + "</tr>")

    mega_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Boxfish Mega Chart of Doom — Complete OpenFOAM Truck CFD Results Table ({len(rows)} Runs) · TripoFisch</title>
  <meta name="description" content="Complete crawlable OpenFOAM 3D CFD wind tunnel aerodynamics table ({len(rows)} runs) for {', '.join(veh_names)} covering drag force, Cd, CdA, estimated highway MPG, crosswind yaw, lift, side force, mesh cell count, and wind noise." />
  <meta name="theme-color" content="#0b0f17" />
  <meta name="robots" content="index,follow,max-image-preview:large,max-snippet:-1,max-video-preview:-1" />
  <link rel="canonical" href="{base_url}/data/mega-chart.html" />
  <link rel="alternate" type="text/csv" title="Boxfish Full CFD Dataset (CSV)" href="./boxfish_cfd_results.csv" />
  <link rel="alternate" type="application/json" title="Boxfish CFD Index (JSON)" href="./index.json" />
  <link rel="alternate" type="text/markdown" title="Boxfish AI &amp; LLM Dataset Index" href="../llms.txt" />
  <meta property="og:site_name" content="TripoFisch" />
  <meta property="og:type" content="website" />
  <meta property="og:title" content="Boxfish Mega Chart of Doom — Complete OpenFOAM Truck CFD Results ({len(rows)} Runs)" />
  <meta property="og:description" content="Full-scale OpenFOAM CFD wind tunnel table ({len(rows)} runs) covering drag, highway MPG, Cd, CdA, crosswind yaw, and wind noise for {', '.join(veh_names)}." />
  <meta property="og:url" content="{base_url}/data/mega-chart.html" />
  <meta property="og:image" content="https://tripofisch.com/boxfish/app/assets/boxfish-icon.png" />
  {jsonld_tag}
  <script defer src="/u/script.js" data-website-id="e683271e-79c6-4a90-a35f-d687b6d03cec" data-host-url="/u" data-do-not-track="true"></script>
  <style>
    body{{margin:0;padding:20px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#0b0f17;color:#e6edf7;font-size:13px;line-height:1.45;}}
    a{{color:#38bdf8;}}
    header{{max-width:1400px;margin:0 auto 16px;}}
    h1{{margin:0 0 6px;font-size:22px;color:#f8fafc;}}
    .meta{{color:#94a3b8;margin:0 0 12px;}}
    .links{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px;}}
    .links a{{background:#131926;border:1px solid #263148;padding:6px 11px;border-radius:7px;text-decoration:none;font-weight:600;}}
    .wrap{{overflow:auto;border:1px solid #263148;border-radius:8px;background:#0f1522;}}
    table{{border-collapse:collapse;width:max-content;min-width:100%;font-size:12px;}}
    th,td{{padding:6px 9px;border-bottom:1px solid #1e293b;border-right:1px solid #1a2233;text-align:left;white-space:nowrap;}}
    thead th{{position:sticky;top:0;background:#141c2d;color:#cbd5e1;font-weight:700;}}
    tbody tr:nth-child(even){{background:rgba(19,25,38,0.55);}}
    td.abs{{color:#475569;text-align:center;}}
    td.na{{color:#64748b;font-style:italic;}}
  </style>
</head>
<body>
  <header>
    <h1>Boxfish Mega Chart of Doom — Complete OpenFOAM CFD Results ({len(rows)} Runs)</h1>
    <p class="meta">Updated {esc(generated_iso)} · Full-scale OpenFOAM ESI v2606 wind tunnel simulations for {esc(', '.join(veh_names))}. This static semantic HTML table requires zero JavaScript for fast indexing, research, and AI analysis.</p>
    <nav class="links" aria-label="Dataset links">
      <a href="../#megachart">← Open Interactive Sortable Mega Chart</a>
      <a href="https://tripofisch.com/boxfish/findings/">15-Vehicle Findings Report →</a>
      <a href="../">Interactive 3D Wind Tunnel &amp; Configurator</a>
      <a href="./boxfish_cfd_results.csv" download>Download Full CSV ↓</a>
      <a href="./index.json">Structured JSON Index</a>
      <a href="../llms.txt">llms.txt Guide</a>
    </nav>
  </header>
  <main class="wrap">
    <table aria-label="Boxfish Complete OpenFOAM CFD Results Table">
      <caption>Complete Boxfish OpenFOAM 3D CFD aerodynamics results ({len(rows)} completed runs) with mesh tier, solver details, cell counts, speed, yaw angle, mounted accessories, estimated highway MPG, drag, Cd, CdA, lift, side force, and aeroacoustic wind noise.</caption>
      <thead><tr>{th_cells}</tr></thead>
      <tbody>
        {"".join(tr_lines)}
      </tbody>
    </table>
  </main>
  <footer style="max-width:1400px;margin:16px auto 0;color:#8b9bb4;font-size:11.5px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;">
    <span><a href="https://tripofisch.com/">TripoFisch</a> · <a href="https://tripofisch.com/boxfish/">Boxfish Overview</a> · <a href="https://tripofisch.com/fish/boxfish/">About the Boxfish</a></span>
    <span>Cookie-free usage analytics · <a href="https://tripofisch.com/privacy/">Privacy</a></span>
  </footer>
</body>
</html>
"""
    (data_dir / "mega-chart.html").write_text(mega_html, encoding="utf-8")

    # 4. llms.txt (AI / LLM discovery guide at /boxfish/app/llms.txt)
    by_veh: dict[str, int] = {}
    for row in rows:
        by_veh[row["vehicle"]] = by_veh.get(row["vehicle"], 0) + 1
    veh_summary = "\n".join(f"- **{v}**: {cnt} completed OpenFOAM CFD runs" for v, cnt in sorted(by_veh.items()))
    llms_txt = f"""# Boxfish — OpenFOAM 3D Truck Wind Tunnel & CFD Aerodynamics Database

> Boxfish (*Ostracion cubicus*) by TripoFisch is an open, full-scale 3D OpenFOAM ESI v2606 computational fluid dynamics (CFD) aerodynamics, crosswind stability, and aeroacoustics database for pickup trucks and aftermarket overland accessories.

- **Interactive Explorer:** {base_url}/
- **15-Vehicle Engineering Findings Report ("What We Learned"):** https://tripofisch.com/boxfish/findings/
- **Interactive Mega Chart of Doom:** {base_url}/#megachart
- **Complete Static HTML Table (Zero-JS, Full Data):** {base_url}/data/mega-chart.html
- **Full Machine-Readable CSV Dataset:** {base_url}/data/boxfish_cfd_results.csv
- **Structured JSON Index:** {base_url}/data/index.json
- **Per-Run Detailed JSON (part breakdown, slices, acoustics):** `{base_url}/data/runs/<run_id>/detail.json`
- **Last Updated:** {generated_iso}
- **Total Completed Runs:** {len(rows)}

## Vehicles Covered
{veh_summary}

## Simulation Fidelity Tiers
- **Quick Aero (~2.0–3.2M cells):** Steady k-ω SST RANS (450 iterations) for rapid single-mod screening.
- **Detailed 2x (~4.5–6.5M cells):** 2× finer mesh with 3 prism boundary layers (650 iterations) for crosswind yaw sweeps, lifts, tires, and fairing validation.
- **ULTIMATE (~13–17M cells):** Level-4 roof/rack refinement, 3 prism layers, moving road & spinning wheels (`rotatingWallVelocity`), 600-iter RANS + transient IDDES aeroacoustics up to 3.3 kHz with playable virtual microphone WAV recordings.

## Column & Physics Conventions
- **Est. Hwy MPG** is computed strictly at 70 mph and ≤45° crosswind yaw against each vehicle's tier-matched 70 mph / 0° stock baseline using published EPA highway reference ratings per vehicle.
- **Yaw Angle:** 0° = calm headwind; +Yaw = wind hitting passenger side; −Yaw = wind hitting driver side; ±90° = broadside; 180° = tailwind.
- **Absent accessories** are marked `—`; uncomputed or inapplicable metrics explicitly state `Not run`, `Base not run`, or `N/A (<speed/yaw>)`.
- **Deep links:** Any specific run can be opened directly at `{base_url}/#run=<run_id>`.
"""
    (out_dir / "llms.txt").write_text(llms_txt, encoding="utf-8")
    print(f"  Generated SEO/AI assets: boxfish_cfd_results.csv, mega-chart.html ({len(rows)} rows), llms.txt, and Dataset JSON-LD")


if __name__ == "__main__":
    main()
