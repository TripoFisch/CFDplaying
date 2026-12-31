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
    if not (args.frontend / "faceted.js").exists() and faceted_src.exists():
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
        "sprinter_2006": '29.2"',
        "porsche_356a_speedster": '24.5"',
        "porsche_356a_coupe": '24.5"',
        "porsche_356b": '24.5"',
        "porsche_356c": '24.6"',
        "porsche_356_racing": '24.8"',
        "porsche_911": '24.8"',
        "porsche_type64_1939": '24.4"',
        "porsche_911_1964": '24.8"',
        "porsche_911_gt3rs": '27.6"',
        "porsche_panamera": '27.6"',
        "porsche_macan_gts": '29.0"',
        "porsche_911_rwb": '25.5"',
        "porsche_904_gts": '23.6"',
        "porsche_910_1967": '22.0"',
        "porsche_911_rs_1973": '24.6"',
        "porsche_917k_1971": '25.5"',
        "porsche_930_turbo_1975": '24.7"',
        "porsche_959_1988": '25.0"',
        "porsche_918_spyder_2015": '27.3"',
        "willys_wagon_1957": '30.1"',
        "delorean_dmc12": '23.2"',
        "rav4_2018": '28.0"',
        "veloster_2020": '25.1"',
        "allard_clipper_1954": '16.5"',
        "bond_bug_700e_1971": '18.9"',
        "dymaxion_1933": '28.3"',
        "inter_175a_1955": '16.5"',
        "auto_union_rekordwagen_1937": '28.3"',
        "mercedes_540k_streamliner_1938": '29.1"',
        "mercedes_w196_monoposto_1954": '26.4"',
        "mercedes_w196_monza_1955": '26.4"',
        "mercedes_300slr_1955": '26.4"',
        "mercedes_300slr_uhlenhaut_1955": '26.4"',
        "american_lafrance_ford_1939": '34.6"',
        "horch_853_firetruck_1941": '29.9"',
        "packard_1508_hearse_1937": '30.7"',
        "peugeot_104_kickers_1989": '22.0"',
        "renault_bic_tdf_1953": '29.9"',
        "white_labatts_streamliner_1947": '38.6"',
        "saab_92h_motorhome_1963": '24.4"',
        "ford_f100_1939": '29.1"',
        "willys_pickup_1950": '30.7"',
        "willys_fc170_1957": '30.7"',
        "citroen_ami8_break_1974": '22.0"',
        "ford_woodie_1937": '28.3"',
        "kaiser_jeepster_1966": '28.3"',
        "peugeot_504_dangel_1982": '28.3"',
        "willys_wagon_1948": '29.9"',
        "cadillac_series75_1942": '29.9"',
        "chevy_corvette_c3_1969": '26.8"',
        "citroen_traction_1953": '26.8"',
        "citroen_cx_1974": '24.8"',
        "delahaye_175s_1949": '28.3"',
        "ferrari_250gt_cal_1958": '26.4"',
        "vw_kdf_beetle_1938": '25.2"',
        "mercedes_170s_1950": '27.6"',
        "mercury_cougar_1970": '26.4"',
        "panhard_dynamic_1937": '27.6"',
        "peugeot_203_cabriolet_1952": '25.6"',
        "peugeot_203_berline_1956": '25.6"',
        "peugeot_504_coupe_1976": '25.2"',
        "triumph_tr2_1954": '24.0"',
        "american_lafrance_1941": '36.2"',
        "ferrari_512s_modulo_1970": '25.2"',
        "gm_firebird_i_1954": '25.6"',
        "packard_predictor_1956": '28.3"',
        "executive_flagship_1952": '37.4"',
        "holiday_house_camper_1961": '26.8"',
        "mercedes_o321h_bus_1954": '37.8"',
        "vw_samba_t1_1959": '25.2"',
        "buick_super_wagon_1948": '29.1"',
        "buick_caballero_wagon_1958": '28.3"',
        "cadillac_hearse_1960": '29.5"',
        "chevy_nomad_1955": '27.6"',
        "dodge_polara_wagon_1961": '28.0"',
        "ford_wagon_1949": '27.6"',
        "mercury_commuter_1957": '28.3"',
        "oldsmobile_fiesta_wagon_1958": '28.3"',
        "peugeot_404_break_1965": '25.6"',
        "pontiac_safari_wagon_1957": '28.0"',
        "brutsch_mopetta_1957": '25.6"',
        "buick_roadmaster_1948": '25.6"',
        "cadillac_type57_1918": '33.9"',
        "cadillac_series61_1941": '29.1"',
        "cadillac_series75_1953": '29.9"',
        "cadillac_eldorado_1959": '28.7"',
        "cadillac_deville_1960": '28.7"',
        "chevy_impala_1959": '28.0"',
        "chevy_impala_1960": '28.0"',
        "citroen_ds23_1973": '25.6"',
        "desoto_firedome_1959": '28.0"',
        "dodge_lancer_1957": '28.0"',
        "ford_staff_car_1942": '28.0"',
        "hudson_hornet_1952": '28.3"',
        "lincoln_zephyr_1937": '28.7"',
        "lincoln_presidential_1950": '29.9"',
        "oldsmobile_88_1959": '28.3"',
        "oldsmobile_toronado_1966": '28.3"',
        "peel_p50_1963": '14.2"',
        "peel_trident_1965": '15.0"',
        "peugeot_404_berline_1964": '25.2"',
        "pontiac_catalina_1960": '28.3"',
        "tucker_torpedo_1948": '29.1"',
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
            "vehicle_id": vid,
            "vehicle": vspec.get("short_name") or vspec.get("name") or vid,
            "run_name": r.get("name") or "",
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

    # 2. Schema.org Dataset + WebApplication + BreadcrumbList + FAQPage JSON-LD
    veh_names = [v.get("short_name") or v.get("name") for v in index_doc.get("vehicles") or []]
    faq_items = [
        (
            "How much highway MPG does a tonneau cover actually save on a pickup truck?",
            "In Boxfish full-scale OpenFOAM 3D CFD tests at 70 mph, flush folding tonneau covers save roughly 2% to 4% aerodynamic drag (+0.2 to +0.5 MPG on modern midsize/full-size pickups), while removing a factory front chin air dam or adding tall rooftop cargo costs significantly more fuel than a tonneau recovers.",
        ),
        (
            "How far behind an 18-wheeler do you get highway drafting fuel savings, and what happens in crosswinds?",
            "In calm 0-degree headwinds at 70 mph, Boxfish CFD shows a car or pickup still saves 41% to 43% aerodynamic drag at a safe 100 ft (1-second) following distance behind a 53-ft semi-trailer (and up to 73% to 82% at an unsafe 10 ft tailgate). However, even a moderate 12 to 25 mph crosswind (+10 to +20 deg yaw) blows the semi's wake sideways out of the lane and eliminates drafting savings at 50 to 100 ft.",
        ),
        (
            "How much aerodynamic drag does 3-truck semi-truck platooning save?",
            "Boxfish isolated per-truck OpenFOAM simulations of three full 53-ft Class 8 semi-trucks (2004 Century, 2016 Cascadia, 2012 Coronado) at 70 mph show 23.8% convoy-wide drag savings at 100 ft, 28.5% at 50 ft, 33.9% at 25 ft, and 44.4% (-219 hp) at 10 ft — with the middle truck cutting up to 63.1% of its solo aerodynamic drag.",
        ),
        (
            "What happens aerodynamically when a pickup truck passes a flat-front 18-wheeler?",
            "In Boxfish 6.4M-cell Detailed 2x passing simulations of a loaded 2020 Honda Ridgeline passing a 1990 Freightliner FLA cabover at 70 mph, the passing pickup's drag drops 44.7% in the rear wake, rebounds alongside the trailer, and spikes to +48.7% above solo (2.69x rear-wake drag) with doubled lift when hitting the cab's high-pressure bow wave.",
        ),
        (
            "How much drag do semi-trailer side skirts and rear boat-tails save?",
            "On a 2004 Freightliner Century pulling a 53-ft dry van at 70 mph, Boxfish CFD measured -6.6% drag from trailer side skirts, -8.0% from a rear boat-tail, -13.5% combined (cleaner than a bobtail tractor alone), and -17.1% (Cd 0.506) with the full optimal trailer aero stack.",
        ),
        (
            "How are Boxfish OpenFOAM CFD simulations validated and licensed?",
            "All simulations run full-scale 3D OpenFOAM ESI v2606 (k-omega SST RANS from 2M to 6.5M cells plus 13M to 17M cell transient IDDES ULTIMATE runs with moving road, spinning wheels, and virtual acoustic microphones). The dataset, static HTML tables, and CSV are free and open under CC BY-NC-SA 4.0.",
        ),
    ]
    dataset_node = {
        "@type": "Dataset",
        "name": "Boxfish — OpenFOAM 3D Vehicle Wind Tunnel & CFD Aerodynamics Dataset",
        "description": (
            f"Open, full-scale OpenFOAM ESI v2606 3D computational fluid dynamics (CFD) wind tunnel dataset "
            f"covering {len(rows)} completed runs across {len(veh_names)} vehicles & multi-vehicle experiments "
            f"({', '.join(veh_names[:14])}{', and more' if len(veh_names) > 14 else ''}) — measuring drag Cd/CdA, "
            f"highway MPG, crosswind stability & rollover, Class 8 18-wheeler trailer aero, 3-truck platooning, "
            f"highway drafting, passing semi-trucks, 300 mph land-speed streamliners, and IDDES aeroacoustics."
        ),
        "url": f"{base_url}/#megachart",
        "sameAs": f"{base_url}/data/mega-chart.html",
        "isAccessibleForFree": True,
        "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "creator": {"@type": "Organization", "@id": "https://tripofisch.com/#organization", "name": "TripoFisch", "url": "https://tripofisch.com/"},
        "publisher": {"@id": "https://tripofisch.com/#organization"},
        "dateModified": generated_iso,
        "keywords": [
            "OpenFOAM CFD", "vehicle aerodynamics database", "drag coefficient Cd CdA",
            "Honda Ridgeline aerodynamics MPG", "2024 Toyota Tacoma drag coefficient",
            "tonneau cover MPG", "roof rack drag", "rooftop tent aerodynamics",
            "18-wheeler semi truck aerodynamics", "trailer side skirts boat tail MPG",
            "3-truck semi platooning CFD", "highway drafting distance behind semi truck",
            "passing an 18-wheeler aerodynamics bow wave", "crosswind rollover CFD",
            "SuperFastMatt SF1 Bonneville 300 mph CFD", "Caterham R500 aerodynamics",
            "Ford F-150 Raptor Silverado Wrangler Forester El Camino CFD", "Boxfish TripoFisch",
        ],
        "variableMeasured": [
            "Drag Coefficient (Cd)", "Drag Area (CdA m^2)", "Aerodynamic Drag Force (N)",
            "Estimated Highway Fuel Economy (MPG)", "Aerodynamic Power (HP)",
            "Lift Coefficient (Cl)", "Crosswind Side Force Coefficient (Cs)",
            "Aeroacoustic Wind Noise (dBA / dB)", "Finite-Volume Mesh Cell Count",
            "Per-Vehicle Isolated Platooning & Passing Drag Force (N)",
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
            {
                "@type": "DataDownload",
                "encodingFormat": "text/markdown",
                "contentUrl": f"{base_url}/llms-full.txt",
                "name": "Boxfish AI & LLM Full Findings Briefing (Markdown)",
            },
        ],
    }
    faq_node = {
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": q,
                "acceptedAnswer": {"@type": "Answer", "text": a},
            }
            for q, a in faq_items
        ],
    }
    app_jsonld_obj = {
        "@context": "https://schema.org",
        "@graph": [
            dataset_node,
            {
                "@type": "WebApplication",
                "name": "Boxfish 3D Vehicle Wind Tunnel Explorer",
                "url": f"{base_url}/",
                "applicationCategory": "EngineeringApplication",
                "operatingSystem": "Web Browser (WebGL)",
                "screenshot": "https://tripofisch.com/assets/boxfish-ridgeline-streamers.jpg",
                "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
            },
            {
                "@type": "BreadcrumbList",
                "itemListElement": [
                    {"@type": "ListItem", "position": 1, "name": "TripoFisch", "item": "https://tripofisch.com/"},
                    {"@type": "ListItem", "position": 2, "name": "Boxfish", "item": "https://tripofisch.com/boxfish/"},
                    {"@type": "ListItem", "position": 3, "name": "Interactive 3D Wind Tunnel", "item": f"{base_url}/"},
                ],
            },
            faq_node,
        ],
    }
    app_jsonld_tag = f'<script type="application/ld+json">\n{json.dumps(app_jsonld_obj, indent=2)}\n</script>'

    # Inject live JSON-LD into exported index.html
    idx_html_path = out_dir / "index.html"
    if idx_html_path.exists():
        raw_html = idx_html_path.read_text(encoding="utf-8")
        if "<!-- BOXFISH_JSONLD -->" in raw_html:
            idx_html_path.write_text(raw_html.replace("<!-- BOXFISH_JSONLD -->", app_jsonld_tag), encoding="utf-8")

    # Group rows by vehicle_id for per-vehicle static SEO dossier pages & Mega Chart directory
    esc = html_lib.escape
    umami_tag = '<script defer src="/u/script.js" data-website-id="e683271e-79c6-4a90-a35f-d687b6d03cec" data-host-url="/u" data-do-not-track="true" data-performance="true"></script>'
    rows_by_vid: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_vid.setdefault(row["vehicle_id"], []).append(row)

    # Pick a nice preview image per vehicle from exported run renders if present
    runs_by_id = {r["id"]: r for r in runs}
    veh_preview_url: dict[str, str] = {}
    for vid, vrows in rows_by_vid.items():
        chosen = "https://tripofisch.com/assets/boxfish-ridgeline-streamers.jpg"
        # Prefer 70 mph 0 deg calm run with a rendered preview image
        ordered_vr = sorted(
            vrows,
            key=lambda x: (
                0 if (x["speed_mph"] == 70 and abs(x["yaw_deg"]) < 0.5) else 1,
                0 if x["mesh_tier"] == "ULTIMATE" else (1 if x["mesh_tier"] == "Detailed 2x" else 2),
                x["drag_n"] if x["drag_n"] is not None else 1e9,
            ),
        )
        for vr in ordered_vr:
            r_obj = runs_by_id.get(vr["run_id"]) or {}
            rends = r_obj.get("renders") or {}
            for rk in ("hero_iso", "cp_3d", "iso_cp", "slices_overview", "y3_centerline_u_mag"):
                if rends.get(rk):
                    chosen = f"{base_url}/{rends[rk].lstrip('./')}"
                    break
            else:
                # Check standard exported render path on disk
                rdir = data_dir / "runs" / vr["run_id"]
                for fn in ("hero_iso.png", "cp_iso.png", "slices/y3_centerline_u_mag.png", "slices/z3_doors_u_mag.png"):
                    if (rdir / fn).exists():
                        chosen = f"{base_url}/data/runs/{vr['run_id']}/{fn}"
                        break
            if chosen != "https://tripofisch.com/assets/boxfish-ridgeline-streamers.jpg":
                break
        veh_preview_url[vid] = chosen

    def _render_tr(row: dict[str, Any], link_prefix: str = "../") -> str:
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
        tds.append(
            f'<td><a href="{link_prefix}#run={esc(row["run_id"])}" data-umami-event="boxfish_static_open_3d">Open 3D &amp; Slices →</a></td>'
        )
        return (
            f'<tr data-vid="{esc(row["vehicle_id"])}" data-tier="{esc(row["mesh_tier"])}">'
            + "".join(tds)
            + "</tr>"
        )

    # 3. Dedicated Zero-JS Per-Vehicle & Scenario SEO Dossier Pages (data/vehicles/<vid>.html)
    veh_dir = data_dir / "vehicles"
    veh_dir.mkdir(parents=True, exist_ok=True)
    sorted_vids = sorted(rows_by_vid.keys(), key=lambda v: (vehicles.get(v, {}).get("short_name") or v).lower())

    veh_dir_cards = []
    veh_leaderboard_md = []
    sitemap_urls: list[tuple[str, str, str]] = [
        (f"{base_url}/", "1.0", "daily"),
        (f"{base_url}/data/mega-chart.html", "0.95", "daily"),
        (f"{base_url}/llms.txt", "0.7", "daily"),
        (f"{base_url}/llms-full.txt", "0.75", "daily"),
        (f"{base_url}/data/boxfish_cfd_results.csv", "0.8", "daily"),
    ]

    shared_static_css = """
    body{margin:0;padding:20px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#0b0f17;color:#e6edf7;font-size:13px;line-height:1.5;}
    a{color:#38bdf8;} a:hover{color:#7dd3fc;}
    header,section,footer{max-width:1440px;margin:0 auto 18px;}
    h1{margin:0 0 6px;font-size:24px;color:#f8fafc;}
    h2{margin:18px 0 10px;font-size:17px;color:#f1f5f9;}
    .crumb{font-size:12px;color:#94a3b8;margin-bottom:8px;}
    .meta{color:#94a3b8;margin:0 0 12px;}
    .links{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px;}
    .links a{background:#131926;border:1px solid #263148;padding:7px 12px;border-radius:7px;text-decoration:none;font-weight:600;}
    .links a.primary{background:#0284c7;border-color:#38bdf8;color:#fff;}
    .kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;margin:14px 0;}
    .kpi{background:#111827;border:1px solid #233048;border-radius:9px;padding:10px 12px;}
    .kpi .k{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:#94a3b8;}
    .kpi .v{font-size:19px;font-weight:700;color:#f8fafc;margin-top:2px;}
    .kpi .s{font-size:11.5px;color:#94a3b8;margin-top:2px;}
    .veh-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:9px;margin:10px 0 18px;}
    .veh-card{display:block;background:#111827;border:1px solid #233048;border-radius:8px;padding:9px 11px;text-decoration:none;color:#e2e8f0;}
    .veh-card:hover{border-color:#38bdf8;background:#162033;}
    .veh-card strong{display:block;color:#f8fafc;font-size:13px;margin-bottom:3px;}
    .veh-card span{font-size:11.5px;color:#94a3b8;}
    .filter-bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:0 auto 10px;max-width:1440px;background:#111827;border:1px solid #233048;padding:10px 12px;border-radius:8px;}
    .filter-bar input,.filter-bar select{background:#0b1120;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:6px 10px;font-size:12.5px;}
    .wrap{overflow:auto;border:1px solid #263148;border-radius:8px;background:#0f1522;max-width:1440px;margin:0 auto;}
    table{border-collapse:collapse;width:max-content;min-width:100%;font-size:12px;}
    th,td{padding:6px 9px;border-bottom:1px solid #1e293b;border-right:1px solid #1a2233;text-align:left;white-space:nowrap;}
    thead th{position:sticky;top:0;background:#141c2d;color:#cbd5e1;font-weight:700;cursor:pointer;user-select:none;}
    thead th:hover{background:#1d2a42;color:#fff;}
    tbody tr:nth-child(even){background:rgba(19,25,38,0.55);}
    td.abs{color:#475569;text-align:center;}
    td.na{color:#64748b;font-style:italic;}
    .faq{background:#111827;border:1px solid #233048;border-radius:9px;padding:14px 16px;}
    .faq details{border-top:1px solid #1e293b;padding:8px 0;}
    .faq details:first-of-type{border-top:none;}
    .faq summary{cursor:pointer;font-weight:600;color:#f8fafc;}
    .faq p{margin:6px 0 0;color:#cbd5e1;}
    """

    th_cells = "".join(f'<th scope="col">{esc(lbl)}</th>' for _, lbl in csv_cols[:-1]) + '<th scope="col">Interactive 3D &amp; Slices</th>'

    for vid in sorted_vids:
        vrows = rows_by_vid[vid]
        vspec = vehicles.get(vid) or {"id": vid, "name": vid, "short_name": vid}
        vname = vspec.get("name") or vspec.get("short_name") or vid
        vshort = vspec.get("short_name") or vname
        vsub = vspec.get("subtitle") or "OpenFOAM ESI v2606 Full-Scale 3D Wind Tunnel Dataset"

        calm70 = [x for x in vrows if x["speed_mph"] == 70 and abs(x["yaw_deg"]) < 0.5 and x["drag_n"] is not None]
        calm70_sorted = sorted(calm70, key=lambda x: x["drag_n"])
        stock70 = _find_stock_base(vid, "eng_aero", 70) or _find_stock_base(vid, "quick_aero", 70)
        s_cd = round(float((stock70.get("metrics") or {}).get("cd")), 4) if stock70 and (stock70.get("metrics") or {}).get("cd") is not None else (calm70_sorted[0]["cd"] if calm70_sorted else None)
        s_cda = round(float((stock70.get("metrics") or {}).get("cda_m2")), 3) if stock70 and (stock70.get("metrics") or {}).get("cda_m2") is not None else (calm70_sorted[0]["cda_m2"] if calm70_sorted else None)
        s_fd = round(float((stock70.get("metrics") or {}).get("drag_n")), 1) if stock70 and (stock70.get("metrics") or {}).get("drag_n") is not None else (calm70_sorted[0]["drag_n"] if calm70_sorted else None)
        s_hp = round(float((stock70.get("metrics") or {}).get("aero_power_hp")), 1) if stock70 and (stock70.get("metrics") or {}).get("aero_power_hp") is not None else (calm70_sorted[0]["aero_power_hp"] if calm70_sorted else None)
        best70 = calm70_sorted[0] if calm70_sorted else None
        worst70 = calm70_sorted[-1] if calm70_sorted else None
        hero_rid = (stock70["id"] if stock70 else (best70["run_id"] if best70 else vrows[0]["run_id"]))

        v_url = f"{base_url}/data/vehicles/{vid}.html"
        sitemap_urls.append((v_url, "0.85", "weekly"))

        summary_bits = [f"{len(vrows)} CFD runs"]
        if s_cd is not None:
            summary_bits.append(f"Cd {s_cd:.3f}")
        if s_fd is not None:
            summary_bits.append(f"{s_fd:,.0f} N @ 70 mph")
        veh_dir_cards.append(
            f'<a class="veh-card" href="./vehicles/{esc(vid)}.html" data-umami-event="boxfish_open_vehicle_dossier" data-umami-event-vehicle="{esc(vid)}">'
            f'<strong>{esc(vshort)}</strong>'
            f'<span>{esc(" · ".join(summary_bits))}</span>'
            f'</a>'
        )
        veh_leaderboard_md.append(
            f"| [{vshort}]({v_url}) | {len(vrows)} | {f'{s_cd:.4f}' if s_cd is not None else '—'} | "
            f"{f'{s_cda:.3f} m²' if s_cda is not None else '—'} | "
            f"{f'{s_fd:,.1f} N' if s_fd is not None else '—'} | "
            f"{f'{s_hp:.1f} hp' if s_hp is not None else '—'} |"
        )

        v_jsonld = {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "Dataset",
                    "name": f"{vname} — Boxfish OpenFOAM 3D CFD Aerodynamics Dataset",
                    "description": (
                        f"Full-scale OpenFOAM 3D CFD wind-tunnel measurements for the {vname} ({len(vrows)} completed runs): "
                        f"drag coefficient Cd {s_cd if s_cd is not None else 'measured'}, drag force, highway MPG impact, "
                        f"crosswind yaw stability, lift, and interactive 3D airflow streamers."
                    ),
                    "url": v_url,
                    "isAccessibleForFree": True,
                    "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                    "creator": {"@type": "Organization", "@id": "https://tripofisch.com/#organization", "name": "TripoFisch", "url": "https://tripofisch.com/"},
                    "publisher": {"@id": "https://tripofisch.com/#organization"},
                    "dateModified": generated_iso,
                    "isPartOf": {"@type": "Dataset", "name": "Boxfish — OpenFOAM 3D Vehicle Wind Tunnel & CFD Aerodynamics Dataset", "url": f"{base_url}/data/mega-chart.html"},
                    "distribution": [
                        {"@type": "DataDownload", "encodingFormat": "text/csv", "contentUrl": f"{base_url}/data/boxfish_cfd_results.csv", "name": "Boxfish Full CSV Dataset"},
                    ],
                },
                {
                    "@type": "BreadcrumbList",
                    "itemListElement": [
                        {"@type": "ListItem", "position": 1, "name": "TripoFisch", "item": "https://tripofisch.com/"},
                        {"@type": "ListItem", "position": 2, "name": "Boxfish", "item": "https://tripofisch.com/boxfish/"},
                        {"@type": "ListItem", "position": 3, "name": "Mega Chart of Doom", "item": f"{base_url}/data/mega-chart.html"},
                        {"@type": "ListItem", "position": 4, "name": vshort, "item": v_url},
                    ],
                },
            ],
        }
        v_og_img = veh_preview_url.get(vid, "https://tripofisch.com/assets/boxfish-ridgeline-streamers.jpg")
        v_tr_lines = [_render_tr(vr, link_prefix="../../") for vr in vrows]
        v_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{esc(vname)} — OpenFOAM CFD Wind Tunnel Results, Cd, Drag &amp; MPG · Boxfish</title>
  <meta name="description" content="{esc(vname)} full-scale OpenFOAM 3D CFD aerodynamics ({len(vrows)} runs): {f'Cd {s_cd:.4f}, {s_fd:,.1f} N ({s_hp:.1f} hp) at 70 mph, ' if s_cd is not None and s_fd is not None else ''}aftermarket accessories, crosswind yaw stability, and interactive 3D wind-tunnel streamers." />
  <meta name="author" content="TripoFisch" />
  <meta name="theme-color" content="#0b0f17" />
  <meta name="robots" content="index,follow,max-image-preview:large,max-snippet:-1,max-video-preview:-1" />
  <link rel="canonical" href="{esc(v_url)}" />
  <link rel="alternate" type="text/csv" title="Boxfish Full CFD Dataset (CSV)" href="../boxfish_cfd_results.csv" />
  <link rel="alternate" type="text/markdown" title="Boxfish AI &amp; LLM Briefing" href="../../llms-full.txt" />
  <meta property="og:site_name" content="TripoFisch" />
  <meta property="og:type" content="article" />
  <meta property="og:title" content="{esc(vname)} — OpenFOAM 3D CFD Wind Tunnel Results ({len(vrows)} Runs)" />
  <meta property="og:description" content="{esc(vsub)} · {len(vrows)} full-scale OpenFOAM CFD runs with drag, Cd, CdA, crosswind yaw, and 3D streamers." />
  <meta property="og:url" content="{esc(v_url)}" />
  <meta property="og:image" content="{esc(v_og_img)}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{esc(vshort)} — Boxfish OpenFOAM CFD Results" />
  <meta name="twitter:image" content="{esc(v_og_img)}" />
  <script type="application/ld+json">
{json.dumps(v_jsonld, indent=2)}
  </script>
  {umami_tag}
  <style>{shared_static_css}</style>
</head>
<body>
  <header>
    <div class="crumb"><a href="https://tripofisch.com/">TripoFisch</a> › <a href="https://tripofisch.com/boxfish/">Boxfish</a> › <a href="../mega-chart.html">Mega Chart of Doom</a> › {esc(vshort)}</div>
    <h1>{esc(vname)} — OpenFOAM 3D CFD Wind Tunnel Results</h1>
    <p class="meta">{esc(vsub)} · Updated {esc(generated_iso)} · Open data under CC BY-NC-SA 4.0.</p>
    <nav class="links" aria-label="Vehicle navigation">
      <a class="primary" href="../../#run={esc(hero_rid)}" data-umami-event="boxfish_dossier_open_3d" data-umami-event-vehicle="{esc(vid)}">Open {esc(vshort)} in 3D Wind Tunnel →</a>
      <a href="../mega-chart.html">← All Vehicles (Mega Chart)</a>
      <a href="https://tripofisch.com/boxfish/findings/">Engineering Findings Report</a>
      <a href="../boxfish_cfd_results.csv" download data-umami-event="boxfish_download_csv">Download Full CSV ↓</a>
    </nav>
    <div class="kpi-grid">
      <div class="kpi"><div class="k">Completed CFD Runs</div><div class="v">{len(vrows)}</div><div class="s">Full-scale OpenFOAM ESI v2606</div></div>
      <div class="kpi"><div class="k">70 mph Calm Cd / CdA</div><div class="v">{f"{s_cd:.4f}" if s_cd is not None else "—"}</div><div class="s">{f"CdA {s_cda:.3f} m²" if s_cda is not None else "See table below"}</div></div>
      <div class="kpi"><div class="k">70 mph Calm Drag</div><div class="v">{f"{s_fd:,.1f} N" if s_fd is not None else "—"}</div><div class="s">{f"{s_hp:.1f} aero hp at 70 mph" if s_hp is not None else "Multi-speed / yaw dataset"}</div></div>
      <div class="kpi"><div class="k">Lowest → Highest 70 mph 0°</div><div class="v">{f"{best70['drag_n']:,.0f} → {worst70['drag_n']:,.0f} N" if best70 and worst70 else "—"}</div><div class="s">{esc(best70['run_name'][:52]) if best70 else "Click any row for 3D streamers"}</div></div>
    </div>
  </header>
  <main class="wrap">
    <table aria-label="{esc(vname)} OpenFOAM CFD Results">
      <caption>Complete Boxfish OpenFOAM CFD runs for {esc(vname)} ({len(vrows)} runs).</caption>
      <thead><tr>{th_cells}</tr></thead>
      <tbody>
        {"".join(v_tr_lines)}
      </tbody>
    </table>
  </main>
  <footer style="max-width:1440px;margin:18px auto 0;color:#8b9bb4;font-size:11.5px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;">
    <span><a href="https://tripofisch.com/">TripoFisch</a> · <a href="https://tripofisch.com/boxfish/">Boxfish Overview</a> · <a href="../mega-chart.html">Full Mega Chart ({len(rows)} Runs)</a> · <a href="../../llms-full.txt">AI Briefing</a></span>
    <span>CC BY-NC-SA 4.0 · Cookie-free analytics · <a href="https://tripofisch.com/privacy/">Privacy</a></span>
  </footer>
</body>
</html>
"""
        (veh_dir / f"{vid}.html").write_text(v_html, encoding="utf-8")

    # 4. Supercharged Zero-JS Semantic HTML5 Mega Chart (data/mega-chart.html) + Progressive Filter/Sort
    tr_lines = [_render_tr(row, link_prefix="../") for row in rows]
    veh_select_opts = "".join(
        f'<option value="{esc(vid)}">{esc(vehicles.get(vid, {}).get("short_name") or vid)} ({len(rows_by_vid[vid])})</option>'
        for vid in sorted_vids
    )
    faq_html = "".join(
        f"<details><summary>{esc(q)}</summary><p>{esc(a)}</p></details>"
        for q, a in faq_items
    )
    mega_jsonld_obj = {
        "@context": "https://schema.org",
        "@graph": [
            dataset_node,
            {
                "@type": "BreadcrumbList",
                "itemListElement": [
                    {"@type": "ListItem", "position": 1, "name": "TripoFisch", "item": "https://tripofisch.com/"},
                    {"@type": "ListItem", "position": 2, "name": "Boxfish", "item": "https://tripofisch.com/boxfish/"},
                    {"@type": "ListItem", "position": 3, "name": "Mega Chart of Doom", "item": f"{base_url}/data/mega-chart.html"},
                ],
            },
            faq_node,
        ],
    }
    mega_jsonld_tag = f'<script type="application/ld+json">\n{json.dumps(mega_jsonld_obj, indent=2)}\n</script>'

    mega_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Boxfish Mega Chart of Doom — Complete OpenFOAM Vehicle CFD Database ({len(rows)} Runs) · TripoFisch</title>
  <meta name="description" content="Complete crawlable &amp; searchable OpenFOAM 3D CFD wind tunnel aerodynamics table ({len(rows)} runs across {len(sorted_vids)} vehicles &amp; experiments): pickups, SUVs, 18-wheelers, 3-truck platooning, highway drafting, passing semis, 300 mph streamliners, drag Cd/CdA, highway MPG, crosswinds &amp; wind noise." />
  <meta name="author" content="TripoFisch" />
  <meta name="theme-color" content="#0b0f17" />
  <meta name="robots" content="index,follow,max-image-preview:large,max-snippet:-1,max-video-preview:-1" />
  <link rel="canonical" href="{base_url}/data/mega-chart.html" />
  <link rel="sitemap" type="application/xml" title="Boxfish CFD Sitemap" href="../sitemap.xml" />
  <link rel="alternate" type="text/csv" title="Boxfish Full CFD Dataset (CSV)" href="./boxfish_cfd_results.csv" />
  <link rel="alternate" type="application/json" title="Boxfish CFD Index (JSON)" href="./index.json" />
  <link rel="alternate" type="text/markdown" title="Boxfish AI &amp; LLM Dataset Index" href="../llms.txt" />
  <link rel="alternate" type="text/markdown" title="Boxfish AI &amp; LLM Full Briefing" href="../llms-full.txt" />
  <meta property="og:site_name" content="TripoFisch" />
  <meta property="og:type" content="website" />
  <meta property="og:title" content="Boxfish Mega Chart of Doom — {len(rows)} Full-Scale OpenFOAM 3D CFD Runs" />
  <meta property="og:description" content="Open full-scale OpenFOAM CFD wind tunnel table ({len(rows)} runs across {len(sorted_vids)} vehicles): pickups, 18-wheelers, 3-truck platooning, highway drafting, passing semis, roof racks, tonneaus &amp; 300 mph streamliners." />
  <meta property="og:url" content="{base_url}/data/mega-chart.html" />
  <meta property="og:image" content="https://tripofisch.com/assets/boxfish-ridgeline-streamers.jpg" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="Boxfish Mega Chart of Doom — {len(rows)} OpenFOAM CFD Runs" />
  <meta name="twitter:image" content="https://tripofisch.com/assets/boxfish-ridgeline-streamers.jpg" />
  {mega_jsonld_tag}
  {umami_tag}
  <style>{shared_static_css}</style>
</head>
<body>
  <header>
    <div class="crumb"><a href="https://tripofisch.com/">TripoFisch</a> › <a href="https://tripofisch.com/boxfish/">Boxfish</a> › Mega Chart of Doom</div>
    <h1>Boxfish Mega Chart of Doom — Complete OpenFOAM CFD Database ({len(rows)} Runs)</h1>
    <p class="meta">Updated {esc(generated_iso)} · {len(rows)} full-scale OpenFOAM ESI v2606 3D wind-tunnel simulations across {len(sorted_vids)} vehicles &amp; multi-vehicle experiments (pickups, SUVs, classics, Class 8 18-wheelers, 3-truck platooning, highway drafting, passing semis, and 300 mph streamliners). Pure semantic HTML5 for instant indexing, search, and AI analysis · Licensed CC BY-NC-SA 4.0.</p>
    <nav class="links" aria-label="Dataset links">
      <a class="primary" href="../#megachart" data-umami-event="boxfish_static_to_app_megachart">Open Interactive 3D &amp; Mega Chart App →</a>
      <a href="https://tripofisch.com/boxfish/findings/" data-umami-event="boxfish_open_findings">Engineering Findings Report</a>
      <a href="../">3D Wind Tunnel &amp; Configurator</a>
      <a href="./boxfish_cfd_results.csv" download data-umami-event="boxfish_download_csv">Download Full CSV ↓</a>
      <a href="./index.json" data-umami-event="boxfish_open_json">JSON Index</a>
      <a href="../llms.txt" data-umami-event="boxfish_open_llms">llms.txt</a>
      <a href="../llms-full.txt" data-umami-event="boxfish_open_llms_full">llms-full.txt</a>
      <a href="../sitemap.xml">sitemap.xml</a>
    </nav>
  </header>

  <section aria-label="Browse by Vehicle or Experiment">
    <h2>Per-Vehicle &amp; Multi-Vehicle Wind Tunnel Dossiers ({len(sorted_vids)})</h2>
    <div class="veh-grid">
      {"".join(veh_dir_cards)}
    </div>
  </section>

  <div class="filter-bar" aria-label="Filter and search results table">
    <input type="search" id="mc-search" placeholder="Search vehicle, mod, drafting, platoon, 200 mph, crosswind..." style="min-width:290px;flex:1;" aria-label="Search CFD table" />
    <select id="mc-veh" aria-label="Filter by vehicle">
      <option value="">All {len(sorted_vids)} Vehicles &amp; Scenarios ({len(rows)} runs)</option>
      {veh_select_opts}
    </select>
    <select id="mc-tier" aria-label="Filter by mesh tier">
      <option value="">All Mesh Tiers</option>
      <option value="ULTIMATE">ULTIMATE (13–17M cells + IDDES Audio)</option>
      <option value="Detailed 2x">Detailed 2x (4.5–8M cells + Prism)</option>
      <option value="Quick Aero">Quick Aero (2–4M cells)</option>
    </select>
    <span id="mc-count" style="color:#94a3b8;font-size:12px;">Showing {len(rows)} of {len(rows)} runs · Click any column header to sort</span>
  </div>

  <main class="wrap">
    <table id="mc-table" aria-label="Boxfish Complete OpenFOAM CFD Results Table">
      <caption>Complete Boxfish OpenFOAM 3D CFD aerodynamics results ({len(rows)} completed runs) with mesh tier, solver details, cell counts, speed, yaw angle, mounted accessories, estimated highway MPG, drag, Cd, CdA, lift, side force, and aeroacoustic wind noise.</caption>
      <thead><tr>{th_cells}</tr></thead>
      <tbody>
        {"".join(tr_lines)}
      </tbody>
    </table>
  </main>

  <section class="faq" aria-label="Frequently Asked Aerodynamics Questions" style="margin-top:20px;">
    <h2 style="margin-top:0;">Key Wind-Tunnel Questions &amp; Findings (OpenFOAM CFD)</h2>
    {faq_html}
  </section>

  <footer style="max-width:1440px;margin:16px auto 0;color:#8b9bb4;font-size:11.5px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;">
    <span><a href="https://tripofisch.com/">TripoFisch</a> · <a href="https://tripofisch.com/boxfish/">Boxfish Overview</a> · <a href="https://tripofisch.com/boxfish/findings/">Findings</a> · <a href="https://tripofisch.com/fish/boxfish/">About the Boxfish</a></span>
    <span>CC BY-NC-SA 4.0 · Cookie-free usage analytics · <a href="https://tripofisch.com/privacy/">Privacy</a></span>
  </footer>

  <script>
  (function(){{
    const tbl = document.getElementById('mc-table');
    if (!tbl) return;
    const tbody = tbl.tBodies[0];
    const allRows = Array.from(tbody.rows);
    const qEl = document.getElementById('mc-search');
    const vEl = document.getElementById('mc-veh');
    const tEl = document.getElementById('mc-tier');
    const cEl = document.getElementById('mc-count');
    function applyFilter(){{
      const q = (qEl.value || '').trim().toLowerCase();
      const v = vEl.value || '';
      const t = tEl.value || '';
      let vis = 0;
      for (const tr of allRows){{
        const ok = (!v || tr.dataset.vid === v) && (!t || tr.dataset.tier === t) && (!q || tr.textContent.toLowerCase().includes(q));
        tr.style.display = ok ? '' : 'none';
        if (ok) vis++;
      }}
      cEl.textContent = 'Showing ' + vis + ' of ' + allRows.length + ' runs · Click any column header to sort';
    }}
    qEl.addEventListener('input', applyFilter);
    vEl.addEventListener('change', applyFilter);
    tEl.addEventListener('change', applyFilter);
    let sortCol = -1, sortAsc = true;
    Array.from(tbl.tHead.rows[0].cells).forEach((th, idx) => {{
      th.addEventListener('click', () => {{
        if (sortCol === idx) sortAsc = !sortAsc; else {{ sortCol = idx; sortAsc = true; }}
        const sorted = allRows.slice().sort((a, b) => {{
          const ta = a.cells[idx].textContent.trim();
          const tb = b.cells[idx].textContent.trim();
          const na = parseFloat(ta.replace(/,/g, '')), nb = parseFloat(tb.replace(/,/g, ''));
          if (!Number.isNaN(na) && !Number.isNaN(nb)) return sortAsc ? na - nb : nb - na;
          return sortAsc ? ta.localeCompare(tb) : tb.localeCompare(ta);
        }});
        const frag = document.createDocumentFragment();
        sorted.forEach(r => frag.appendChild(r));
        tbody.appendChild(frag);
      }});
    }});
  }})();
  </script>
</body>
</html>
"""
    (data_dir / "mega-chart.html").write_text(mega_html, encoding="utf-8")

    # 5. Boxfish XML Sitemap (/boxfish/app/sitemap.xml)
    lastmod_day = generated_iso[:10]
    sm_entries = "\n".join(
        f"  <url>\n    <loc>{esc(u)}</loc>\n    <lastmod>{lastmod_day}</lastmod>\n    <changefreq>{freq}</changefreq>\n    <priority>{prio}</priority>\n  </url>"
        for u, prio, freq in sitemap_urls
    )
    sitemap_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
{sm_entries}
</urlset>
"""
    (out_dir / "sitemap.xml").write_text(sitemap_xml, encoding="utf-8")

    # 6. llms.txt (AI / LLM index at /boxfish/app/llms.txt) + llms-full.txt (Full Citation Briefing)
    veh_links_md = "\n".join(
        f"- **[{vehicles.get(vid, {}).get('short_name') or vid}]({base_url}/data/vehicles/{vid}.html)**: {len(rows_by_vid[vid])} completed OpenFOAM CFD runs"
        for vid in sorted_vids
    )
    llms_txt = f"""# Boxfish — OpenFOAM 3D Vehicle Wind Tunnel & CFD Aerodynamics Database

> Boxfish (*Ostracion cubicus*) by TripoFisch is an open, full-scale 3D OpenFOAM ESI v2606 computational fluid dynamics (CFD) aerodynamics, crosswind stability, platooning, drafting, passing, and aeroacoustics database covering {len(rows)} completed runs across {len(sorted_vids)} vehicles & multi-vehicle experiments. Licensed CC BY-NC-SA 4.0.

- **Interactive 3D Wind Tunnel Explorer:** {base_url}/
- **Engineering Findings Report ("What We Learned"):** https://tripofisch.com/boxfish/findings/
- **Interactive Sortable Mega Chart of Doom:** {base_url}/#megachart
- **Complete Zero-JS Static HTML Table & Vehicle Directory:** {base_url}/data/mega-chart.html
- **Full AI Citation & Leaderboard Briefing (Markdown):** {base_url}/llms-full.txt
- **Full Machine-Readable CSV Dataset:** {base_url}/data/boxfish_cfd_results.csv
- **Structured JSON Index:** {base_url}/data/index.json
- **XML Sitemap (all {len(sitemap_urls)} pages):** {base_url}/sitemap.xml
- **Per-Run Detailed JSON (isolated part forces, slices, acoustics):** `{base_url}/data/runs/<run_id>/detail.json`
- **Last Updated:** {generated_iso}
- **Total Completed Runs:** {len(rows)}

## Vehicles & Experiments Covered ({len(sorted_vids)} Dedicated Static Dossier Pages)
{veh_links_md}

## Simulation Fidelity Tiers
- **Quick Aero (~2.0–4.5M cells):** Steady k-ω SST RANS (450 iterations) for rapid screening, speed curves, and multi-vehicle sweeps.
- **Detailed 2x (~4.5–11.7M cells):** 2× finer mesh with 3 prism boundary layers (650 iterations) for crosswind yaw sweeps, lifts, tires, passing, and drafting validation.
- **ULTIMATE (~13–17M cells):** Level-4 roof/rack refinement, 3 prism layers, moving road & spinning wheels (`rotatingWallVelocity`), 600-iter RANS + transient IDDES aeroacoustics up to 3.3 kHz with playable virtual microphone WAV recordings.

## Column & Physics Conventions
- **Est. Hwy MPG** is computed strictly at 70 mph and ≤45° crosswind yaw against each vehicle's tier-matched 70 mph / 0° stock baseline using published EPA highway reference ratings per vehicle.
- **Yaw Angle:** 0° = calm headwind; +Yaw = wind hitting passenger side; −Yaw = wind hitting driver side; ±90° = broadside; 180° = tailwind.
- **Multi-Vehicle Force Isolation:** Every Highway Drafting, 3-Truck Platoon, and Passing 18-Wheeler run isolates per-vehicle Drag, Lift, and Side Force in `detail.json` (`part_breakdown`).
- **Deep links:** Any specific run opens directly in 3D at `{base_url}/#run=<run_id>`.
"""
    (out_dir / "llms.txt").write_text(llms_txt, encoding="utf-8")

    faq_md = "\n\n".join(f"### {q}\n{a}" for q, a in faq_items)
    llms_full_txt = f"""# Boxfish — Complete OpenFOAM 3D CFD Aerodynamics Briefing & Leaderboard

> Full citation-ready summary of all {len(rows)} completed full-scale OpenFOAM ESI v2606 wind-tunnel simulations across {len(sorted_vids)} vehicles & multi-vehicle experiments by TripoFisch (`https://tripofisch.com/boxfish/`). Open Data License: CC BY-NC-SA 4.0. Updated {generated_iso}.

## Fleet & Experiment Stock Leaderboard (70 mph / 0° Calm)

| Vehicle / Experiment | Runs | Stock Cd | Stock CdA | 70 mph Drag | Aero Power |
| :--- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(veh_leaderboard_md)}

## Headline Quantitative Findings (Citable)

{faq_md}

## Machine-Readable Endpoints
- Full CSV ({len(rows)} rows): {base_url}/data/boxfish_cfd_results.csv
- Full Zero-JS HTML Table: {base_url}/data/mega-chart.html
- JSON Manifest: {base_url}/data/index.json
- XML Sitemap: {base_url}/sitemap.xml
- Interactive 3D Explorer: {base_url}/
"""
    (out_dir / "llms-full.txt").write_text(llms_full_txt, encoding="utf-8")
    print(f"  Generated SEO/AI assets: boxfish_cfd_results.csv, mega-chart.html ({len(rows)} rows), {len(sorted_vids)} vehicle dossiers, sitemap.xml ({len(sitemap_urls)} URLs), llms.txt, llms-full.txt, and Dataset/FAQ JSON-LD")


if __name__ == "__main__":
    main()
