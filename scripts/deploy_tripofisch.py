#!/usr/bin/env python3
"""Atomically deploy the exported static Boxfish 3D Wind Tunnel Explorer from cfd-compute -> CT 703
(/srv/tripofisch/current/boxfish-app/), matching the TripoFisch sub-app deploy model.

Usage:
    python scripts/deploy_tripofisch.py              # Re-run incremental export on cfd-compute + deploy to CT 703
    python scripts/deploy_tripofisch.py --skip-export # Deploy already-exported /srv/cfd/static_export immediately
    python scripts/deploy_tripofisch.py --force-export # Force-rebuild all WebP & 3D binaries then deploy
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REMOTE_SUBDIR = "boxfish-app"
COMPUTE_EXPORT_DIR = "/srv/cfd/static_export"


def sync_frontend_and_export(force: bool = False) -> None:
    print("[1/3] Syncing static_app/, web/faceted.js, and export_static_site.py -> cfd-compute...")
    subprocess.run(["ssh", "cfd-compute", "mkdir -p /opt/cfd-studio/static_app/vendor"], check=True)
    subprocess.run(
        ["scp", "-r", str(REPO_ROOT / "static_app") + "/.", "cfd-compute:/opt/cfd-studio/static_app/"],
        check=True,
    )
    subprocess.run(
        ["scp", str(REPO_ROOT / "web" / "faceted.js"), "cfd-compute:/opt/cfd-studio/web/faceted.js"],
        check=True,
    )
    subprocess.run(
        ["scp", str(REPO_ROOT / "scripts" / "export_static_site.py"), "cfd-compute:/opt/cfd-studio/scripts/export_static_site.py"],
        check=True,
    )

    print("[2/3] Running static exporter on cfd-compute...")
    flag = " --force" if force else ""
    subprocess.run(
        [
            "ssh",
            "cfd-compute",
            f"/opt/cfd-studio/.venv/bin/python /opt/cfd-studio/scripts/export_static_site.py "
            f"--frontend /opt/cfd-studio/static_app --out {COMPUTE_EXPORT_DIR} --workers 12{flag}",
        ],
        check=True,
    )


def deploy_to_ct703() -> None:
    print(f"[3/3] Streaming {COMPUTE_EXPORT_DIR} from cfd-compute -> CT 703 (/srv/tripofisch/current/{REMOTE_SUBDIR})...")
    tar_proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "cfd-compute", f"tar -C {COMPUTE_EXPORT_DIR} -czf - ."],
        capture_output=True,
        check=True,
    )
    payload = tar_proc.stdout
    print(f"  Tarball ready: {len(payload) / (1024 * 1024):.2f} MB gzipped")

    remote_py = f"""
import hashlib, io, json, os, shutil, sys, tarfile, tempfile
from pathlib import Path

cur = Path('/srv/tripofisch/current').resolve()
assert cur.is_dir(), cur
target = cur / {REMOTE_SUBDIR!r}
staging = Path(tempfile.mkdtemp(prefix='.deploy-boxfish-', dir=str(cur)))
old = cur / '.old-boxfish-app'
try:
    os.chmod(staging, 0o755)
    data = sys.stdin.buffer.read()
    count = 0
    total_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            rel = Path(m.name)
            assert '..' not in rel.parts and not rel.is_absolute()
            dst = staging / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            for parent in dst.parents:
                if parent == staging or staging in parent.parents:
                    os.chmod(parent, 0o755)
            content = tar.extractfile(m).read()
            dst.write_bytes(content)
            os.chmod(dst, 0o644)
            count += 1
            total_bytes += len(content)
    assert (staging / 'index.html').is_file(), 'Missing index.html in bundle'
    assert (staging / 'data' / 'index.json').is_file(), 'Missing data/index.json in bundle'
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        target.rename(old)
    staging.rename(target)
    if old.exists():
        shutil.rmtree(old)
    print(json.dumps({{"target": str(target), "files": count, "bytes": total_bytes}}))
except Exception:
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    raise
"""
    b64 = base64.b64encode(remote_py.encode("utf-8")).decode("ascii")
    cmd = f"pct exec 703 -- python3 -c \"import base64; exec(base64.b64decode('{b64}').decode())\""
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "webserver", cmd],
        input=payload,
        capture_output=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout.decode("utf-8", errors="replace"))
        sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
        raise SystemExit(f"Upload to CT 703 failed (rc={proc.returncode})")
    res = json.loads(proc.stdout.decode("utf-8"))
    print(f"  Deployed {res['files']} files ({res['bytes'] / (1024 * 1024):.2f} MB) atomically to {res['target']}!")


def deploy_ui_only_to_ct703() -> None:
    """Fast 2-second spot update of frontend shell files (static_app/ + web/faceted.js) on CT 703 & cfd-compute."""
    import io, tarfile

    print("[ui-only] Packing static_app/ + web/faceted.js...")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for src in (REPO_ROOT / "static_app").rglob("*"):
            if src.is_file():
                rel = src.relative_to(REPO_ROOT / "static_app").as_posix()
                tar.add(src, arcname=rel)
        faceted = REPO_ROOT / "web" / "faceted.js"
        if faceted.exists():
            tar.add(faceted, arcname="faceted.js")
    payload = buf.getvalue()
    print(f"  UI bundle: {len(payload) / 1024:.1f} KB gzipped")

    # Also keep cfd-compute copy in sync for next full export
    subprocess.run(
        ["scp", "-r", str(REPO_ROOT / "static_app") + "/.", "cfd-compute:/opt/cfd-studio/static_app/"],
        check=True,
    )
    subprocess.run(
        ["scp", str(REPO_ROOT / "web" / "faceted.js"), "cfd-compute:/opt/cfd-studio/web/faceted.js"],
        check=True,
    )

    remote_py = f"""
import io, json, os, sys, tarfile
from pathlib import Path

target = Path('/srv/tripofisch/current').resolve() / {REMOTE_SUBDIR!r}
assert target.is_dir(), target
data = sys.stdin.buffer.read()
count = 0
with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
    for m in tar.getmembers():
        if not m.isfile():
            continue
        rel = Path(m.name)
        assert '..' not in rel.parts and not rel.is_absolute()
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(tar.extractfile(m).read())
        os.chmod(dst, 0o644)
        count += 1
print(json.dumps({{"target": str(target), "files": count}}))
"""
    b64 = base64.b64encode(remote_py.encode("utf-8")).decode("ascii")
    cmd = f"pct exec 703 -- python3 -c \"import base64; exec(base64.b64decode('{b64}').decode())\""
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "webserver", cmd],
        input=payload,
        capture_output=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout.decode("utf-8", errors="replace"))
        sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
        raise SystemExit(f"UI-only upload to CT 703 failed (rc={proc.returncode})")
    res = json.loads(proc.stdout.decode("utf-8"))
    print(f"  Updated {res['files']} UI files live in {res['target']}!")


def deploy_incremental_to_ct703() -> None:
    """Fast incremental deploy: sync shell/UI/SEO/index files + ONLY newly completed data/runs/<id>/ folders."""
    print(f"[3/3] Checking existing runs on CT 703 (/srv/tripofisch/current/{REMOTE_SUBDIR})...")
    list_cmd = (
        f"pct exec 703 -- python3 -c \"from pathlib import Path; "
        f"d = Path('/srv/tripofisch/current/{REMOTE_SUBDIR}/data/runs'); "
        f"print('\\n'.join(sorted(p.name for p in d.iterdir() if p.is_dir())) if d.is_dir() else '')\""
    )
    existing_proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "webserver", list_cmd],
        capture_output=True,
        text=True,
        check=True,
    )
    existing_runs = {ln.strip() for ln in existing_proc.stdout.splitlines() if ln.strip()}

    # If CT 703 doesn't have boxfish-app yet, fall back to full atomic deploy
    if not existing_runs:
        print("  No existing runs on CT 703; falling back to full atomic deploy...")
        deploy_to_ct703()
        return

    # Build a small delta tarball on cfd-compute containing:
    # - Everything outside data/runs/ (index.html, app.js, styles.css, faceted.js, llms.txt, data/index.json, data/boxfish_cfd_results.csv, data/mega-chart.html, data/vehicles/, assets/, vendor/)
    # - Plus ONLY data/runs/<rid>/ where rid is NOT in existing_runs (and updated detail.json for safety if small)
    remote_pack_py = f"""
import io, os, sys, tarfile
from pathlib import Path

root = Path({COMPUTE_EXPORT_DIR!r})
existing = set(sys.stdin.read().splitlines())
new_runs = []
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as tar:
    for p in sorted(root.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = rel.parts
        if len(parts) >= 3 and parts[0] == 'data' and parts[1] == 'runs':
            rid = parts[2]
            if rid in existing:
                continue
            if rid not in new_runs:
                new_runs.append(rid)
        tar.add(p, arcname=rel.as_posix())
sys.stderr.write(f"PACKED_NEW_RUNS={{len(new_runs)}}\\n")
"""
    b64_pack = base64.b64encode(remote_pack_py.encode("utf-8")).decode("ascii")
    pack_proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "cfd-compute", f"/opt/cfd-studio/.venv/bin/python -c \"import base64; exec(base64.b64decode('{b64_pack}').decode())\""],
        input=("\n".join(sorted(existing_runs))).encode("utf-8"),
        capture_output=True,
        check=True,
    )
    payload = pack_proc.stdout
    pack_note = pack_proc.stderr.decode("utf-8", errors="replace").strip()
    print(f"  Delta tarball ready: {len(payload) / (1024 * 1024):.2f} MB gzipped ({pack_note}, {len(existing_runs)} existing runs skipped)")

    import tempfile

    remote_extract_py = f"""
import json, os, tarfile
from pathlib import Path

target = Path('/srv/tripofisch/current').resolve() / {REMOTE_SUBDIR!r}
assert target.is_dir(), target
tar_path = Path('/tmp/boxfish_delta.tar.gz')
count = 0
total_bytes = 0
with tarfile.open(tar_path, mode='r:gz') as tar:
    for m in tar.getmembers():
        if not m.isfile():
            continue
        rel = Path(m.name)
        assert '..' not in rel.parts and not rel.is_absolute()
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        for parent in dst.parents:
            if parent == target or target in parent.parents:
                os.chmod(parent, 0o755)
        content = tar.extractfile(m).read()
        dst.write_bytes(content)
        os.chmod(dst, 0o644)
        count += 1
        total_bytes += len(content)
tar_path.unlink(missing_ok=True)
print(json.dumps({{"target": str(target), "files": count, "bytes": total_bytes}}))
"""
    b64_ext = base64.b64encode(remote_extract_py.encode("utf-8")).decode("ascii")
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tf.write(payload)
        local_tar = Path(tf.name)
    try:
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", str(local_tar), "webserver:/tmp/boxfish_delta.tar.gz"],
            check=True,
        )
    finally:
        local_tar.unlink(missing_ok=True)

    ext_cmd = (
        f"pct push 703 /tmp/boxfish_delta.tar.gz /tmp/boxfish_delta.tar.gz && "
        f"rm -f /tmp/boxfish_delta.tar.gz && "
        f"pct exec 703 -- python3 -c \"import base64; exec(base64.b64decode('{b64_ext}').decode())\""
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "webserver", ext_cmd],
        capture_output=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout.decode("utf-8", errors="replace"))
        sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
        raise SystemExit(f"Incremental upload to CT 703 failed (rc={proc.returncode})")
    res = json.loads(proc.stdout.decode("utf-8"))
    print(f"  Deployed {res['files']} updated/new files ({res['bytes'] / (1024 * 1024):.2f} MB) live to {res['target']}!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--ui-only", action="store_true", help="Fast spot-deploy of static_app/ + faceted.js only")
    parser.add_argument("--full", action="store_true", help="Full atomic tarball replace instead of incremental delta sync")
    args = parser.parse_args()
    if args.ui_only:
        deploy_ui_only_to_ct703()
        return
    if not args.skip_export:
        sync_frontend_and_export(force=args.force_export)
    if args.full:
        deploy_to_ct703()
    else:
        deploy_incremental_to_ct703()


if __name__ == "__main__":
    main()
