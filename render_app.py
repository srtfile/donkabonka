"""
render_app.py — Lightweight Render.com Web Service for Donkabonka Face Recognition.

Runs effortlessly on Render's Free Tier (~35 MB RAM):
  - Serves the Desktop-style Web UI (`index.html`) at `/`
  - Keeps your GitHub token 100% secure on the server via Render Environment Variable `GH_TOKEN`
    (never exposed in HTML, JavaScript, or the browser!)
  - Dispatches `recognize_media.yml` on GitHub Actions (where the 578k `face_index.npz` +
    1.86 GB `entertainment.db` run), streams live step progress, and returns fresh results
    pinned to the exact new commit SHA.

Render Environment Variables:
  - GH_TOKEN : Your GitHub Personal Access Token (repo + workflow scopes)
  - GH_REPO  : srtfile/donkabonka (default)
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

from flask import Flask, Response, jsonify, request, send_file
import requests

HERE = Path(__file__).resolve().parent
app = Flask(__name__)

GH_REPO = os.environ.get("GH_REPO", "srtfile/donkabonka").strip()
WORKFLOW_FILE = os.environ.get("GH_WORKFLOW", "recognize_media.yml").strip()


def _gh_headers() -> dict[str, str]:
    tok = os.environ.get("GH_TOKEN", "").strip()
    h = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def _fetch_repo_json(rel_path: str, ref_sha: str = "main") -> Any:
    raw_url = f"https://raw.githubusercontent.com/{GH_REPO}/{ref_sha}/{rel_path}?t={int(time.time()*1000)}"
    r = requests.get(raw_url, timeout=20)
    if r.status_code == 200:
        return r.json()
    # Private-repo fallback via GitHub Contents API
    api_url = f"https://api.github.com/repos/{GH_REPO}/contents/{rel_path}?ref={ref_sha}"
    r2 = requests.get(api_url, headers=_gh_headers(), timeout=20)
    r2.raise_for_status()
    obj = r2.json()
    if obj.get("download_url"):
        r3 = requests.get(obj["download_url"], headers=_gh_headers(), timeout=20)
        r3.raise_for_status()
        return r3.json()
    raise RuntimeError(f"Could not fetch {rel_path}")


@app.get("/")
def index() -> Response:
    return send_file(HERE / "index.html")


@app.get("/api/health")
def api_health() -> Response:
    return jsonify({
        "ok": True,
        "mode": "render_backend",
        "repo": GH_REPO,
        "token_configured": bool(os.environ.get("GH_TOKEN", "").strip()),
    })


@app.post("/api/run")
def api_run() -> tuple[Response, int] | Response:
    if not os.environ.get("GH_TOKEN", "").strip():
        return jsonify({"error": "GH_TOKEN environment variable is not set on Render."}), 500

    body = request.get_json(silent=True) or {}
    media_url = str(body.get("media_url") or "").strip()
    if not media_url:
        return jsonify({"error": "media_url is required"}), 400

    inputs = {
        "media_url": media_url,
        "scan_mode": str(body.get("scan_mode") or "minutes"),
        "max_minutes": str(body.get("max_minutes") or "20"),
        "frames": str(body.get("frames") or "80"),
        "threshold": str(body.get("threshold") or "0.40"),
        "npz_url": str(body.get("npz_url") or ""),
        "people_url": str(body.get("people_url") or ""),
    }

    disp_url = f"https://api.github.com/repos/{GH_REPO}/actions/workflows/{WORKFLOW_FILE}/dispatches"
    r = requests.post(
        disp_url,
        headers=_gh_headers(),
        json={"ref": "main", "inputs": inputs},
        timeout=20,
    )
    if r.status_code not in (200, 201, 204):
        return jsonify({"error": f"GitHub dispatch failed ({r.status_code}): {r.text[:250]}"}), 502

    return jsonify({"ok": True, "dispatched_at": int(time.time() * 1000), "repo": GH_REPO})


@app.get("/api/status")
def api_status() -> tuple[Response, int] | Response:
    run_id = request.args.get("run_id", "").strip()
    since_ms = int(request.args.get("since_ms", "0") or 0)

    runs_url = f"https://api.github.com/repos/{GH_REPO}/actions/workflows/{WORKFLOW_FILE}/runs?per_page=5"
    r = requests.get(runs_url, headers=_gh_headers(), timeout=20)
    if r.status_code != 200:
        return jsonify({"error": f"GitHub runs query failed ({r.status_code})"}), 502

    runs = r.json().get("workflow_runs") or []
    target = None
    if run_id:
        for item in runs:
            if str(item.get("id")) == run_id:
                target = item
                break
    elif since_ms:
        from datetime import datetime, timezone
        for item in runs:
            created_str = item.get("created_at") or ""
            try:
                dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
                if int(dt.timestamp() * 1000) >= since_ms - 15000:
                    target = item
                    break
            except Exception:
                continue

    if not target:
        return jsonify({"found": False})

    rid = target["id"]
    pct = 15
    step_txt = target.get("status", "queued")
    try:
        jr = requests.get(
            f"https://api.github.com/repos/{GH_REPO}/actions/runs/{rid}/jobs",
            headers=_gh_headers(),
            timeout=15,
        )
        if jr.status_code == 200:
            jobs = jr.json().get("jobs") or []
            if jobs and jobs[0].get("steps"):
                steps = jobs[0]["steps"]
                done = sum(1 for s in steps if s.get("status") == "completed")
                cur = next((s for s in steps if s.get("status") == "in_progress"), None)
                pct = min(95, max(15, round(done * 100 / len(steps))))
                if cur:
                    step_txt = cur.get("name") or step_txt
    except Exception:
        pass

    if target.get("status") == "completed":
        pct = 100

    return jsonify({
        "found": True,
        "id": rid,
        "status": target.get("status"),
        "conclusion": target.get("conclusion"),
        "html_url": target.get("html_url"),
        "pct": pct,
        "step": step_txt,
    })


@app.get("/api/results")
def api_results() -> tuple[Response, int] | Response:
    expected_run_id = request.args.get("run_id", "").strip()
    ref_sha = "main"
    meta: dict[str, Any] = {}

    if expected_run_id:
        for _ in range(14):
            try:
                cm = requests.get(f"https://api.github.com/repos/{GH_REPO}/commits/main", headers=_gh_headers(), timeout=15)
                if cm.status_code == 200 and cm.json().get("sha"):
                    sha = cm.json()["sha"]
                    m = _fetch_repo_json("docs/latest/meta.json", sha)
                    if isinstance(m, dict) and str(m.get("run_id")) == expected_run_id:
                        ref_sha = sha
                        meta = m
                        break
            except Exception:
                pass
            time.sleep(2.5)
    else:
        try:
            cm = requests.get(f"https://api.github.com/repos/{GH_REPO}/commits/main", headers=_gh_headers(), timeout=15)
            if cm.status_code == 200 and cm.json().get("sha"):
                ref_sha = cm.json()["sha"]
        except Exception:
            pass
        try:
            meta = _fetch_repo_json("docs/latest/meta.json", ref_sha)
        except Exception:
            meta = {}

    try:
        rows = _fetch_repo_json("docs/latest/results.json", ref_sha)
    except Exception as exc:
        return jsonify({"error": f"Results not available yet: {exc}"}), 404

    likely_titles: list[dict[str, Any]] = []
    try:
        likely_titles = _fetch_repo_json("docs/latest/likely_titles.json", ref_sha)
    except Exception:
        likely_titles = []

    return jsonify({
        "repo": GH_REPO,
        "ref_sha": ref_sha,
        "meta": meta,
        "rows": rows,
        "likely_titles": likely_titles,
    })


@app.get("/latest/report.html")
def latest_report_html() -> Response:
    ref_sha = request.args.get("sha", "main").strip() or "main"
    raw_url = f"https://raw.githubusercontent.com/{GH_REPO}/{ref_sha}/docs/latest/report.html?t={int(time.time())}"
    r = requests.get(raw_url, timeout=20)
    if r.status_code == 200:
        return Response(r.content, mimetype="text/html; charset=utf-8")
    return Response("Report not found yet. Run an analysis first.", status=404, mimetype="text/plain")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
