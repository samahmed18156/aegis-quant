#!/usr/bin/env python3
"""
preflight.py — AEGIS-QUANT v3.0 deployment pre-flight check
==========================================================
Run this BEFORE pushing to Render, and again AFTER deploy (with --url).

    python preflight.py                       # local checks
    python preflight.py --url https://your-app.onrender.com
    python preflight.py --pin "YourPin123"    # validate a specific PIN

It answers one question: will this deploy stay up, and will it be safe?
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OK, WARN, FAIL = "  [OK]  ", " [WARN] ", " [FAIL] "

results = {"ok": 0, "warn": 0, "fail": 0}


def report(level: str, msg: str) -> None:
    print(level + msg)
    if level == OK:
        results["ok"] += 1
    elif level == WARN:
        results["warn"] += 1
    else:
        results["fail"] += 1


def check_pin(pin: str) -> bool:
    if len(pin) < 8:
        report(FAIL, f"PIN too short ({len(pin)} chars, need 8+)")
        return False
    if pin in ("2468", "12345678", "00000000", "password"):
        report(FAIL, "PIN is a common default")
        return False
    if not any(c.isalpha() for c in pin):
        report(FAIL, "PIN must contain at least one letter")
        return False
    if not any(c.isdigit() for c in pin):
        report(FAIL, "PIN must contain at least one digit")
        return False
    report(OK, "PIN meets strength requirements")
    return True


def local_checks(pin_arg: str | None) -> None:
    print("\n" + "=" * 64)
    print(" LOCAL PRE-FLIGHT")
    print("=" * 64)

    # 1) Required files
    print("\n-- Required files --")
    required = [
        "run_cockpit.py", "train_meta.py", "requirements.txt", "render.yaml",
        "aegis/engine.py", "aegis/brain.py", "aegis/ems.py", "aegis/risk.py",
        "aegis/labeling.py", "aegis/stats.py", "aegis/monitor.py",
        "ui/index.html", "README.md", "CHANGELOG.md", "RUNBOOK.md", "DEPLOY.md", "preflight.py", "deploy.bat", "watch_deploy.py",
    ]
    for f in required:
        p = ROOT / f
        report(OK if p.exists() else FAIL, f"{f}" + ("" if p.exists() else " — MISSING"))

    # 2) No unsafe patterns
    print("\n-- Security patterns --")
    srcs = list((ROOT / "aegis").rglob("*.py"))
    pickle_hits = [str(p.relative_to(ROOT)) for p in srcs if "import pickle" in p.read_text(encoding="utf-8")]
    report(OK if not pickle_hits else FAIL, "no pickle usage" + (f" ({pickle_hits})" if pickle_hits else ""))

    engine_src = (ROOT / "aegis" / "engine.py").read_text(encoding="utf-8")
    no_keys = "/api/config/keys" not in engine_src
    report(OK if no_keys else FAIL, "credentials endpoint removed" if no_keys else "/api/config/keys STILL PRESENT")

    wildcard = 'Allow-Origin"] = "*"' in engine_src
    report(OK if not wildcard else FAIL, "CORS not wildcard" if not wildcard else "CORS is wildcard '*'")

    # 3) PIN
    print("\n-- Operator PIN --")
    env_pin = os.getenv("AEGIS_PIN", "")
    if pin_arg:
        check_pin(pin_arg)
    elif env_pin:
        check_pin(env_pin)
    else:
        report(WARN, "AEGIS_PIN is not set locally.")
        report(WARN, "  -> On Render you MUST set it, or the service will refuse to boot.")

    # 4) Host binding
    print("\n-- Bind address --")
    render_env = any(os.getenv(k) for k in ("RENDER", "RENDER_EXTERNAL_URL", "FLY_APP_NAME", "RAILWAY_ENVIRONMENT"))
    explicit_host = os.getenv("AEGIS_HOST")
    if render_env:
        report(OK, f"PaaS detected; host resolves to {explicit_host or '0.0.0.0'} (auto)")
        if explicit_host and explicit_host in ("127.0.0.1", "localhost"):
            report(FAIL, f"AEGIS_HOST={explicit_host} on a PaaS will FAIL the platform port scan")
            report(FAIL, "  -> Render needs AEGIS_HOST=0.0.0.0")
    elif explicit_host:
        report(OK, f"AEGIS_HOST explicitly set to {explicit_host}")
    else:
        report(OK, "local mode: binds 127.0.0.1 (safe default)")

    # 5) Model state
    print("\n-- Model state --")
    meta = ROOT / "models" / "meta_labeler_meta.json"
    onnx = ROOT / "models" / "meta_labeler.onnx"
    if meta.exists() and onnx.exists():
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            auc = (m.get("cv") or {}).get("mean_auc")
            if auc is not None and auc < 0.52:
                report(WARN, f"model present but AUC={auc:.4f} — NO EDGE (below 0.52)")
                report(WARN, "  -> engine forces UNTRAINED_LOW_AUC + shadow-only. No real orders.")
                report(WARN, "  -> This is SAFE to deploy. It simply will not trade.")
            elif auc is not None and auc < 0.55:
                report(OK, f"trained model present (AUC={auc:.4f}) — weak but above the 0.52 floor")
                report(WARN, "  -> expect heavy filtering; paper trade before believing it")
            else:
                report(OK, f"trained model present (AUC={auc}, range={m.get('data_range')})")
        except Exception as e:
            report(FAIL, f"model metadata unreadable: {e}")
    else:
        report(WARN, "no trained model -> bot will run SHADOW-ONLY (no real orders)")
        report(WARN, "  -> This is SAFE for deployment. Train later with train_meta.py.")

    # 6) Tests
    print("\n-- Test suite --")
    import subprocess
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-q", "--no-header"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
        )
        tail = (r.stdout or "").strip().splitlines()[-1:] or ["(no output)"]
        report(OK if r.returncode == 0 else FAIL, f"pytest: {tail[0]}")
        if r.returncode != 0:
            fails = [ln for ln in (r.stdout or "").splitlines() if ln.startswith("FAILED")]
            for f_ in fails[:6]:
                report(FAIL, "  " + f_)
            report(WARN, "  Run:  python -m pytest tests/ -v   for detail")
    except Exception as e:
        report(WARN, f"could not run pytest: {e}")


def remote_checks(url: str, pin: str | None) -> None:
    print("\n" + "=" * 64)
    print(" REMOTE POST-DEPLOY CHECKS")
    print("=" * 64)
    url = url.rstrip("/")
    print(f"\n-- Target: {url} --")

    def _get(path: str, timeout: int = 45):
        req = urllib.request.Request(url + path, headers={"User-Agent": "aegis-preflight"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())

    # health
    try:
        status, body = _get("/api/health")
        v = body.get("v", "?")
        report(OK if status == 200 else FAIL, f"/api/health -> {status}, version={v}")
        if str(v).startswith("3.0"):
            report(OK, f"running v{v}")
        else:
            report(WARN, f"still reporting {v} (deploy may still be building)")
    except Exception as e:
        report(FAIL, f"/api/health unreachable: {e}")
        report(WARN, "  free tier may be cold-starting; retry in 60s")
        return

    # state / fail-closed
    try:
        status, st = _get("/api/state", timeout=60)
        ts = st.get("training_state")
        if not ts:
            report(WARN, "v2.9 response: no training_state field (v3.0 not deployed yet)")
            report(WARN, "  -> this is expected BEFORE you push v3.0")
        else:
            report(OK, f"training backend = {ts.get('backend')}")
            if ts.get("shadow_only"):
                report(WARN, "SHADOW-ONLY active — safe, no real orders possible")
            else:
                report(OK, f"model trained (AUC={ts.get('validation_auc')})")
        report(OK, f"coins streaming = {len(st.get('universe', []))}")
        eq = st.get("portfolio", {}).get("equity_usd")
        report(OK, f"equity = ${eq}")
        if eq is not None and float(eq) > 9000:
            report(WARN, f"equity ${eq} looks like a $10,000 default (old v2.9 checkpoint lost)")
            report(WARN, "  -> v3.0 plus the $150 preset will reset this")
    except Exception as e:
        report(FAIL, f"/api/state failed: {e}")

    # PIN enforcement
    print("\n-- Control lockdown --")
    try:
        req = urllib.request.Request(
            url + "/api/sentinel/flatten",
            data=b"{}", method="POST", headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                report(FAIL if r.status == 200 else OK, f"flatten without PIN -> {r.status} (SHOULD be 401!)")
        except urllib.error.HTTPError as he:
            report(OK if he.code in (401, 429) else FAIL, f"flatten without PIN -> {he.code} (good)")
    except Exception as e:
        report(WARN, f"could not test lockdown: {e}")

    # keys endpoint removed
    try:
        req = urllib.request.Request(
            url + "/api/config/keys", data=b"{}", method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                report(FAIL, f"/api/config/keys -> {r.status}: endpoint STILL ACCEPTS requests")
        except urllib.error.HTTPError as he:
            if he.code == 404:
                report(OK, "/api/config/keys -> 404 (endpoint removed)")
            elif he.code in (401, 403):
                report(WARN, f"/api/config/keys -> {he.code}: endpoint still EXISTS but is PIN-guarded (v2.9)")
                report(WARN, "  -> it will return 404 once v3.0 is deployed")
            else:
                report(WARN, f"/api/config/keys -> {he.code}")
    except Exception as e:
        report(WARN, f"could not test keys endpoint: {e}")

    # authenticated check
    if pin:
        print("\n-- Authenticated control --")
        try:
            req = urllib.request.Request(
                url + "/api/auth/verify",
                data=json.dumps({"pin": pin}).encode(), method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                report(OK if r.status == 200 else FAIL, f"PIN accepted -> {r.status}")
        except urllib.error.HTTPError as he:
            report(FAIL, f"PIN rejected -> {he.code} (check AEGIS_PIN in Render)")
        except Exception as e:
            report(WARN, f"auth check failed: {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description="AEGIS-QUANT v3.0 deployment pre-flight.")
    ap.add_argument("--url", help="deployed base URL to verify after deploy")
    ap.add_argument("--pin", help="operator PIN to validate / test")
    args = ap.parse_args()

    print("\n" + "#" * 64)
    print("#  AEGIS-QUANT v3.0 — DEPLOYMENT PRE-FLIGHT")
    print("#" * 64)

    local_checks(args.pin)
    if args.url:
        remote_checks(args.url, args.pin)

    print("\n" + "=" * 64)
    print(f" RESULT: {results['ok']} ok, {results['warn']} warnings, {results['fail']} failures")
    print("=" * 64)
    if results["fail"]:
        print("\n Fix the FAIL items before deploying. Do not push.")
        return 1
    if results["warn"]:
        print("\n Warnings are acceptable (shadow-only is a safe state to deploy).")
    print("\n READY TO DEPLOY.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
