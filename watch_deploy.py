#!/usr/bin/env python3
"""
watch_deploy.py — wait for the Render deploy to land, then verify it.

    python watch_deploy.py                       # watch until v3.0.1 appears
    python watch_deploy.py --minutes 15          # give up after 15 min
    python watch_deploy.py --pin "ASdf12@#"      # full post-deploy verification

Why: Render builds take 2-5 minutes, and the free tier spins down when idle, so
uptime alone is not proof of a deploy. This polls the version field instead.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

URL = "https://aegis-quant-live-4xjk.onrender.com"


def fetch(path: str, timeout: int = 45):
    req = urllib.request.Request(URL + path, headers={"User-Agent": "aegis-watch"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--pin", default="")
    ap.add_argument("--target", default="3.0")
    args = ap.parse_args()

    deadline = time.time() + args.minutes * 60
    print(f"Watching {URL} for version {args.target} (up to {args.minutes:.0f} min)")
    print("Press Ctrl-C to stop.\n")

    last = None
    while time.time() < deadline:
        try:
            _, h = fetch("/api/health")
            v = h.get("v", "?")
            up = h.get("uptime", 0)
            if v == last:
                print(f"  ... still {v} (uptime {up:.0f}s)", end="\r", flush=True)
            else:
                print(f"\n  version={v}  uptime={up:.0f}s  ws={h.get('ws')}  coins={h.get('coins')}")
                last = v

            if str(v).startswith(args.target):
                print(f"\n✅ DEPLOYED: version {v}\n")
                _verify(args.pin)
                return 0
        except urllib.error.HTTPError as he:
            print(f"\n  HTTP {he.code} — service may be rebuilding/restarting")
        except Exception as e:
            print(f"\n  unreachable ({type(e).__name__}) — build in progress?")
        time.sleep(20)

    print(f"\n\n❌ Timed out after {args.minutes:.0f} min — still {last}.")
    print("   The deploy was probably never triggered. See steps below:")
    print("   Render dashboard -> your service -> Manual Deploy -> Deploy latest commit")
    return 1


def _verify(pin: str) -> None:
    print("Post-deploy verification")
    print("-" * 50)
    try:
        _, st = fetch("/api/state", timeout=60)
        ts = st.get("training_state") or {}
        print(f"  version        : {st.get('version')}")
        print(f"  backend        : {ts.get('backend')}")
        print(f"  low_auc        : {ts.get('low_auc')}  (cv_auc={ts.get('cv_auc')})")
        print(f"  shadow_only    : {ts.get('shadow_only')}")
        print(f"  warning        : {str(ts.get('warning'))[:100]}")
        print(f"  coins          : {len(st.get('universe', []))}")
        print(f"  equity         : ${st.get('portfolio', {}).get('equity_usd')}")
        print(f"  real positions : {len([p for p in st.get('positions', []) if not p.get('shadow')])}")
        print(f"  shadow positions: {len([p for p in st.get('positions', []) if p.get('shadow')])}")
    except Exception as e:
        print(f"  /api/state failed: {e}")

    # keys endpoint must be gone
    try:
        req = urllib.request.Request(URL + "/api/config/keys", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                print(f"  /api/config/keys : {r.status} ❌ STILL OPEN")
        except urllib.error.HTTPError as he:
            icon = "✅" if he.code == 404 else ("⚠️" if he.code in (401, 403) else "❌")
            print(f"  /api/config/keys : {he.code} {icon}")
    except Exception:
        pass

    # PIN guard
    try:
        req = urllib.request.Request(URL + "/api/sentinel/flatten", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                print(f"  PIN guard        : {r.status} ❌ NOT GUARDED")
        except urllib.error.HTTPError as he:
            print(f"  PIN guard        : {he.code} {'✅' if he.code in (401, 429) else '❌'}")
    except Exception:
        pass

    if pin:
        try:
            req = urllib.request.Request(URL + "/api/auth/verify",
                                         data=json.dumps({"pin": pin}).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                print(f"  your PIN         : {r.status} ✅ accepted")
        except urllib.error.HTTPError as he:
            print(f"  your PIN         : {he.code} ❌ rejected — update AEGIS_PIN in Render")
        except Exception:
            pass
    print("-" * 50)


if __name__ == "__main__":
    sys.exit(main())
