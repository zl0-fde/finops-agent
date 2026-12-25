"""Start the API for the browser tests (web/e2e), as a user would see it.

A fresh store in a temporary folder, the synthetic Gold data, the built React UI,
demo sign-in, scripted models, and the daily anomaly job run once so the
anomalies page has something to show. Playwright starts this and stops it.

    python scripts/e2e_server.py          # port from E2E_PORT, 8765 by default
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from finops_agent.api.serve import ensure_gold

    state = Path(tempfile.mkdtemp(prefix="finops-e2e-"))
    gold = Path(os.environ.get("FINOPS_GOLD_PATH") or ROOT / "build" / "gold" / "small.duckdb")
    web = ROOT / "web" / "dist"
    if not (web / "index.html").exists():
        raise SystemExit("Build the UI first: cd web && npm run build")
    ensure_gold(gold)
    env = {
        **os.environ,
        "FINOPS_HOST": "127.0.0.1",
        "FINOPS_PORT": os.environ.get("E2E_PORT", "8765"),
        "FINOPS_DEMO_LOGIN": "1",
        "FINOPS_MODEL_PROVIDER": "scripted",
        "FINOPS_AS_OF": "2026-06-22",  # the synthetic data closes in May 2026
        "FINOPS_GOLD_PATH": str(gold),
        "FINOPS_STORE_URL": str(state / "finops.db"),
        "FINOPS_STATE_DIR": str(state),
        "FINOPS_WEB_DIR": str(web),
        "FINOPS_RATE_LIMIT_PER_MINUTE": "1000",
        "FINOPS_WORKERS": "1",
    }
    subprocess.run([sys.executable, "-m", "finops_agent.anomalies"], env=env, cwd=ROOT,
                   check=True, stdout=subprocess.DEVNULL)  # fmt: skip
    os.chdir(ROOT)
    os.execve(sys.executable, [sys.executable, "-m", "finops_agent.api.serve"], env)


if __name__ == "__main__":
    main()
