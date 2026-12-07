"""Entry point for the hosted demo on Vercel.

Vercel imports `app` from this file. Docker and local runs use `interdict serve` instead.
The database link comes from the DATABASE_URL environment variable set in the Vercel project.
"""

import ctypes
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# The build step copies the OpenMP runtime here because the function runtime lacks it. Loading it
# first lets LightGBM's library find it by name.
OPENMP = ROOT / "vendor" / "libgomp.so.1"
if OPENMP.exists():
    ctypes.CDLL(str(OPENMP), mode=ctypes.RTLD_GLOBAL)

os.environ.setdefault("INTERDICT_ARTEFACT_DIR", str(ROOT / "demo" / "artefacts"))
os.environ.setdefault("INTERDICT_WEB_DIR", str(ROOT / "web" / "dist"))
os.environ.setdefault("INTERDICT_POLICY_PATH", str(ROOT / "configs" / "policy.yaml"))
os.environ.setdefault("INTERDICT_DEMO_MODE", "true")
os.environ.setdefault("INTERDICT_DB_POOL_SIZE", "2")
os.environ.setdefault("INTERDICT_CORS_ORIGINS", "[]")

from interdict.service.app import create_app  # noqa: E402

app = create_app()
