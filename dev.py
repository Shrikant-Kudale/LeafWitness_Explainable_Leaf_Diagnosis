"""One command for local mode: API on :8000, web app on :5173."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
env = dict(os.environ)
env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            env.setdefault(key.strip(), value.strip())
npm = shutil.which("npm") or sys.exit("npm not found: install Node.js 20.19 or newer")
if not (ROOT / "frontend/node_modules").exists():
    subprocess.check_call([npm, "ci"], cwd=ROOT / "frontend")
api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--reload", "--port", "8000"], cwd=ROOT, env=env)
web = subprocess.Popen([npm, "run", "dev"], cwd=ROOT / "frontend", env=env)
try:
    web.wait()
except KeyboardInterrupt:
    pass
finally:
    for p in (web, api):
        p.terminate()
