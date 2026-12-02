"""Run the map exporter on one database (directly, no slam_toolbox step) and return the run name."""
import os, re, shutil, subprocess, time

from . import settings as S
from .maps import stem_of

LEDGER = f"{S.OUTPUT}/logs/pipeline_runs.txt"


def run(db_rel, purpose, extra_env=None):
    stem = stem_of(db_rel)
    env = os.environ.copy()
    env.update(S.EXPORTER_ENV)
    env.update(extra_env or {})
    log = f"/tmp/pipeline_{stem}_{int(time.time())}.log"
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run([S.EXPORTER, db_rel], cwd="/app", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    runs = re.findall(r"timestamp=(\S+)", open(log, errors="replace").read())
    if rc != 0 or not runs:
        raise RuntimeError(f"exporter failed on {db_rel} (exit {rc}); log: {log}")
    name = runs[-1]
    shutil.copy(log, f"{S.OUTPUT}/{stem}/{name}/run.log")
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    settings = " ".join(f"{k}={v}" for k, v in {**S.EXPORTER_ENV, **(extra_env or {})}.items())
    with open(LEDGER, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')}  {stem} {purpose}: {settings} (rc={rc}, {time.time() - t0:.0f} s) -> {name}\n")
    return name
