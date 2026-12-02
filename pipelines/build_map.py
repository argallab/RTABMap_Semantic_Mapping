"""Pipeline 2: map build.  A Nav2-ready map from a checked recording.

  python3 -m pipelines.build_map KP/mapping/02/KP_02.db [--run KP_02_dev_61] [--name home_a] [--force]

Builds the map with the pipeline's exporter settings (or reuses --run), runs the recording check on it if that
hasn't been done, and packages into output/maps/<name>/:
  <name>.pgm, <name>.yaml      the occupancy map for Nav2's map_server (plain yaml, no ground-truth keys)
  <name>_semantic.png          the labelled picture (wall / furniture / door colours)
  rooms.png, check.md          the recording check's picture and report
  map_info.json                source database, map build, exporter settings and code version, check verdict
Refuses to package a recording the check says needs re-recording, unless --force.
Not built yet: merging re-recorded rooms from several recordings into one map."""
import argparse
import json
import os
import re
import shutil
import time

from . import settings as S
from . import exporter
from .maps import Recording, Run, stem_of
from .recording_check import check


def nav2_yaml(run, image):
    return (f"image: {image}\nmode: trinary\nresolution: {run.res}\norigin: [{run.ox}, {run.oy}, 0.0]\n"
            f"negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("database", help="database path under /app/databases, e.g. KP/mapping/02/KP_02.db")
    ap.add_argument("--run", help="reuse this existing map build instead of building again")
    ap.add_argument("--name", help="name of the packaged map (default: the recording name)")
    ap.add_argument("--force", action="store_true", help="package even if the check says to re-record")
    a = ap.parse_args()
    stem = stem_of(a.database)
    Recording(a.database)                                # fails early if the database is missing
    run_name = a.run or exporter.run(a.database, "map build")
    run = Run(stem, run_name)
    cj = f"{run.dir}/check/report.json"
    if os.path.exists(cj):
        result = json.load(open(cj))
        print(f"using the recording check already done on {run_name}")
    else:
        _, result, _ = check(a.database, run_name)
    verdict = result["verdict"]
    if verdict["redo_rooms"] and not a.force:
        print(f"NOT PACKAGED: the recording check says to {verdict['summary']}. Re-record, or use --force.")
        for line in verdict["lines"]:
            print("  - " + line)
        raise SystemExit(2)
    name = a.name or stem
    dst = f"{S.OUTPUT}/maps/{name}"
    os.makedirs(dst, exist_ok=True)
    shutil.copy(run.base + ".pgm", f"{dst}/{name}.pgm")
    open(f"{dst}/{name}.yaml", "w").write(nav2_yaml(run, f"{name}.pgm"))
    if os.path.exists(run.base + "_semantic.png"):
        shutil.copy(run.base + "_semantic.png", f"{dst}/{name}_semantic.png")
    shutil.copy(f"{run.dir}/check/report.png", f"{dst}/rooms.png")
    shutil.copy(f"{run.dir}/check/report.md", f"{dst}/check.md")
    sha = re.search(r"source sha256 (\w+)", run.metrics)
    env = re.search(r"^env: (.*)$", run.metrics, re.M)
    flagged = [p for p in result["passages"] if p["flags"]]
    info = dict(name=name, packaged=time.strftime("%Y-%m-%d %H:%M"), database=a.database, map_build=run_name,
                exporter=S.EXPORTER, exporter_env=env.group(1) if env else None,
                exporter_source_sha256=sha.group(1) if sha else None,
                resolution=run.res, origin=[run.ox, run.oy, 0.0], size_cells=[run.W, run.H],
                merged_recordings=result.get("merged") or [],
                check_verdict=verdict["summary"], forced=bool(verdict["redo_rooms"]),
                look_rooms=verdict["look_rooms"], passages_to_look_at=len(flagged),
                wall_spread_mm=result["health"].get("wall_spread_mm"))
    json.dump(info, open(f"{dst}/map_info.json", "w"), indent=1)
    print(f"packaged {name}: {dst}/{name}.pgm + .yaml ({run.W} x {run.H} cells at {run.res} m)")
    print(f"check verdict: {verdict['summary']}{' (packaged with --force)' if verdict['redo_rooms'] else ''}")
    if flagged:
        print(f"{len(flagged)} driven passage(s) to look at, see {dst}/check.md")


if __name__ == "__main__":
    main()
