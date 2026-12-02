"""Pipeline 1: recording check.  What needs re-recording, and why, without ground truth.

  python3 -m pipelines.recording_check KP/mapping/02/KP_02.db [--run KP_02_dev_61]

Builds the map (or reuses --run), splits it into rooms, counts per room how often each wall was seen from inside
it, reads the bag's /rosout for driver and clock problems, checks narrow passages against single scans, and
writes output/<stem>/<run>/check/report.{md,png,json}.  pipelines.merge calls check() with the re-recordings
merged into the map, so the same report covers all of them."""
import argparse
import os
import time

import numpy as np

from . import settings as S
from . import coverage, exporter, health, passages, report
from . import rooms as R
from .maps import Recording, Run, Session


def verdict_of(rooms, cov, sessions, healths):
    multi = len(sessions) > 1
    redo, lines, tips = [], [], {}
    for rm in rooms:
        c = cov["rooms"][rm["id"]]
        if c["needs_pass"]:
            redo.append(rm["id"])
            lines.append(f"Room {rm['id']}{' (hallway)' if rm['hall'] else ''}: another pass. Only {c['seen_twice'] * 100:.0f}% of "
                         f"its walls were seen twice from inside it{' (all recordings together)' if multi else ''} "
                         f"({(c['visits0'] + c['visits1']) * 100:.0f}% seen 0-1 times; red and grey walls on the right of report.png).")
        t = []
        if c["fast_share"] > S.TIP_SHARE:
            t.append(f"{c['fast_share'] * 100:.0f}% of driving over {S.FAST:.1f} m/s: slower")
        if c["turn_while_driving_share"] > S.TIP_SHARE:
            t.append(f"turned while driving {c['turn_while_driving_share'] * 100:.0f}% of the time: stop, then turn")
        if c["far_share"] > S.TIP_SHARE:
            t.append(f"{c['far_share'] * 100:.0f}% of walls only seen from > {S.WALL_FAR:.2f} m: drive closer")
        if t:
            tips[rm["id"]] = t
    look = {}
    for ses, hl in zip(sessions, healths):
        for i in hl["incidents"]:
            if not i["startup"] and i["heading_at_risk"] and i["room"]:
                look.setdefault(i["room"], []).append(f"{i['t']:.0f} s" + (f" in {ses.label}" if multi else ""))
    for rid, ts in sorted(look.items()):
        lines.append(f"Room {rid}: look at the map for doubled or bent walls (driver/clock incident while turning at "
                     f"{', '.join(ts)}). Re-record the room if you see them.")
    for ses, hl in zip(sessions, healths):
        for g in hl["data_gaps"]:
            lines.append(f"Data gap of {g['length_s']:.1f} s at {g['t']:.0f} s{' in ' + ses.label if multi else ''} while the chair "
                         f"moved {g['moved_m']:.1f} m / turned {g['turned_deg']:.0f}° (room {g['room'] or '-'}): that stretch was not scanned.")
    if redo:
        summary = f"re-record {len(redo)} room(s): {', '.join(str(r) for r in redo)}"
    elif look:
        summary = f"ok, but look at room(s) {', '.join(str(r) for r in sorted(look))}"
    else:
        summary = "ok"
    if not lines:
        lines.append("Nothing to re-record.")
    for rid, t in sorted(tips.items()):
        lines.append(f"Driving tip, room {rid}: {'; '.join(t)}.")
    return dict(summary=summary, redo_rooms=redo, look_rooms=sorted(look), lines=lines, tips=tips)


def check(db_rel, run_name=None, quiet=False, extra=None, merge=None, rooms_from=None):
    """extra: [(db_rel, run_name, (tx, ty, yaw)[, node ids])] recordings merged into run_name's map (their own map
    builds, the transform into this map frame, and which of their scans were merged; all if no ids).
    merge: per-recording alignment info for the report.  rooms_from: (run, lab, rooms, doors) of a map in the
    same frame whose rooms (and room numbers) to use instead of splitting this map again."""
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    t0 = time.time()
    rec = Recording(db_rel)
    if run_name is None:
        say(f"[1/5] building the map of {rec.stem} (about 2-3 min) ...")
        run_name = exporter.run(db_rel, "recording check")
    else:
        say(f"[1/5] using map build {run_name}")
    run = Run(rec.stem, run_name)
    sessions = [Session(rec, run)]
    for e in extra or []:
        db2, run2, T = e[:3]
        r2 = Recording(db2)
        sessions.append(Session(r2, Run(r2.stem, run2), T, ids=e[3] if len(e) > 3 else None,
                                node_T=e[4] if len(e) > 4 else None))
    title = " + ".join(s.label + (" (part)" if s.partial else "") for s in sessions)
    say("[2/5] rooms ...")
    if rooms_from:
        lab, rooms, doors = R.transfer(*rooms_from, run)
        say(f"      the base map's {len(rooms)} rooms (same numbers), {len(doors)} doorways")
    else:
        lab, rooms, doors = R.split(run.g, run.res, run.sem)
        say(f"      {len(rooms)} rooms ({sum(r['hall'] for r in rooms)} hallway), {len(doors)} doorways")
    say("[3/5] wall visits and driving per room ...")
    cov = coverage.analyse(sessions, run, lab, rooms)
    near_lab = cov["near_lab"]

    def room_at(x, y):
        r, c = run.cell(x, y)
        return int(near_lab[r, c]) if run.inside(r, c) else 0

    def room_of_time(ses, t):
        x, y, _ = ses.at_time(t)
        return room_at(x, y)

    say("[4/5] recording health ...")
    healths = [health.analyse(ses, room_of_time) for ses in sessions]
    say("[5/5] narrow passages ...")
    pas = passages.analyse(sessions, run, room_at)
    verdict = verdict_of(rooms, cov, sessions, healths)
    out = f"{run.dir}/check"
    os.makedirs(out, exist_ok=True)
    report.picture(f"{out}/report.png", title, run, sessions, lab, rooms, doors, cov, healths, pas, verdict)
    open(f"{out}/report.md", "w").write(report.markdown(title, run, sessions, rooms, doors, cov, healths, pas, verdict, merge))
    np.savez_compressed(f"{out}/rooms.npz", lab=lab, res=run.res, ox=run.ox, oy=run.oy)
    result = dict(recording=rec.stem, database=db_rel, run=run.run,
                  merged=[dict(database=e[0], run=e[1], T=list(e[2]), scans=None if len(e) < 4 or e[3] is None else len(e[3]))
                          for e in extra or []], merge=merge,
                  verdict=verdict,
                  rooms=[dict(**rm, **cov["rooms"][rm["id"]]) for rm in rooms],
                  doorways=doors, health=healths[0], health_merged=healths[1:], passages=pas,
                  settings=dict(exporter=S.EXPORTER_ENV, chair_width=S.CHAIR_WIDTH, min_visits=S.MIN_VISITS,
                                room_ok_share=S.ROOM_OK_SHARE))
    report.save_json(f"{out}/report.json", result)
    say(f"done in {time.time() - t0:.0f} s -> {out}/report.md, report.png, report.json")
    say(f"VERDICT {title}: {verdict['summary']}")
    for line in verdict["lines"]:
        say("  - " + line)
    return run, result, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("database", help="database path under /app/databases, e.g. KP/mapping/02/KP_02.db")
    ap.add_argument("--run", help="reuse this existing map build (output/<stem>/<run>) instead of building the map")
    a = ap.parse_args()
    check(a.database, a.run)


if __name__ == "__main__":
    main()
