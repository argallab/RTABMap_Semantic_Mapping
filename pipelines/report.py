"""Report for the recording check: report.md (people), report.json (machines), report.png (where).
With merged recordings, each recording's trajectory gets its own colour and its own health section."""
import json

import cv2
import numpy as np

from . import settings as S

SC = 2
TRAJ_COLS = [(200, 170, 120), (60, 150, 230), (150, 90, 200), (90, 180, 90)]   # BGR per session


def _txt(img, s, xy, scale=0.55, col=(0, 0, 0), th=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def _head(w, t1, t2):
    h = np.full((58, w, 3), 255, np.uint8)
    cv2.putText(h, t1, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(h, t2, (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 70, 70), 1, cv2.LINE_AA)
    return h


def picture(path, title, run, sessions, lab, rooms, doors, cov, healths, passages, verdict):
    H, W = run.H, run.W
    occ, free = run.g < 50, run.g > 250
    A = np.full((H, W, 3), 205, np.uint8)
    A[free] = (250, 250, 250)
    for rm in rooms:
        A[lab == rm["id"]] = (170, 170, 245) if rm["id"] in verdict["redo_rooms"] else (190, 235, 190)
    A[occ] = (40, 40, 40)
    A = cv2.resize(A, None, fx=SC, fy=SC, interpolation=cv2.INTER_NEAREST)
    for d in doors:
        cv2.line(A, (d["p"][1] * SC, d["p"][0] * SC), (d["q"][1] * SC, d["q"][0] * SC), (200, 90, 0), 2)
    for rm in rooms:
        c = cov["rooms"][rm["id"]]
        s = f"{rm['id']}{' hall' if rm['hall'] else ''}: {c['seen_twice'] * 100:.0f}%"
        _txt(A, s, (int(rm["c"] * SC) - 34, int(rm["r"] * SC) + 6), 0.6, (0, 0, 170) if rm["id"] in verdict["redo_rooms"] else (0, 100, 0), 2)
    B = np.full((H, W, 3), 205, np.uint8)
    B[free] = (250, 250, 250)
    B[occ] = (165, 165, 165)
    v = cov["vimg"]
    for val, col in {0: (110, 110, 110), 1: (40, 40, 225), 2: (0, 160, 255)}.items():
        B[v == val] = col
    B[v >= 3] = (60, 185, 60)
    B = cv2.resize(B, None, fx=SC, fy=SC, interpolation=cv2.INTER_NEAREST)
    for si, ses in enumerate(sessions):
        r_, c_ = run.cell(ses.x, ses.y)
        pts = np.c_[c_ * SC + SC // 2, r_ * SC + SC // 2].astype(np.int32)
        cv2.polylines(B, [pts], False, TRAJ_COLS[si % len(TRAJ_COLS)], 1, cv2.LINE_AA)
    for ses, hl in zip(sessions, healths):
        for inc in hl["incidents"]:
            if inc.get("startup"):
                continue
            rr, cc = run.cell(inc["x"], inc["y"])
            col = (200, 0, 200) if inc["heading_at_risk"] else (150, 120, 150)
            cv2.circle(B, (int(cc) * SC, int(rr) * SC), 9, col, 2)
            _txt(B, f"{inc['t']:.0f}s", (int(cc) * SC + 10, int(rr) * SC - 6), 0.45, col, 1)
        for s in hl["stale_scans"]:
            x, y, _ = ses.at_time(ses.t0 + s["t"])
            rr, cc = run.cell(x, y)
            cv2.drawMarker(B, (int(cc) * SC, int(rr) * SC), (120, 0, 120), cv2.MARKER_TILTED_CROSS, 10, 2)
    for p in passages:
        if not p["flags"]:
            continue
        u = np.array(p["u"])
        a = np.array([p["x"], p["y"]]) + u * p["map_width"] / 2
        b = np.array([p["x"], p["y"]]) - u * p["map_width"] / 2
        (ra, ca), (rb, cb) = run.cell(*a), run.cell(*b)
        cv2.line(B, (int(ca) * SC, int(ra) * SC), (int(cb) * SC, int(rb) * SC), (200, 200, 0), 3)
    legend = "" if len(sessions) == 1 else "; paths: " + ", ".join(
        f"{['beige', 'orange', 'purple', 'green'][i % 4]} {s.label}" for i, s in enumerate(sessions))
    pa = np.vstack([_head(A.shape[1], f"{title}: rooms ({verdict['summary']})",
                         "label = share of the walls facing the room seen >= 2 times from inside it; red = another pass; blue = doorways"), A])
    pb = np.vstack([_head(B.shape[1], "wall visits from inside each room, and what to look at",
                         "walls: grey 0, red 1, orange 2, green 3+ visits; magenta circle = clock/driver incident while turning (time); "
                         "x = scan left out; cyan = passage to check" + legend), B])
    cv2.imwrite(path, np.hstack([pa, np.full((pa.shape[0], 10, 3), 255, np.uint8), pb]))


def _health_md(L, hl):
    if hl["issues"]:
        for i in hl["issues"]:
            L.append(f"- {'⚠ ' if i['level'] == 'warn' else ''}{i['text']}")
    else:
        L.append("- no problems found")
    for n in hl["notes"]:
        L.append(f"- note: {n}")
    live = [i for i in hl["incidents"] if not i["startup"]]
    if live:
        L += ["", "| Time | Room | Chair turned (±2 s) | What |", "|---|---|---|---|"]
        for i in live:
            L.append(f"| {i['t']:.0f} s | {i['room'] or '-'} | {i['turned_deg']:.0f}°{' ⚠' if i['heading_at_risk'] else ''} | {'; '.join(i['what'])} |")
    ws = hl.get("wall_spread_mm")
    if ws:
        L += ["", f"Map consistency: wall spread {ws['median']:.0f} mm median, {ws['p90']:.0f} mm p90 (how far apart the same wall "
                  "lands across the drive; lower is better)."]
    L.append(f"Floor tags: {hl.get('tag_sightings')} sightings of {hl.get('distinct_tags')} tags "
             f"({hl.get('tag_sightings_per_m', 0):.1f} per m driven).")


def markdown(title, run, sessions, rooms, doors, cov, healths, passages, verdict, merge=None):
    dur = sum(h["duration_s"] for h in healths) / 60
    dist = sum(h["distance_m"] for h in healths)
    L = [f"# Recording check: {title}", "",
         f"Map build `{run.run}`" + (f", {len(sessions)} recordings merged" if len(sessions) > 1 else "") +
         f", {dur:.1f} min, {dist:.0f} m driven, {len(rooms)} rooms found ({sum(r['hall'] for r in rooms)} hallway), "
         f"{len(doors)} doorways.", "",
         f"## Verdict: {verdict['summary']}", ""]
    L += [f"- {line}" for line in verdict["lines"]]
    if merge:
        L += ["", "## Recordings merged", "",
              "Each recording is placed in the first one's map frame by the floor tags (they don't move). "
              "Tag residual = how far each shared tag lands from its position in the first recording after the fit.", "",
              "| Recording | Map build | Shared tags | Move (x, y, turn) | Tag residual median / max |", "|---|---|---|---|---|"]
        for m in merge:
            L.append(f"| {m['recording']} | `{m['run']}` | {m.get('tags', '-')} | "
                     + (f"{m['T'][0]:+.3f}, {m['T'][1]:+.3f} m, {np.degrees(m['T'][2]):+.2f}° | {m['resid_median'] * 100:.1f} / {m['resid_max'] * 100:.1f} cm |"
                        if m.get("T") is not None and "resid_median" in m else "base | - |"))
    L += ["", "## Rooms", "",
          f"A wall counts as covered when it was seen on at least {S.MIN_VISITS} separate visits (more than "
          f"{S.VISIT_GAP_S:.0f} s apart, or in different recordings) from inside the room it faces. A room needs another "
          f"pass when under {S.ROOM_OK_SHARE * 100:.0f}% of its walls are covered.", ""]
    multi = len(sessions) > 1
    head = "| Room | Area | Walls covered (seen 0 / 1 / 2 / 3+ times) |" + (" Seen by each recording |" if multi else "") + \
           " Time there | Driving notes | Verdict |"
    L += [head, "|" + "---|" * (head.count("|") - 1)]
    for rm in rooms:
        c = cov["rooms"][rm["id"]]
        name = f"{rm['id']}{' (hallway)' if rm['hall'] else ''}"
        tips = verdict["tips"].get(rm["id"], [])
        per = (" " + " / ".join(f"{x * 100:.0f}%" for x in c["seen_by_session"]) + " |") if multi else ""
        L.append(f"| {name} | {rm['area']:.1f} m² | **{c['seen_twice'] * 100:.0f}%** ({c['visits0'] * 100:.0f} / {c['visits1'] * 100:.0f} / "
                 f"{c['visits2'] * 100:.0f} / {c['visits3'] * 100:.0f}%) |{per} {c['time_s'] / 60:.1f} min | {'; '.join(tips) or '-'} | "
                 f"{'**another pass**' if rm['id'] in verdict['redo_rooms'] else 'ok'} |")
    for ses, hl in zip(sessions, healths):
        L += ["", f"## Recording health{': ' + ses.label if multi else ''}", ""]
        _health_md(L, hl)
    L += ["", "## Narrow passages the chair drove through", "",
          "Map width vs the width single depth scans see (pose-free; within ±3 cm of a tape measure at 5 test spots). "
          "Next to furniture the scans can read too wide (the low cameras miss table and sofa tops and window ledges), "
          "so treat those rows as \"look\".", "",
          "| Room | Where (map x, y) | Map | Scans | Sides | Note |", "|---|---|---|---|---|---|"]
    for p in sorted(passages, key=lambda p: p["map_width"]):
        sw = "-" if p["scan_width"] is None else f"{p['scan_width'] * 100:.0f} cm"
        L.append(f"| {p['room'] or '-'} | {p['x']:.2f}, {p['y']:.2f} | {p['map_width'] * 100:.0f} cm | {sw} | "
                 f"{' / '.join(p['sides'])} | {'; '.join(p['flags']) or '-'} |")
    if not passages:
        L.append("| - | none found | | | | |")
    L += ["", "## Settings", "", "Exporter switches: " + ", ".join(f"`{k}={v}`" for k, v in S.EXPORTER_ENV.items()) +
          f". Chair width {S.CHAIR_WIDTH * 100:.0f} cm. Thresholds in `pipelines/settings.py`.", ""]
    return "\n".join(L)


def save_json(path, data):
    def conv(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, tuple)):
            return list(o)
        raise TypeError(type(o))
    json.dump(data, open(path, "w"), indent=1, default=conv)
