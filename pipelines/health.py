"""Recording health without ground truth: driver / clock problems from the bag's /rosout, gaps in the data,
what the map build had to leave out or correct, and the map's own wall-consistency numbers."""
import re

import numpy as np

from . import settings as S

CLOCK = re.compile(r"clock jumped by ([0-9.]+) s")
ENCODER = re.compile(r"Encoder dt (\d+) ms exceeds")
IGNORE_NODES = {"rviz", "rviz2"}


def read_rosout(bag):
    """[(t, level, node, msg)] from the bag's /rosout; [] if the bag can't be read."""
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rcl_interfaces.msg import Log
    except ImportError:
        return None
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    r.set_filter(rosbag2_py.StorageFilter(topics=["/rosout"]))
    out = []
    while r.has_next():
        _, data, t = r.read_next()
        m = deserialize_message(data, Log)
        out.append((t * 1e-9, int(m.level), m.name, m.msg))
    return out


def analyse(ses, room_of_time):
    """ses: maps.Session (one recording, in the checked grid's frame); room_of_time(ses, t) -> room id at
    absolute time t of that recording."""
    rec = ses.rec
    issues, notes = [], []
    t0 = ses.t0
    dur = float(ses.t_all[-1] - ses.t_all[0]) if len(ses.t_all) > 1 else 0.0
    out = dict(duration_s=dur, distance_m=float(rec.path_odo[-1]) if len(rec.path_odo) else 0.0, nodes=int(len(ses.t_all)))
    # --- driver / clock events -------------------------------------------------------------------------------
    log = read_rosout(rec.bag) if rec.bag else None
    events = []
    if log is None:
        notes.append("no bag next to the database (or no bag reader), so driver and clock events were not checked")
    else:
        warn_nodes = {}
        for t, lv, node, msg in log:
            kind = None
            m = CLOCK.search(msg)
            if m:
                kind, size = "LUCI clock jump", f"{float(m.group(1)):.1f} s"
            m2 = ENCODER.search(msg)
            if m2:
                kind, size = "wheel_odom dropped an encoder frame", f"{int(m2.group(1))} ms gap"
            if kind:
                events.append(dict(t=t - t0, kind=kind, size=size))
            elif lv >= 30 and node not in IGNORE_NODES:
                warn_nodes[node] = warn_nodes.get(node, 0) + 1
        out["other_warnings"] = warn_nodes
    # group events within 3 s into incidents
    incidents = []
    for e in sorted(events, key=lambda e: e["t"]):
        if incidents and e["t"] - incidents[-1]["t_end"] <= 3.0:
            incidents[-1]["what"].append(f"{e['kind']} ({e['size']})")
            incidents[-1]["t_end"] = e["t"]
        else:
            incidents.append(dict(t=e["t"], t_end=e["t"], what=[f"{e['kind']} ({e['size']})"]))
    for inc in incidents:
        ta = t0 + inc["t"]
        inc["startup"] = inc["t"] < S.STARTUP_S
        if inc["startup"]:
            continue
        _, _, y0 = ses.at_time(ta - 2.0)
        _, _, y1 = ses.at_time(inc["t_end"] + t0 + 2.0)
        inc["turned_deg"] = float(abs(np.degrees(y1 - y0)))
        inc["room"] = int(room_of_time(ses, ta))
        x, y, _ = ses.at_time(ta)
        inc["x"], inc["y"] = float(x), float(y)
        inc["heading_at_risk"] = inc["turned_deg"] > S.EVENT_TURN_DEG
    out["incidents"] = incidents
    live = [i for i in incidents if not i["startup"]]
    if live:
        risky = [i for i in live if i["heading_at_risk"]]
        issues.append(dict(
            level="warn" if risky else "info",
            text=f"{len(live)} driver/clock incident(s) while recording" +
                 (f"; {len(risky)} while the chair was turning (heading at risk; the map build corrects heading "
                  f"from the wheel twist, but check those rooms for doubled walls)" if risky else
                  " (chair not turning, little effect expected)")))
    # --- gaps in the data --------------------------------------------------------------------------------------
    # RTAB-Map adds a node only when the chair moves, so a gap counts only if the chair moved across it
    gaps = np.diff(ses.t_all)
    moved = np.hypot(np.diff(ses.x_all), np.diff(ses.y_all))
    turned = np.degrees(np.abs(np.diff(ses.yaw_all)))
    big = np.nonzero((gaps > S.DATA_GAP_S) & (ses.t_all[:-1] - t0 >= S.STARTUP_S) &
                     ((moved > S.GAP_MOVE_M) | (turned > S.GAP_TURN_DEG)))[0]
    out["data_gaps"] = [dict(t=float(ses.t_all[i] - t0), length_s=float(gaps[i]), moved_m=float(moved[i]), turned_deg=float(turned[i]),
                             room=int(room_of_time(ses, ses.t_all[i]))) for i in big]
    if len(big):
        issues.append(dict(level="warn", text=f"{len(big)} gap(s) longer than {S.DATA_GAP_S:.0f} s in the data while the chair "
                                              f"was moving (longest {gaps[big].max():.1f} s)"))
    # --- what the map build left out / corrected (from its metrics) ---------------------------------------------
    stale = sorted(ses.stale.items(), key=lambda kv: kv[1])
    out["stale_scans"] = [dict(node=n, t=float(t), room=int(room_of_time(ses, t0 + t))) for n, t in stale]
    if stale:
        issues.append(dict(level="info", text=f"{len(stale)} depth scan(s) left out of the map because their data was "
                                              f"older than their time stamp (at {', '.join(f'{t:.0f} s' for _, t in stale[:6])})"))
    out["odom_twist_vs_pose_deg"] = ses.metric(r"wheel_odom pose vs integral\(wz\) over the run ([-+0-9.]+) deg")
    out["tag_sightings"] = ses.metric(r"landmark_obs=(\d+)", int)
    out["distinct_tags"] = ses.metric(r"distinct_tags=(\d+)", int)
    out["scans_dropped_clean"] = ses.metric(r"scan clean: scans=\d+ dropped=(\d+)", int)
    m = re.search(r"walls manhattan: .*?global ([0-9.]+) mm median\s+p90 [0-9.]+ / [0-9.]+ / ([0-9.]+)", ses.metrics)
    if not m:
        m = re.search(r"walls tag GTSAM\s*: .*?global ([0-9.]+) mm median\s+p90 [0-9.]+ / [0-9.]+ / ([0-9.]+)", ses.metrics)
    if m:
        out["wall_spread_mm"] = dict(median=float(m.group(1)), p90=float(m.group(2)))
    if out["tag_sightings"] is not None and out["distance_m"] > 0:
        out["tag_sightings_per_m"] = out["tag_sightings"] / out["distance_m"]
        if out["tag_sightings"] == 0:
            issues.append(dict(level="warn", text="no tag sightings: nothing anchors the map against drift"))
    out["issues"], out["notes"] = issues, notes
    return out
