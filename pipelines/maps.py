"""Load one recording (RTAB-Map database + its bag) and one exporter run of it, in the map frame.
No ground truth is read anywhere in the pipelines."""
import csv, glob, os, re, sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import settings as S

sys.path.insert(0, "/app/semantic")
import label_scans as L   # noqa: E402  (RTAB-Map database reader)


def stem_of(db_rel):
    return os.path.splitext(os.path.basename(db_rel))[0]


class Recording:
    """The database (scans, odometry nodes, tag links) and the bag next to it."""

    def __init__(self, db_rel):
        self.db_rel = db_rel
        self.stem = stem_of(db_rel)
        self.db_path = os.path.join(S.DATABASES, db_rel)
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(self.db_path)
        self.db = L.DB(self.db_path)
        bag = os.path.join(os.path.dirname(self.db_path), self.stem + "_mapping")
        self.bag = bag if os.path.isdir(bag) else None
        # wheel odometry (the database's node poses): smooth, so speed and turn rate come from here, not from the
        # optimised poses, whose small node-to-node corrections add up to fake distance
        ids = self.db.ids[np.argsort(self.db.stamps)]
        self.t_odo = np.sort(self.db.stamps)
        x = np.array([self.db.node[i][1][0, 3] for i in ids])
        y = np.array([self.db.node[i][1][1, 3] for i in ids])
        h = np.unwrap([np.arctan2(self.db.node[i][1][1, 0], self.db.node[i][1][0, 0]) for i in ids])
        self.path_odo = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        self.turned_odo = np.r_[0.0, np.cumsum(np.abs(np.diff(h)))]

    def speed(self, t, half=0.5):
        """m/s from wheel odometry over +-half s."""
        return (np.interp(t + half, self.t_odo, self.path_odo) - np.interp(t - half, self.t_odo, self.path_odo)) / (2 * half)

    def turn_rate(self, t, half=0.5):
        """deg/s, absolute, from wheel odometry."""
        return np.degrees(np.interp(t + half, self.t_odo, self.turned_odo) - np.interp(t - half, self.t_odo, self.turned_odo)) / (2 * half)

    def scan(self, nid):
        """wall-band points of one scan in the robot frame, camera offset applied: (N, 3)."""
        p = self.db.scan(nid)
        if p is None:
            return None
        k = np.isfinite(p).all(1)
        p = p[k]
        return np.c_[p[:, 0] + S.SCAN_DX, p[:, 1] + S.SCAN_DY, p[:, 2]]


class Run:
    """One exporter run: grid, semantic picture, final poses, scans left out, metrics."""

    def __init__(self, stem, run):
        self.stem, self.run = stem, run
        self.dir = f"{S.OUTPUT}/{stem}/{run}"
        pgm = sorted(glob.glob(f"{self.dir}/grid/*.pgm"))
        if not pgm:
            raise FileNotFoundError(f"no grid in {self.dir}")
        self.base = pgm[0][:-4]
        self.g = cv2.imread(self.base + ".pgm", cv2.IMREAD_UNCHANGED)
        self.yaml = open(self.base + ".yaml").read()
        self.res = float(re.search(r"resolution:\s*([0-9.]+)", self.yaml).group(1))
        self.ox, self.oy = (float(v) for v in re.search(r"origin:\s*\[\s*([-0-9.e]+),\s*([-0-9.e]+)", self.yaml).groups())
        self.H, self.W = self.g.shape
        sem = self.base + "_semantic.png"
        self.sem = cv2.imread(sem) if os.path.exists(sem) else None
        mp = f"{self.dir}/metrics.txt"
        self.metrics = open(mp).read() if os.path.exists(mp) else ""
        # final poses (map frame): id -> (stamp, x, y, yaw)
        self.pose = {}
        for r in csv.DictReader(open(f"{self.dir}/poses_final.csv")):
            i = int(r["id"])
            if i <= 0:
                continue
            yaw = Rot.from_quat([float(r[k]) for k in ("qx", "qy", "qz", "qw")]).as_euler("zyx")[0]
            self.pose[i] = (float(r["stamp"]), float(r["x"]), float(r["y"]), yaw)
        ids = sorted(self.pose, key=lambda i: self.pose[i][0])
        self.ids = np.array(ids)
        self.t = np.array([self.pose[i][0] for i in ids])
        self.x = np.array([self.pose[i][1] for i in ids])
        self.y = np.array([self.pose[i][2] for i in ids])
        self.yaw = np.unwrap([self.pose[i][3] for i in ids])
        self.t0 = float(self.t[0]) if len(self.t) else 0.0
        m = re.search(r"stale scan check.*?left out.*?: (.*)", self.metrics)
        self.stale = {}
        if m:
            for s in m.group(1).split(", "):
                mm = re.match(r"(\d+)@([0-9.]+)s", s.strip())
                if mm:
                    self.stale[int(mm.group(1))] = float(mm.group(2))
        self.path = np.r_[0.0, np.cumsum(np.hypot(np.diff(self.x), np.diff(self.y)))]   # (distance only; speed: Recording)

    # grid <-> map frame
    def cell(self, x, y):
        c = np.floor((np.asarray(x) - self.ox) / self.res).astype(int)
        r = np.floor(self.H - (np.asarray(y) - self.oy) / self.res).astype(int)
        return r, c

    def xy(self, r, c):
        return self.ox + (np.asarray(c) + 0.5) * self.res, self.oy + (self.H - np.asarray(r) - 0.5) * self.res

    def inside(self, r, c):
        return (r >= 0) & (r < self.H) & (c >= 0) & (c < self.W)

    def at_time(self, t):
        """chair position / heading at absolute time t (interpolated)."""
        return np.interp(t, self.t, self.x), np.interp(t, self.t, self.y), np.interp(t, self.t, self.yaw)

    def to_world(self, nid, pts):
        _, x, y, yaw = self.pose[nid]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.c_[c * pts[:, 0] - s * pts[:, 1] + x, s * pts[:, 0] + c * pts[:, 1] + y]

    def metric(self, pattern, cast=float, default=None):
        m = re.search(pattern, self.metrics)
        return cast(m.group(1)) if m else default


class Session:
    """One recording's trajectory and scans, placed in the map frame of the grid being checked.
    T = (tx, ty, yaw) moves the recording's own map frame (its run) into that frame; identity for a
    single-recording check, the tag alignment for a recording merged into another."""

    def __init__(self, rec, run, T=(0.0, 0.0, 0.0), label=None, ids=None, node_T=None):
        """ids: only these nodes' scans went into the grid (a re-recording merged room by room); coverage,
        driving and passages use only them, health (t_all ...) the whole recording.  node_T: per-node transforms
        (merging aligns each room's scans separately); T for nodes not in it."""
        self.rec, self.own, self.T = rec, run, tuple(float(v) for v in T)
        self.label = label or rec.stem
        node_T = node_T or {}

        def place(i, x, y, yaw):
            tx, ty, th = node_T.get(i, self.T)
            c, s = np.cos(th), np.sin(th)
            return c * x - s * y + tx, s * x + c * y + ty, yaw + th

        self.pose = {i: (t, *place(i, x, y, yaw)) for i, (t, x, y, yaw) in run.pose.items()}
        self.t0 = run.t0
        self.t_all = run.t
        xyz = np.array([self.pose[i][1:] for i in run.ids]) if len(run.ids) else np.zeros((0, 3))
        self.x_all, self.y_all = xyz[:, 0], xyz[:, 1]
        self.yaw_all = np.unwrap(xyz[:, 2]) if len(xyz) else xyz[:, 2]
        keep = np.ones(len(run.ids), bool) if ids is None else np.isin(run.ids, np.array(sorted(ids)))
        self.ids, self.t = run.ids[keep], run.t[keep]
        self.x, self.y, self.yaw = self.x_all[keep], self.y_all[keep], self.yaw_all[keep]
        self.partial = ids is not None
        self.stale, self.metrics = run.stale, run.metrics

    def at_time(self, t):
        return np.interp(t, self.t_all, self.x_all), np.interp(t, self.t_all, self.y_all), np.interp(t, self.t_all, self.yaw_all)

    def to_world(self, nid, pts):
        _, x, y, yaw = self.pose[nid]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.c_[c * pts[:, 0] - s * pts[:, 1] + x, s * pts[:, 0] + c * pts[:, 1] + y]

    def metric(self, pattern, cast=float, default=None):
        m = re.search(pattern, self.metrics)
        return cast(m.group(1)) if m else default
