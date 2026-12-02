"""Fine alignment of a group of re-recording scans to the base map's walls (merging, dev only).

The tag fit lines two recordings up as a whole (KP_01 -> KP_02: within 1.3 cm of the ground-truth
transform), but each recording has its own few-cm pose error per room, so the same wall lands a few cm apart
(KP_01's room-2 scans: 3.2 cm median from KP_02's walls after the tag fit).  Pooled into one grid, the two copies
make a band thick enough for the thinning step to keep as a furniture core (passages 10-13 cm narrower).
So each group (a re-recording's scans taken in one room of the base map) gets a small rigid correction:
point-to-wall ICP against the base map's straight walls, with a penalty that keeps the correction at zero along
directions the group's walls don't constrain (a group seeing one long wall must not slide along it).  Accepted
only if small (<= 15 cm, <= 2 deg) and the median distance to the walls drops by >= 10 %; otherwise the tag fit
stands."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

MAX_SHIFT, MAX_ROT_DEG, MIN_GAIN = 0.15, 2.0, 0.10
MATCH, HUBER = 0.10, 0.03          # m: matches within, Huber scale
REG = 0.05                         # penalty: a direction needs > ~5 % of the points' information to move
MIN_POINTS = 2000


def wall_model(run):
    """occupied cell centres of the base map, their wall normals (structure tensor) and straightness."""
    occ = (run.g < 50).astype(np.float32)
    b = cv2.GaussianBlur(occ, (0, 0), 1.0)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)          # d/dx (columns = +x)
    gy = -cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)         # d/dy (rows run towards -y)
    J = [cv2.GaussianBlur(a, (0, 0), 2.0) for a in (gx * gx, gx * gy, gy * gy)]
    r, c = np.nonzero(occ > 0)
    jxx, jxy, jyy = (a[r, c] for a in J)
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    tr = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(tr, 1e-9)
    x, y = run.xy(r, c)
    return np.c_[x, y], np.c_[np.cos(th), np.sin(th)], coh


class Walls:
    def __init__(self, run):
        self.Q, self.N, coh = wall_model(run)
        keep = coh > 0.5                                   # straight walls only
        self.Q, self.N = self.Q[keep], self.N[keep]
        self.tree = cKDTree(self.Q)

    def dist(self, P):
        d, j = self.tree.query(P, distance_upper_bound=MATCH)
        ok = j < len(self.Q)
        out = np.full(len(P), np.inf)
        out[ok] = np.abs(((P[ok] - self.Q[j[ok]]) * self.N[j[ok]]).sum(1))
        return out


def refine(walls, P):
    """P: (n, 2) wall-band points of one group, already in the base frame (tag fit).  -> (dx, dy, dyaw about the
    group's centroid, info).  dx = dy = dyaw = 0 when not accepted."""
    info = dict(points=int(len(P)))
    if len(P) < MIN_POINTS:
        info["result"] = "too few points"
        return np.zeros(3), np.zeros(2), info
    c = P.mean(0)
    x = np.zeros(3)                                         # tx, ty, theta (about c)
    d0 = walls.dist(P)
    info["before_median"] = float(np.median(d0[np.isfinite(d0)])) if np.isfinite(d0).any() else None
    for _ in range(25):
        cs, sn = np.cos(x[2]), np.sin(x[2])
        V = P - c
        Z = np.c_[cs * V[:, 0] - sn * V[:, 1], sn * V[:, 0] + cs * V[:, 1]] + c + x[:2]
        d, j = walls.tree.query(Z, distance_upper_bound=MATCH)
        ok = j < len(walls.Q)
        if ok.sum() < MIN_POINTS // 2:
            break
        n, q, z = walls.N[j[ok]], walls.Q[j[ok]], Z[ok]
        r = ((z - q) * n).sum(1)
        w = np.where(np.abs(r) < HUBER, 1.0, HUBER / np.maximum(np.abs(r), 1e-9))
        v = z - c - x[:2]
        Jm = np.c_[n[:, 0], n[:, 1], n[:, 0] * -v[:, 1] + n[:, 1] * v[:, 0]]
        lam = REG * w.sum()
        L = np.diag([lam, lam, lam * 1.0])                  # rotation penalised as a translation at 1 m
        A = Jm.T @ (Jm * w[:, None]) + L
        bvec = -(Jm.T @ (w * r)) - L @ x
        dx = np.linalg.solve(A, bvec)
        x = x + dx
        if np.abs(dx[:2]).max() < 1e-4 and abs(dx[2]) < 1e-5:
            break
    cs, sn = np.cos(x[2]), np.sin(x[2])
    V = P - c
    Z = np.c_[cs * V[:, 0] - sn * V[:, 1], sn * V[:, 0] + cs * V[:, 1]] + c + x[:2]
    d1 = walls.dist(Z)
    info["after_median"] = float(np.median(d1[np.isfinite(d1)])) if np.isfinite(d1).any() else None
    info.update(shift_m=[float(x[0]), float(x[1])], rot_deg=float(np.degrees(x[2])))
    good = (info["before_median"] is not None and info["after_median"] is not None and
            np.hypot(*x[:2]) <= MAX_SHIFT and abs(np.degrees(x[2])) <= MAX_ROT_DEG and
            info["after_median"] <= (1 - MIN_GAIN) * info["before_median"])
    info["result"] = "applied" if good else "not applied (too large or no clear gain)"
    return (x if good else np.zeros(3)), c, info


def compose(T, x, c):
    """the rigid transform 'T, then rotate by x[2] about c and shift by x[:2]' as (tx, ty, yaw)."""
    tx, ty, th = T
    cs, sn = np.cos(x[2]), np.sin(x[2])
    # p' = R2 (R1 p + t1 - c) + c + d = R2 R1 p + R2 (t1 - c) + c + d
    t1 = np.array([tx, ty]) - c
    t = np.array([cs * t1[0] - sn * t1[1], sn * t1[0] + cs * t1[1]]) + c + x[:2]
    return np.array([t[0], t[1], th + x[2]])
