"""Narrow passages on the map vs what single depth scans see there (no ground truth).

Ported from output/comparisons/passages/passage_width.py (2026-11-17).  A pinch is a free-space centre-line point
with an obstacle straight across at about the same distance, 0.45-1.3 m wide.  Map width = the narrowest crossing
over +-15 cm along the passage and +-15 deg; single-scan width = scans that see both sides at once, points
0-0.6 m high (footplate to armrest), each side's 3rd innermost point in a 20 cm slab; both sides come from the
same instant, so pose error can't change it.  Checked against a tape measure at 5 spots: within +-3 cm.
Caveat: the low cameras can't see table / sofa tops or window ledges from close by, so next to those the scan
width reads too wide; treat differences next to furniture as "look", not as errors."""
import numpy as np
from scipy import ndimage

from . import settings as S
from .rooms import thin, furniture_mask

WMIN = 0.45
STEP = 0.004


def _at(run, P):
    r, c = run.cell(P[..., 0], P[..., 1])
    ok = run.inside(r, c)
    v = np.full(P.shape[:-1], 205, np.uint8)
    v[ok] = run.g[r[ok], c[ok]]
    return v


def width(run, c, u, t):
    """bottleneck width (m) at map point c across direction u; stops at occupied cells."""
    best = np.inf
    d = np.arange(STEP, 1.2, STEP)
    for s in np.arange(-0.15, 0.1501, 0.025):
        p0 = c + s * t
        if _at(run, p0[None])[0] < 50:
            continue
        for th in np.radians(np.arange(-15, 15.1, 5)):
            uu = np.cos(th) * u + np.sin(th) * t
            tot = 0.0
            for sg in (1, -1):
                v = _at(run, p0 + sg * d[:, None] * uu) < 50
                if not v.any():
                    tot = np.inf
                    break
                tot += d[np.argmax(v)] - STEP / 2
            best = min(best, tot)
    return best


def find(run):
    g, res = run.g, run.res
    occ, free = g < 50, g > 250
    D, (ir, ic) = ndimage.distance_transform_edt(~occ, return_indices=True)
    D = D * res
    sk = thin(free) & free
    rr, cc = np.nonzero(sk & (2 * D >= WMIN) & (2 * D <= S.NAV_NARROW + 0.1))
    cand = []
    for r, c in zip(rr, cc):
        v = np.array([ic[r, c] - c, -(ir[r, c] - r)], float)
        n = np.hypot(*v)
        if n == 0:
            continue
        v /= n
        k = np.arange(1, int(1.5 / res))
        r2 = np.round(r + k * v[1]).astype(int)
        c2 = np.round(c - k * v[0]).astype(int)
        ok = run.inside(r2, c2)
        hit = ok & occ[np.clip(r2, 0, run.H - 1), np.clip(c2, 0, run.W - 1)]
        if not hit.any():
            continue
        dop = k[np.argmax(hit)] * res
        if dop > D[r, c] + 0.06:
            continue
        cand.append((D[r, c] + dop, r, c, v))
    cand.sort(key=lambda a: a[0])
    keep = []
    for w, r, c, v in cand:
        if any(np.hypot(r - r2, c - c2) * res < 0.25 for _, r2, c2, _ in keep):
            continue
        keep.append((w, r, c, v))
    furn = furniture_mask(run.sem, run.H, run.W)
    out = []
    for w, r, c, v in keep:
        x, y = run.xy(r, c)
        P = np.array([float(x), float(y)])
        u = np.array([v[0], v[1]])                     # map pixel (x right, y up) = map frame directions
        t = np.array([-u[1], u[0]])
        if (_at(run, np.array([P + 0.3 * t, P - 0.3 * t])) <= 250).any():
            continue
        sides = []
        for sg in (1, -1):
            d = np.arange(0.01, 1.0, 0.01)
            pts = P + sg * d[:, None] * u
            k = np.argmax(_at(run, pts) < 50)
            r_, c_ = run.cell(*pts[k])
            win = (slice(max(int(r_) - 2, 0), int(r_) + 3), slice(max(int(c_) - 2, 0), int(c_) + 3))
            o_ = occ[win]
            sides.append("furniture" if o_.sum() and (furn[win] & o_).sum() > 0.5 * o_.sum() else "wall")
        out.append(dict(p=P, u=u, t=t, sides=sides))
    return out


def scan_widths(sessions, pinches):
    if not pinches:
        return []
    C = np.array([p["p"] for p in pinches])
    res = [[] for _ in pinches]
    for ses in sessions:
        for nid in ses.ids:
            if nid in ses.stale:
                continue
            _, x, y, _ = ses.pose[nid]
            near = np.nonzero(np.hypot(C[:, 0] - x, C[:, 1] - y) < 2.5)[0]
            if not len(near):
                continue
            p = ses.rec.scan(nid)
            if p is None:
                continue
            k = (p[:, 2] >= 0.0) & (p[:, 2] <= 0.60) & (np.hypot(p[:, 0], p[:, 1]) >= 0.3)
            Wp = ses.to_world(nid, p[k])
            for j in near:
                pc, u, t = pinches[j]["p"], pinches[j]["u"], pinches[j]["t"]
                a = (Wp - pc) @ u
                b = (Wp - pc) @ t
                sl = (np.abs(b) <= 0.10) & (np.abs(a) <= 1.0)
                A, B = a[sl & (a < 0)], a[sl & (a > 0)]
                if len(A) < 8 or len(B) < 8:
                    continue
                res[j].append(np.sort(B)[2] - np.sort(A)[-3])
    return res


def analyse(sessions, run, room_at):
    """sessions: maps.Session list in run's frame; room_at(x, y) -> room id.  Only passages the chair drove
    through (in any session) are kept."""
    pin = find(run)
    sw = scan_widths(sessions, pin)
    P = np.concatenate([np.c_[ses.x, ses.y] for ses in sessions])
    out = []
    for p, s in zip(pin, sw):
        w = width(run, p["p"], p["u"], p["t"])
        a = (P - p["p"]) @ p["u"]
        b = (P - p["p"]) @ p["t"]
        driven = bool(((np.abs(b) < 0.15) & (np.abs(a) < max(0.05, w / 2 - 0.05))).any()) if np.isfinite(w) else False
        if not driven:
            continue
        scan = float(np.median(s)) if len(s) >= 3 else None
        item = dict(x=float(p["p"][0]), y=float(p["p"][1]), u=p["u"].tolist(), sides=p["sides"], map_width=float(w),
                    scan_width=scan, scan_n=len(s), room=int(room_at(*p["p"])))
        flags = []
        if scan is not None:
            if w < S.CHAIR_WIDTH <= scan:
                flags.append("map blocks it, scans say the chair fits")
            elif w < scan - S.PASS_DIFF:
                flags.append(f"map {100 * (scan - w):.0f} cm narrower than the scans")
            elif w > scan + S.PASS_DIFF:
                flags.append(f"map {100 * (w - scan):.0f} cm WIDER than the scans")
        elif w < S.CHAIR_WIDTH:
            flags.append("map narrower than the chair (no scan check possible)")
        item["flags"] = flags
        item["furniture_side"] = "furniture" in p["sides"]
        out.append(item)
    return out
