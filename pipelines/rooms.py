"""Split a finished grid into rooms and a hallway (no ground truth).

Ported from the prototype output/comparisons/rooms/room_split.py (2026-11-17), defaults only.  On the six test
recordings it gave 4 rooms + hallway every time and 95.7-97.9 % agreement with the user's hand-drawn outlines;
the per-room re-record flags matched the outline-based ones in 29 of 30 cases.
  1. doorways = gaps in wall lines: from each wall end (not on furniture), a fan of rays +-45 deg around the
     wall direction; another wall 0.6-1.8 m away across mostly open floor makes a doorway line;
  2. hallway by shape: centre-line stretches >= 2 m with a steady half-width of 0.40-0.85 m and walls on both
     sides; if several qualify, the one opening to the most rooms (the hub);
  3. the rest is cut along doorway lines; pieces >= 1.5 m2 are rooms, rooms < 3 m2 merge into a neighbour.
  4. (opt-in, ROOMS_POCKETS=1) fenced pockets the chair can't use go to the room whose box they square off."""
import os
from collections import deque

import cv2
import numpy as np
from scipy import ndimage

MIN_ROOM_M2 = 1.5
FURN_BGR = np.array([[40, 40, 220], [150, 150, 255]])    # furniture colours in the exporter's semantic picture
DOOR_BGR = np.array([0, 140, 255])
DOOR_MIN, DOOR_MAX, WALK = 0.60, 1.80, 12
FAN = list(range(-45, 46, 5))
HALL_HALF, HALL_LEN, HALL_STD, HALL_BRIDGE = (0.40, 0.85), 2.0, 0.15, 0.6
BLOB_HALF = 0.085
SMALL_ROOM_M2 = 3.0
# Pockets (step 4, opt-in; see pockets_to_rooms)
POCKETS = os.environ.get("ROOMS_POCKETS") == "1"
POCKET_CLEAR = 0.75      # m: floor narrower than this can't be used by the chair (0.65 m wide + 5 cm a side)
POCKET_MIN_M2 = 0.20     # smaller pieces are corners and gaps between furniture; left to the nearest-room fill
POCKET_FENCED = 0.75     # share of the piece's edge that must be obstacle or unseen floor
POCKET_RING = 0.30       # m: rooms whose floor is this close (across the fence) are candidates
POCKET_NEAR = 1.0        # m: each candidate's box is measured on its floor this close to the pocket


def thin(img):
    """Zhang-Suen thinning (bool image -> 1-cell-wide centre lines)."""
    img = img.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            P = np.pad(img, 1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            c = ((p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)) if step == 0 else ((p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            m = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if m.any():
                img[m] = 0
                changed = True
        if not changed:
            return img.astype(bool)


def furniture_mask(sem, H, W):
    if sem is None:
        return np.zeros((H, W), bool)
    px = sem[1::3, 1::3][:H, :W].astype(int)
    out = np.zeros((H, W), bool)
    out[:px.shape[0], :px.shape[1]] = (np.abs(px[:, :, None, :] - FURN_BGR[None, None]).sum(3) < 60).any(2)
    return out


def _perp_sections(order, wallish, open_, dist, res):
    H, W = wallish.shape
    P = np.array(order, float)
    out = {}
    win = max(3, int(round(0.6 / res)))
    for i, p in enumerate(order):
        seg = P[max(0, i - win):i + win + 1]
        if len(seg) < 5:
            continue
        q = seg - seg.mean(0)
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        n = np.array([-vt[0][1], vt[0][0]])
        ends = []
        for sgn in (-1, 1):
            hit = None
            for k in np.arange(1, (1.35 * dist[p] + 0.05) / res, 0.5):
                rr, cc = int(round(p[0] + sgn * n[0] * k)), int(round(p[1] + sgn * n[1] * k))
                if not (0 <= rr < H and 0 <= cc < W):
                    break
                if not open_[rr, cc]:
                    if wallish[rr, cc]:
                        hit = (rr, cc)
                    break
            if hit is None:
                break
            ends.append(hit)
        if len(ends) == 2:
            out[p] = (ends[0], ends[1])
    return out


def _sweep(m, H, W, perp):
    """hallway floor swept by cross-sections square to the corridor."""
    pts = [tuple(p) for p in np.argwhere(m)]
    S_ = set(pts)
    nbrs = lambda p: [(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                      if (a, b) != (0, 0) and (p[0] + a, p[1] + b) in S_]
    ends = [p for p in pts if len(nbrs(p)) == 1] or pts[:1]
    order, seen, dq = [], {ends[0]}, deque([ends[0]])
    while dq:
        p = dq.popleft()
        order.append(p)
        for q in nbrs(p):
            if q not in seen:
                seen.add(q)
                dq.append(q)
    xsec = _perp_sections(order, *perp)
    secs = []
    for i, p in enumerate(order):
        if p not in xsec:
            continue
        a, b = np.array(xsec[p][0], float), np.array(xsec[p][1], float)
        if secs:
            pa, pb = secs[-1][1], secs[-1][2]
            if np.linalg.norm(a - pa) + np.linalg.norm(b - pb) > np.linalg.norm(a - pb) + np.linalg.norm(b - pa):
                a, b = b, a
        secs.append((i, a, b))
    out = np.zeros((H, W), np.uint8)
    for (i0, a0, b0), (i1, a1, b1) in zip(secs, secs[1:]):
        if i1 - i0 > 30:
            continue
        cv2.fillConvexPoly(out, np.array([a0[::-1], b0[::-1], b1[::-1], a1[::-1]], np.int32), 1)
    for _, a, b in secs:
        cv2.line(out, (int(a[1]), int(a[0])), (int(b[1]), int(b[0])), 1, 2)
    return out > 0


def _sides(lab, area, p, q):
    """per side of the line p-q (cells): the largest free-space area it touches, sampled all along the line
    3-8 cells off it (one sample off the middle can land in a pocket by furniture: BK_01's bathroom door)."""
    H, W = lab.shape
    P, Q = np.array(p, float), np.array(q, float)
    v = Q - P
    nrm = np.array([-v[1], v[0]]) / (np.linalg.norm(v) + 1e-9)
    out = []
    for s_ in (-1, 1):
        seen = set()
        for t in np.linspace(0.1, 0.9, 9):
            for o in range(3, 9):
                rr, cc = (P + t * v + nrm * s_ * o).astype(int)
                if 0 <= rr < H and 0 <= cc < W and lab[rr, cc]:
                    seen.add(int(lab[rr, cc]))
                    break
        out.append(max(seen, key=lambda l: area[l]) if seen else 0)
    return out


def _room_separating(lines, closures, free, res):
    """Keep only doorway lines that separate two room-sized areas (2026-11-18).  A line drawn from a short wall
    stub to a fixture inside a room cuts off a fragment; the old step merged fragments into the neighbour with the
    longest boundary, often the wrong room (KP_04's bathroom went 3 ways, IoU 0.23).  Here a line with a fragment
    (< MIN_ROOM_M2 of free floor; not SMALL_ROOM_M2: BK_01's bathroom has only 2.9 m2 of free floor between its
    fixtures) on either side is dropped, the pieces rejoin, and this repeats until every line has a
    room-sized area on both sides.  Smallest pairs first (the line whose larger side is smallest): a room cut
    into fragments reassembles before a fragment joins a big neighbour through the real doorway (dropping the
    smallest fragment's line first broke BK_01's bathroom door)."""
    keep = list(lines)
    while True:
        barrier = np.zeros(free.shape, np.uint8)
        for p, q, _ in keep + closures:
            cv2.line(barrier, (p[1], p[0]), (q[1], q[0]), 1, 3)
        lab, n = ndimage.label(free & (barrier == 0))
        area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(n + 1)) * res * res
        drop = None
        for i, (p, q, w) in enumerate(keep):
            a, b = _sides(lab, area, p, q)
            if a and b and a != b and min(area[a], area[b]) < MIN_ROOM_M2:
                if drop is None or max(area[a], area[b]) < drop[1]:
                    drop = (i, max(area[a], area[b]))
        if drop is None:
            return keep
        keep.pop(drop[0])


def home_angle(g):
    """direction of the home's walls (rad, image frame; the 90-degree-periodic mean of wall-edge directions)."""
    b = cv2.GaussianBlur((g < 50).astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.angle((np.hypot(gx, gy) * np.exp(4j * np.arctan2(gy, gx))).sum()) / 4)


def pockets_to_rooms(lab, g, res):
    """Fenced pockets of floor the chair can't use go to the room they stand in (2026-11-19, opt-in).

    A pocket is a piece of floor narrower than POCKET_CLEAR (morphological opening), >= POCKET_MIN_M2, with at
    least POCKET_FENCED of its edge obstacle or unseen: a bathtub, a shower tray, the inside of a wardrobe.  The
    nearest-room fill splits such a piece between whatever rooms are closest, often through its fence (the
    bathtub went to the living room and hallway on all six test maps).  Furniture stands inside a room, against
    its walls, so the pocket is given to the neighbouring room (floor within POCKET_RING, across the fence) whose
    box it squares off: the room's box in the home's wall frame, measured on its floor within POCKET_NEAR of the
    pocket, grows least beyond the pocket's own area.  A tub along a bathroom's side wall fills exactly the strip
    the bathroom's box gains; for the living room on the other side of that wall, or the hallway at its open
    end, the box would grow along their whole side.  Six test maps (one apartment): mean IoU 0.845 -> 0.876,
    all six better, the tub went to the bathroom on every map.
    -> (new lab, [dict(cells, area, fenced, was, to, scores)])."""
    H, W = lab.shape
    free = g > 250
    D = int(round(POCKET_CLEAR / res)) | 1
    opened = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (D, D))) > 0
    comp, n = ndimage.label(free & ~opened, structure=np.ones((3, 3)))
    if n == 0:
        return lab, []
    area = ndimage.sum(np.ones_like(comp), comp, index=np.arange(n + 1)) * res * res
    pk = []
    for i in range(1, n + 1):
        if area[i] < POCKET_MIN_M2:
            continue
        m = comp == i
        edge = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
        fenced = float((edge & ~free).sum() / max(1, edge.sum()))
        if fenced >= POCKET_FENCED:
            pk.append((m, float(area[i]), fenced))
    if not pk:
        return lab, []
    allp = np.zeros((H, W), bool)
    for m, _, _ in pk:
        allp |= m
    lab0 = np.where(allp, 0, lab)
    th = home_angle(g)
    rr, cc = np.mgrid[0:H, 0:W]
    U = np.cos(th) * cc + np.sin(th) * rr
    V = -np.sin(th) * cc + np.cos(th) * rr
    disk = lambda m_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(m_ / res)) + 1,) * 2)
    new, log = lab.copy(), []
    for m, a, fenced in pk:
        ring = cv2.dilate(m.astype(np.uint8), disk(POCKET_RING)).astype(bool) & ~m
        cand = np.unique(lab0[ring & (lab0 > 0)])
        if not len(cand):
            continue
        near = cv2.dilate(m.astype(np.uint8), disk(POCKET_NEAR)).astype(bool)
        pu, pv = U[m], V[m]
        sc = {}
        for c in cand:
            k = near & (lab0 == c)
            u, v = U[k], V[k]
            b0 = (u.max() - u.min() + 1) * (v.max() - v.min() + 1)
            b1 = (max(u.max(), pu.max()) - min(u.min(), pu.min()) + 1) * (max(v.max(), pv.max()) - min(v.min(), pv.min()) + 1)
            sc[int(c)] = float(b1 - b0 - m.sum()) * res * res
        best = min(sc, key=sc.get)
        was = int(np.bincount(lab[m]).argmax())
        if best != was and (lab == was).sum() - (m & (lab == was)).sum() < 0.5 * (lab == was).sum():
            continue                       # never empty a room into its neighbour
        new[m] = best
        log.append(dict(cells=m, area=a, fenced=fenced, was=was, to=best, scores=sc))
    return new, log


def transfer(src_run, src_lab, src_rooms, src_doors, run):
    """Rooms of src_run's map put on another grid in the same map frame (a merged build), keeping their ids:
    each free cell takes the room under it in the source map, or the nearest room's."""
    H, W = run.H, run.W
    rr, cc = np.mgrid[0:H, 0:W]
    x, y = run.xy(rr, cc)
    r0, c0 = src_run.cell(x, y)
    ok = src_run.inside(r0, c0)
    lab = np.zeros((H, W), int)
    lab[ok] = src_lab[r0[ok], c0[ok]]
    free = run.g > 250
    if (lab > 0).any():
        _, (ir, ic) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
        lab = np.where(free, lab[ir, ic], 0)
    hall = {r["id"]: r["hall"] for r in src_rooms}
    rooms = []
    for l in sorted(hall):
        m = (lab == l).astype(np.uint8)
        if not m.any():
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), (w_, h_), _ = cv2.minAreaRect(np.vstack(cnts))
        ys, xs = np.nonzero(m)
        rooms.append(dict(id=int(l), area=float(m.sum() * run.res ** 2), hall=hall[l], r=float(ys.mean()), c=float(xs.mean()),
                          long=float(max(w_, h_) * run.res), short=float(min(w_, h_) * run.res)))
    doors = []
    for d in src_doors:
        pts = []
        for r_, c_ in (d["p"], d["q"]):
            xx, yy = src_run.xy(r_, c_)
            a, b = run.cell(xx, yy)
            pts.append([int(a), int(b)])
        doors.append(dict(d, p=pts[0], q=pts[1]))
    return lab, rooms, doors


def split(g, res, sem, pockets=None):
    """-> lab (H, W) int: room id per free cell (0 = none), rooms [dict], doorways [dict].
    pockets: run step 4 (pockets_to_rooms); None = env ROOMS_POCKETS=1 (off by default)."""
    H, W = g.shape
    free, occ = g > 250, g < 50
    sk = thin(occ)
    nb = sum(np.roll(np.roll(sk, dr, 0), dc, 1) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0))
    ends = np.argwhere(sk & (nb == 1))
    furn = furniture_mask(sem, H, W)
    k9 = np.ones((9, 9), np.float32)
    n_occ = cv2.filter2D(occ.astype(np.float32), -1, k9, borderType=cv2.BORDER_CONSTANT)
    n_fur = cv2.filter2D((occ & furn).astype(np.float32), -1, k9, borderType=cv2.BORDER_CONSTANT)
    furn_near = n_fur > 0.5 * np.maximum(n_occ, 1)
    lines, closures = [], []
    othick = cv2.distanceTransform(occ.astype(np.uint8), cv2.DIST_L2, 5)
    othick_max = cv2.dilate(othick, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    for r, c in ends:
        if furn_near[r, c] or othick_max[r, c] > BLOB_HALF / res:
            continue
        path = [(r, c)]
        cur = (r, c)
        for _ in range(WALK):
            nxt = [(cur[0] + dr, cur[1] + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)
                   and 0 <= cur[0] + dr < H and 0 <= cur[1] + dc < W and sk[cur[0] + dr, cur[1] + dc]
                   and (cur[0] + dr, cur[1] + dc) not in path]
            if not nxt:
                break
            cur = nxt[0]
            path.append(cur)
        if len(path) < 6:
            continue
        d = np.array([r - path[-1][0], c - path[-1][1]], float)
        d /= np.linalg.norm(d) + 1e-9
        best = narrow = None
        for ang in FAN:
            a_ = np.radians(ang)
            dd = np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]) @ d
            seen_free = n_ = 0
            left_wall, start = False, None
            for k in np.arange(1.0, DOOR_MAX / res + 4, 0.5):
                rr, cc = int(round(r + dd[0] * k)), int(round(c + dd[1] * k))
                if not (0 <= rr < H and 0 <= cc < W):
                    break
                if not left_wall:
                    if not occ[rr, cc]:
                        left_wall, start = True, k
                    elif k > 6:
                        break
                    continue
                if occ[rr, cc]:
                    gap = (k - start) * res
                    if DOOR_MIN <= gap <= DOOR_MAX and not furn_near[rr, cc] and n_ and seen_free / n_ >= 0.6:
                        if best is None or gap < best[0]:
                            best = (gap, rr, cc)
                    elif gap < DOOR_MIN and (narrow is None or gap < narrow[0]):
                        narrow = (gap, rr, cc)
                    break
                n_ += 1
                seen_free += free[rr, cc]
        if best:
            lines.append(((r, c), (best[1], best[2]), best[0]))
        if narrow and (best is None or narrow[0] < best[0]):
            closures.append(((r, c), (narrow[1], narrow[2]), narrow[0]))
    uniq = []
    for p, q, w in sorted(lines, key=lambda l: l[2]):
        if any(np.hypot(*(np.array(p) - np.array(q2))) < 6 and np.hypot(*(np.array(q) - np.array(p2))) < 6 or
               np.hypot(*(np.array(p) - np.array(p2))) < 6 and np.hypot(*(np.array(q) - np.array(q2))) < 6
               for p2, q2, _ in uniq):
            continue
        uniq.append((p, q, w))
    uniq = _room_separating(uniq, closures, free, res)
    barrier = np.zeros((H, W), np.uint8)
    for p, q, _ in uniq + closures:
        cv2.line(barrier, (p[1], p[0]), (q[1], q[0]), 1, 3)
    # hallway by shape
    open0 = free & (barrier == 0)
    dist = cv2.distanceTransform(open0.astype(np.uint8), cv2.DIST_L2, 5) * res
    fsk = thin(open0)
    cand = fsk & (dist >= HALL_HALF[0]) & (dist <= HALL_HALF[1])
    both = np.zeros((H, W), bool)
    wallish = occ | (barrier > 0)
    _, (orr, occ_c) = ndimage.distance_transform_edt(open0, return_indices=True)
    for r, c in np.argwhere(cand):
        nr_, nc_ = orr[r, c], occ_c[r, c]
        if not wallish[nr_, nc_] or (occ[nr_, nc_] and furn_near[nr_, nc_]):
            continue
        v = np.array([nr_ - r, nc_ - c], float)
        v /= np.linalg.norm(v) + 1e-9
        found = None
        for ang in (0, -10, 10):
            a_ = np.radians(ang)
            dd = np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]) @ (-v)
            for k in np.arange(1, (1.35 * dist[r, c] + 0.05) / res, 0.5):
                rr, cc = int(round(r + dd[0] * k)), int(round(c + dd[1] * k))
                if not (0 <= rr < H and 0 <= cc < W) or not open0[rr, cc]:
                    if 0 <= rr < H and 0 <= cc < W and wallish[rr, cc]:
                        found = (rr, cc)
                    break
            if found:
                break
        if found is None or (occ[found] and furn_near[found]):
            continue
        both[r, c] = True
    rad = int(round(HALL_BRIDGE / 2 / res))
    near_ok = cv2.dilate(both.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0
    cand = fsk & (dist >= HALL_HALF[0]) & (dist <= HALL_HALF[1] + 0.15) & near_ok
    cl, nc = ndimage.label(cand, structure=np.ones((3, 3)))
    stretches = []
    for i in range(1, nc + 1):
        m = cl == i
        length = m.sum() * res * 1.1
        if length < HALL_LEN or dist[m].std() > HALL_STD:
            continue
        hm = _sweep(m, H, W, (wallish, open0, dist, res)) & open0
        rest, nr = ndimage.label(open0 & ~hm)
        sz = ndimage.sum(np.ones_like(rest), rest, index=np.arange(1, nr + 1)) * res * res
        ring = cv2.dilate(hm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        touching = {l for l in np.unique(rest[ring & (rest > 0)]) if sz[l - 1] >= MIN_ROOM_M2}
        stretches.append(dict(hall=hm, length=length, rooms=len(touching)))
    hub = max(stretches, key=lambda st: (st["rooms"], st["length"])) if stretches else None
    hall = hub["hall"] if hub else np.zeros((H, W), bool)
    cut = free & (barrier == 0) & ~hall
    lab, n = ndimage.label(cut)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * res * res
    keep = np.zeros(n + 1, int)
    for k_, l in enumerate([i + 1 for i in range(n) if sizes[i] >= MIN_ROOM_M2]):
        keep[l] = k_ + 1
    lab = keep[lab]
    hl, nh = ndimage.label(hall)
    hall_ids = []
    for i in range(1, nh + 1):
        if (hl == i).sum() * res * res >= 1.0:
            lab[hl == i] = lab.max() + 1
            hall_ids.append(lab.max())
    if lab.max() == 0:
        return np.zeros((H, W), int), [], []
    _, (ir, ic) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    lab = np.where(free, lab[ir, ic], 0)
    while True:
        ids = [l for l in np.unique(lab) if l and l not in hall_ids]
        small = [l for l in ids if (lab == l).sum() * res * res < SMALL_ROOM_M2]
        if not small:
            break
        l = min(small, key=lambda x: (lab == x).sum())
        ring = cv2.dilate((lab == l).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        nb_, cnt = np.unique(lab[ring & (lab != l) & (lab > 0)], return_counts=True)
        if not len(nb_):
            break
        lab[lab == l] = max((c_ * (0.5 if n_ in hall_ids else 1.0), n_) for n_, c_ in zip(nb_, cnt))[1]
    ids = [l for l in np.unique(lab) if l]
    order = [l for l in ids if l not in hall_ids] + [l for l in ids if l in hall_ids]
    remap = np.zeros(lab.max() + 1, int)
    for k_, l in enumerate(order):
        remap[l] = k_ + 1
    lab = remap[lab]
    hall_ids = [int(remap[l]) for l in hall_ids if l in ids]
    if POCKETS if pockets is None else pockets:
        lab, _ = pockets_to_rooms(lab, g, res)
    doors = []
    for p, q, w in uniq:
        mid = (np.array(p) + np.array(q)) / 2
        v = np.array(q, float) - np.array(p, float)
        nrm = np.array([-v[1], v[0]]) / (np.linalg.norm(v) + 1e-9)
        sides = []
        for s_ in (-1, 1):
            rr, cc = (mid + nrm * s_ * 6).astype(int)
            sides.append(int(lab[rr, cc]) if 0 <= rr < H and 0 <= cc < W else 0)
        if sides[0] and sides[1] and sides[0] != sides[1]:
            doors.append(dict(a=min(sides), b=max(sides), width=float(w), p=[int(p[0]), int(p[1])], q=[int(q[0]), int(q[1])]))
    rooms = []
    for l in range(1, lab.max() + 1):
        m = (lab == l).astype(np.uint8)
        if not m.any():
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), (w_, h_), _ = cv2.minAreaRect(np.vstack(cnts))
        rr, cc = np.nonzero(m)
        rooms.append(dict(id=int(l), area=float(m.sum() * res * res), hall=l in hall_ids, r=float(rr.mean()), c=float(cc.mean()),
                          long=float(max(w_, h_) * res), short=float(min(w_, h_) * res)))
    return lab, rooms, doors
