"""Per room: how often each wall facing the room was seen from inside it, and how the chair was driven there.
Ported from the prototype room_split.passes (2026-11-17); no ground truth.  With several sessions (a recording
and the re-recordings merged into it), visits from all of them count: sightings from different recordings are
always separate visits."""
import cv2
import numpy as np
from scipy import ndimage

from . import settings as S


def analyse(sessions, run, lab, rooms):
    """sessions: maps.Session list, all in the frame of `run` (the grid checked)."""
    H, W, res = run.H, run.W, run.res
    occ = run.g < 50
    _, (ir, ic) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    near_lab = lab[ir, ic]                          # room of any cell = room of the nearest room floor
    k = max(1, int(round(S.WALL_CELL / res)))
    KW = W // k + 1
    occ_near = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sight, closest = {}, {}
    for si, ses in enumerate(sessions):
        for nid in ses.ids:
            if nid in ses.stale:
                continue
            p = ses.rec.scan(nid)
            if p is None or not len(p):
                continue
            rg = np.hypot(p[:, 0] - S.SCAN_DX, p[:, 1] - S.SCAN_DY)
            m = (p[:, 2] >= S.SCAN_ZLO) & (p[:, 2] <= S.SCAN_ZHI) & (rg >= 0.3) & (rg <= 3.0)
            if not m.any():
                continue
            w = ses.to_world(nid, p[m])
            rr, cc = run.cell(w[:, 0], w[:, 1])
            ok = run.inside(rr, cc)
            rr, cc, rgm = rr[ok], cc[ok], rg[m][ok]
            on = occ_near[rr, cc]
            if not on.any():
                continue
            t, x, y, _ = ses.pose[nid]
            orr, occ_ = run.cell(x, y)
            if not run.inside(orr, occ_):
                continue
            room = int(near_lab[orr, occ_])
            if room == 0:
                continue
            key = (rr[on] // k) * KW + cc[on] // k
            cells, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
            rmin = np.full(len(cells), np.inf)
            np.minimum.at(rmin, inv, rgm[on])
            for c_, n_, r_ in zip(cells, cnt, rmin):
                if n_ >= 3:
                    sight.setdefault((int(c_), room), []).append((si, t))
                    closest[(int(c_), room)] = min(closest.get((int(c_), room), np.inf), float(r_))
    visits, by_session = {}, {}
    for key, st in sight.items():
        n = 0
        for si in {s for s, _ in st}:
            ts = np.sort([t for s, t in st if s == si])
            n += 1 + int((np.diff(ts) > S.VISIT_GAP_S).sum())
        visits[key] = n
        by_session[key] = {s for s, _ in st}
    # the wall surface facing each room: occupied cells within 15 cm of that room's floor
    dfree = ndimage.distance_transform_edt(lab == 0) * res
    face = np.where(occ & (dfree <= 0.15), lab[ir, ic], 0)
    vimg = np.full((H, W), -1, np.int16)
    far = np.zeros((H, W), bool)
    src = np.zeros((H, W), np.uint8)                # bit i set: seen from inside the room in session i (i < 8)
    rr, cc = np.nonzero(face)
    keys = (rr // k) * KW + cc // k
    for r, c, kk in zip(rr, cc, keys):
        key = (int(kk), int(face[r, c]))
        vimg[r, c] = visits.get(key, 0)
        far[r, c] = closest.get(key, np.inf) > S.WALL_FAR
        for si in by_session.get(key, ()):
            if si < 8:
                src[r, c] |= 1 << si
    # driving per room, from each session's poses (speed / turn rate from its wheel odometry)
    T, DT, SP, TR, RM = [], [], [], [], []
    for ses in sessions:
        t = ses.t
        DT.append(np.minimum(np.r_[np.diff(t), 0.0], 1.0))
        SP.append(ses.rec.speed(t))
        TR.append(ses.rec.turn_rate(t))
        r_, c_ = run.cell(ses.x, ses.y)
        okp = run.inside(r_, c_)
        pr = np.zeros(len(t), int)
        pr[okp] = near_lab[r_[okp], c_[okp]]
        RM.append(pr)
    dt, sp, tr, proom = (np.concatenate(a) if a else np.zeros(0) for a in (DT, SP, TR, RM))
    out = {}
    for rm in rooms:
        rid = rm["id"]
        sel = face == rid
        v = vimg[sel]
        n = max(1, len(v))
        seen2 = float((v >= S.MIN_VISITS).sum() / n)
        inroom = proom == rid
        moving = inroom & (sp > 0.03)
        tm = float(dt[moving].sum())
        fast = float(dt[inroom & (sp > S.FAST)].sum())
        twd = float(dt[inroom & (sp > S.TURN_WHILE_DRIVING[0]) & (tr > S.TURN_WHILE_DRIVING[1])].sum())
        seen_walls = sel & (vimg > 0)
        out[rid] = dict(
            wall_cells=int(len(v)),
            visits0=float((v == 0).sum() / n), visits1=float((v == 1).sum() / n),
            visits2=float((v == 2).sum() / n), visits3=float((v >= 3).sum() / n),
            seen_twice=seen2, needs_pass=seen2 < S.ROOM_OK_SHARE,
            time_s=float(dt[inroom].sum()), moving_s=tm,
            fast_share=fast / tm if tm > 0 else 0.0,
            turn_while_driving_share=twd / tm if tm > 0 else 0.0,
            far_share=float(far[seen_walls].sum() / max(1, seen_walls.sum())),
            median_speed=float(np.median(sp[moving])) if moving.any() else 0.0,
            seen_by_session=[float(((src[sel] >> si) & 1).sum() / n) for si in range(min(8, len(sessions)))],
        )
    return dict(rooms=out, vimg=vimg, far=far, face=face, near_lab=near_lab, src=src)
