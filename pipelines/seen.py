"""Where each patch of floor was seen from.

Every ray of every scan (sensor origin -> scan point, the exact scans the grid was built from: scans_final.bin,
written by the dev exporter with WC_DUMP_SCANS=1) is walked through the grid.  For each free cell we count the
scans whose rays crossed it, by where the chair was (0.25 m blocks), so the counts can be read per room for any
room split, including one edited later.

Use: floor the chair can't get onto (narrower than the chair, or a sealed pocket with no open-floor path to
where the chair drove) belongs to the room it was seen from.  A narrow strip beside a room is seen at close
range almost only from the room it opens into.  Open floor is NOT moved: doorways and open-plan rooms are seen
from both sides, so "seen from" there says little about "belongs to".  No ground truth is read here.

Tested 2026-11-19 on the six evaluation maps (one apartment), against the user's room outlines:
- KP_04, KP_02, KP_01, R03_03: bathroom IoU +5 to +13 points, almost nothing moved wrongly.
- BK_01, R03_02: worse (0.5-0.7 m2 moved into the wrong room).
- Mean over the six: 0.845 -> 0.853.
In those two recordings the strip's open end faces the hallway and the chair hardly looked into it from inside
the bathroom.  Naming the chair's rooms correctly doesn't fix it, and neither does normalising by time spent
in each room: the evidence follows how the recording was driven.  So it is not used by default anywhere."""
import os

import cv2
import numpy as np
from scipy import ndimage

from . import settings as S
from .merge import read_scans, scan_arrays

BIN_M = 0.25          # chair positions are grouped in blocks of this size
SHARE = 0.80          # a patch moves only if one room saw it in at least this share of the scans
MIN_SCANS = 5         # ... and at least this many scans saw it


def scans_path(run):
    return f"{run.dir}/scans_final.bin"


def build(run, path=None, scan_step=1, point_step=2):
    """-> dict(cell, bin, n, k, nbc): n = scans from chair block `bin` whose rays crossed grid cell `cell`."""
    path = path or scans_path(run)
    if not os.path.exists(path):
        return None
    res, H, W = run.res, run.H, run.W
    k = max(1, int(round(BIN_M / res)))
    nbr, nbc = (H + k - 1) // k, (W + k - 1) // k
    NB = nbr * nbc
    raw, recs = read_scans(path)
    keys = []
    for rc in recs[::scan_step]:
        (nid, stamp, px, py, pyaw, ox, oy, n), xyz, _ = scan_arrays(raw, rc)
        if n == 0:
            continue
        pr, pc = run.cell(px, py)
        if not run.inside(pr, pc):
            continue
        b = (int(pr) // k) * nbc + int(pc) // k
        P = xyz[::point_step, :2].astype(np.float64)
        O = np.array([ox, oy], float)
        L = np.linalg.norm(P - O, axis=1)
        steps = int(np.ceil(L.max() / (0.5 * res)))
        t = np.arange(steps)[:, None] * (0.5 * res) / np.maximum(L[None, :], 1e-6)
        ok = t < 1.0
        qr, qc = run.cell(O[0] + t * (P[:, 0] - O[0])[None, :], O[1] + t * (P[:, 1] - O[1])[None, :])
        ok &= run.inside(qr, qc)
        cells = np.unique((qr * W + qc)[ok])
        keys.append(cells.astype(np.int64) * NB + b)
    if not keys:
        return None
    u, cnt = np.unique(np.concatenate(keys), return_counts=True)
    return dict(cell=u // NB, bin=u % NB, n=cnt, k=k, nbc=nbc)


def save(seen, path):
    np.savez_compressed(path, **seen)


def load(path):
    if not os.path.exists(path):
        return None
    z = np.load(path)
    return {f: (z[f] if z[f].ndim else int(z[f])) for f in z.files}


def by_room(seen, lab):
    """(H, W, n_rooms + 1) scans that saw each cell, by the room (of `lab`) the chair was in."""
    H, W = lab.shape
    NR = int(lab.max()) + 1
    k, nbc = seen["k"], seen["nbc"]
    _, (ir, ic) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    bins = np.unique(seen["bin"])
    br = np.minimum((bins // nbc) * k + k // 2, H - 1)
    bc = np.minimum((bins % nbc) * k + k // 2, W - 1)
    room_of = np.zeros(int(bins.max()) + 1, np.int64)
    room_of[bins] = lab[ir[br, bc], ic[br, bc]]
    rooms = room_of[seen["bin"]]
    return np.bincount(seen["cell"] * NR + rooms, weights=seen["n"], minlength=H * W * NR).reshape(H, W, NR)


def hard_floor(run):
    """free floor the chair can't get onto: narrower than the chair, or not joined by open floor to where it drove."""
    free = run.g > 250
    D = int(round(S.CHAIR_WIDTH / run.res)) | 1
    opened = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (D, D))) > 0
    comp, _ = ndimage.label(free)
    pr, pc = run.cell(run.x, run.y)
    k = run.inside(pr, pc)
    drove = np.unique(comp[pr[k], pc[k]])
    sealed = free & ~np.isin(comp, drove[drove > 0])
    return (free & ~opened) | sealed


def reassign(run, lab, seen, share=SHARE, min_scans=MIN_SCANS):
    """lab with hard-to-reach floor moved to the room it was seen from; -> (new lab, cells moved)."""
    cnt = by_room(seen, lab)
    tot = cnt.sum(2)
    top = np.argmax(cnt, 2)
    sh = cnt.max(2) / np.maximum(tot, 1)
    mv = hard_floor(run) & (tot >= min_scans) & (sh >= share) & (top > 0) & (top != lab)
    new = lab.copy()
    new[mv] = top[mv]
    return new, mv
