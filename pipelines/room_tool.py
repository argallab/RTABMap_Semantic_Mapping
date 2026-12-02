"""Room-splitting tool for an agent (an LLM working through a command line).

The automatic split (pipelines.rooms.split) is the starting point.  The agent looks at pictures, reads room
facts and edits the split with straight cuts and merges.  The geometry is done here (cuts snap to the home's
wall directions and run on to the nearest wall); the agent only decides.  Nothing here reads ground truth or
hand-drawn room outlines.

All coordinates are metres in the PICTURE frame: the map turned so its walls run straight across and down,
x to the right, y DOWN, origin at the picture's top-left corner (the numbers on the picture margins).

Usage (container, from /app):  python3 -m pipelines.room_tool MAP COMMAND [args]      (MAP = e.g. KP_02)
  init RUN               start over from the automatic split of exporter run RUN (e.g. KP_02_dev_70)
  show [x0 y0 x1 y1]     write a picture of the whole map, or of a window, and print its path
  stats                  per room: area, extent, neighbours with opening widths, objects the cameras saw
  cut x1 y1 x2 y2        split along a straight line (snapped to the wall directions within 10 deg, each end
                         carried on to the nearest wall or unseen area, up to 0.5 m)
  merge A B [C ...]      join rooms B, C ... into A
  name A TEXT            name room A
  seen x0 y0 x1 y1       which rooms the floor in a window was seen from (where the chair was when its cameras'
                         rays crossed that floor)
  check                  rule check: tiny rooms, rooms in several pieces, open floor in no room, unnamed rooms
                         (env ROOM_TOOL_SEEN_FLAGS=1 adds: floor the chair can't get onto that was mostly seen
                         from another room; right on 4 of 6 test maps, wrong on 2)
  undo                   step back one edit
  save                   write the result (final.npz, rooms.json, rooms.png)
Files: output/room_agent/MAP/ (hist/ = one state per edit, views/ = pictures)."""
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np
from scipy import ndimage

from . import rooms as R
from . import seen as SN
from . import settings as S
from .maps import Recording, Run

sys.path.insert(0, "/app/semantic")
import label_scans as L  # noqa: E402

ROOT = f"{S.OUTPUT}/room_agent"
HOST = os.environ.get("HOST_ROOT")            # the repo on the host: printed paths are opened there
SNAP_DEG, EXTEND_M = 10.0, 0.5
MIN_PIECE_M2, SMALL_ROOM_M2 = 0.25, 1.5
OBJ_REACH_M = 0.75                            # objects count for the room whose floor is nearest, up to this far
MARGIN_M = 0.3
FULL_PX, FULL_PPM, ZOOM_PPM = 1400, 80, 250   # picture size limit, pixels per metre (whole map, window)
SEGFORMER_CFG = "/app/models/segformer-b5-ade-640/config.json"
FONT = cv2.FONT_HERSHEY_SIMPLEX
WALL, FURN, UNSEEN, BOUND = (25, 25, 25), (40, 40, 170), (200, 200, 200), (190, 80, 0)


def _palette(n=48):
    out = []
    for k in range(n):
        hsv = np.uint8([[[int(((k * 0.618034) % 1.0) * 180), 85, 248]]])
        out.append(tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]))
    return out


PAL = _palette()


def _host(p):
    return p.replace("/app/", HOST.rstrip("/") + "/", 1) if HOST and p.startswith("/app/") else p


def _rot(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


class State:
    def __init__(self, stem):
        self.stem, self.dir = stem, f"{ROOT}/{stem}"
        if not os.path.exists(f"{self.dir}/meta.json"):
            sys.exit(f"map {stem} is not set up (run: init RUN)")
        m = json.load(open(f"{self.dir}/meta.json"))
        self.run = Run(stem, m["run"])
        self.res = self.run.res
        self.phi, self.off, self.size = m["phi"], np.array(m["off"]), np.array(m["size"])
        self.free = self.run.g > 250
        self.occ = self.run.g < 50
        self.hist = sorted(glob.glob(f"{self.dir}/hist/*.npz"))
        z = np.load(self.hist[-1])
        self.lab = z["lab"].astype(np.int32)
        self.names = json.loads(str(z["names"]))

    def push(self, note):
        os.makedirs(f"{self.dir}/hist", exist_ok=True)
        p = f"{self.dir}/hist/{len(self.hist) + 1:04d}.npz"
        np.savez_compressed(p, lab=self.lab, names=json.dumps(self.names), note=note)
        self.hist.append(p)

    # grid cells <-> picture metres
    def to_pic(self, r, c):
        P = _rot(self.phi) @ np.vstack([(np.asarray(c, float) + 0.5) * self.res, (np.asarray(r, float) + 0.5) * self.res])
        return (P - self.off[:, None]).T

    def to_cell(self, X, Y):
        v = _rot(self.phi).T @ (np.vstack([np.atleast_1d(X), np.atleast_1d(Y)]) + self.off[:, None])
        return v[1] / self.res - 0.5, v[0] / self.res - 0.5

    def ids(self):
        return [int(l) for l in np.unique(self.lab) if l > 0]

    def label_point(self, l, win=None):
        m = (self.lab == l).astype(np.uint8)
        if win is not None:                    # only the part of the room inside the window
            rr, cc = np.nonzero(m)
            P = self.to_pic(rr, cc)
            out = ~((P[:, 0] >= win[0] + 0.2) & (P[:, 0] <= win[2] - 0.2) & (P[:, 1] >= win[1] + 0.2) & (P[:, 1] <= win[3] - 0.2))
            m[rr[out], cc[out]] = 0
            if not m.any():
                return None
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        r, c = np.unravel_index(np.argmax(dt), dt.shape)
        return self.to_pic(r, c)[0]

    def title(self, l):
        n = self.names.get(str(l))
        return f'room {l}' + (f' "{n}"' if n else "")


def _frame(g, res):
    occ = (g < 50).astype(np.float32)
    b = cv2.GaussianBlur(occ, (0, 0), 1.0)
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    th = float(np.angle((np.hypot(gx, gy) * np.exp(4j * np.arctan2(gy, gx))).sum()) / 4)
    phi = -th
    rr, cc = np.nonzero((g > 250) | (g < 50))
    P = _rot(phi) @ np.vstack([(cc + 0.5) * res, (rr + 0.5) * res])
    lo, hi = P.min(1) - MARGIN_M, P.max(1) + MARGIN_M
    return phi, lo, hi - lo


def _objects(run, stem, d):
    """camera-recognised objects (ADE20K classes, not walls/floor/doors...) per grid cell, from the semantic step."""
    zpath = f"{S.OUTPUT}/{stem}/semantic/labels_ade.npz"
    dbs = glob.glob(f"{S.DATABASES}/*/mapping/*/{stem}.db")
    if not os.path.exists(zpath) or not dbs or not os.path.exists(SEGFORMER_CFG):
        np.savez_compressed(f"{d}/objects.npz", cell=np.zeros(0, int), cls=np.zeros(0, int), n=np.zeros(0, int), names="{}")
        return 0
    names = {int(k): v.strip() for k, v in json.load(open(SEGFORMER_CFG))["id2label"].items()}
    skipnames = {n for v in L.ADE_GROUP.values() for n in v} | {"floor", "wall", "ceiling"}
    skip = np.ones(256, bool)
    for k, n in names.items():
        skip[k] = n in skipnames
    z = np.load(zpath)
    rec = Recording(os.path.relpath(dbs[0], S.DATABASES))
    cells, cls = [], []
    for nid in z["ids"]:
        nid = int(nid)
        if nid not in run.pose or nid in run.stale:
            continue
        lab = z[f"n{nid}"]
        k = (lab != 255) & ~skip[lab]
        if not k.any():
            continue
        p = rec.db.scan(nid)
        if p is None or len(p) != len(lab):
            continue
        k &= np.isfinite(p).all(1)
        q = p[k]
        xy = run.to_world(nid, np.c_[q[:, 0] + S.SCAN_DX, q[:, 1] + S.SCAN_DY])
        r, c = run.cell(xy[:, 0], xy[:, 1])
        ok = run.inside(r, c)
        cells.append(r[ok].astype(np.int64) * run.W + c[ok])
        cls.append(lab[k][ok].astype(np.int64))
    if not cells:
        np.savez_compressed(f"{d}/objects.npz", cell=np.zeros(0, int), cls=np.zeros(0, int), n=np.zeros(0, int), names="{}")
        return 0
    key = np.concatenate(cells) * 256 + np.concatenate(cls)
    u, n = np.unique(key, return_counts=True)
    np.savez_compressed(f"{d}/objects.npz", cell=u // 256, cls=u % 256, n=n, names=json.dumps(names))
    return int(n.sum())


# ------------------------------------------------------------------------------------------------ commands
def init(stem, run_name):
    d = f"{ROOT}/{stem}"
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(f"{d}/hist")
    os.makedirs(f"{d}/views")
    run = Run(stem, run_name)
    free = run.g > 250
    lab, _, _ = R.split(run.g, run.res, run.sem)
    lab = np.where(free, lab, 0).astype(np.int32)
    phi, off, size = _frame(run.g, run.res)
    json.dump(dict(stem=stem, run=run_name, phi=phi, off=off.tolist(), size=size.tolist()), open(f"{d}/meta.json", "w"), indent=1)
    n_obj = _objects(run, stem, d)
    seen = SN.build(run)                      # needs the run's scans (exporter WC_DUMP_SCANS=1)
    if seen is not None:
        SN.save(seen, f"{d}/seen.npz")
    np.savez_compressed(f"{d}/hist/0001.npz", lab=lab, names="{}", note="automatic split")
    st = State(stem)
    print(f"Map {stem} set up from the automatic split: {len(st.ids())} rooms; picture {size[0]:.1f} x {size[1]:.1f} m"
          f" (turned {np.degrees(phi):+.1f} deg so walls run straight); {n_obj} object points; "
          + ("seen-from counts ready." if seen is not None else "no saved scans, so no seen-from counts."))


def show(st, win=None):
    g, res, lab = st.run.g, st.res, st.lab
    H, W = g.shape
    furn = R.furniture_mask(st.run.sem, H, W) & st.occ
    img = np.full((H, W, 3), UNSEEN, np.uint8)
    img[st.free] = (255, 255, 255)
    for l in st.ids():
        img[lab == l] = PAL[l % len(PAL)]
    bnd = np.zeros((H, W), bool)
    d = (lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] > 0) & (lab[:, :-1] > 0)
    bnd[:, 1:] |= d
    d = (lab[1:, :] != lab[:-1, :]) & (lab[1:, :] > 0) & (lab[:-1, :] > 0)
    bnd[1:, :] |= d
    img[bnd] = BOUND
    img[st.occ] = WALL
    img[furn] = FURN
    if win is None:
        x0, y0, x1, y1 = 0.0, 0.0, float(st.size[0]), float(st.size[1])
        ppm = min(FULL_PPM, FULL_PX / max(x1 - x0, y1 - y0))
    else:
        x0, y0, x1, y1 = (float(v) for v in win)
        if x1 < x0: x0, x1 = x1, x0
        if y1 < y0: y0, y1 = y1, y0
        if x1 - x0 < 0.5 or y1 - y0 < 0.5:
            sys.exit("window too small (at least 0.5 m each way)")
        ppm = min(ZOOM_PPM, FULL_PX / max(x1 - x0, y1 - y0))
    Rm = _rot(st.phi)
    A = np.zeros((2, 3))
    A[:, :2] = ppm * res * Rm
    A[:, 2] = ppm * (Rm @ np.array([0.5 * res, 0.5 * res]) - st.off - np.array([x0, y0]))
    w, h = int(np.ceil((x1 - x0) * ppm)), int(np.ceil((y1 - y0) * ppm))
    pic = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_NEAREST, borderValue=UNSEEN)
    step = 0.5
    for k in range(int(np.floor(x0 / step)), int(np.ceil(x1 / step)) + 1):
        x = int(round((k * step - x0) * ppm))
        if 0 <= x < w:
            cv2.line(pic, (x, 0), (x, h - 1), (120, 120, 120) if k % 2 == 0 else (170, 170, 170), 1)
    for k in range(int(np.floor(y0 / step)), int(np.ceil(y1 / step)) + 1):
        y = int(round((k * step - y0) * ppm))
        if 0 <= y < h:
            cv2.line(pic, (0, y), (w - 1, y), (120, 120, 120) if k % 2 == 0 else (170, 170, 170), 1)
    big = 0.9 if win is None else 1.1
    for l in st.ids():
        lp = st.label_point(l, None if win is None else (x0, y0, x1, y1))
        if lp is None:
            continue
        X, Y = lp
        px, py = (X - x0) * ppm, (Y - y0) * ppm
        if not (0 <= px < w and 0 <= py < h):
            continue
        _text(pic, str(l), px, py, big, 2)
        n = st.names.get(str(l))
        if n:
            _text(pic, n, px, py + 26 * big, 0.55 * big / 0.9, 1)
    ML, MT, MB = 48, 30, 80
    canvas = np.full((h + MT + MB, max(w + ML + 12, 760), 3), 255, np.uint8)
    canvas[MT:MT + h, ML:ML + w] = pic
    lab_step = 0.5 if ppm >= 150 else 1.0
    for k in range(int(np.ceil(x0 / lab_step)), int(np.floor(x1 / lab_step)) + 1):
        v = k * lab_step
        s = f"{v:g}"
        (tw, _), _ = cv2.getTextSize(s, FONT, 0.5, 1)
        cv2.putText(canvas, s, (ML + int((v - x0) * ppm) - tw // 2, MT - 9), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for k in range(int(np.ceil(y0 / lab_step)), int(np.floor(y1 / lab_step)) + 1):
        v = k * lab_step
        s = f"{v:g}"
        (tw, _), _ = cv2.getTextSize(s, FONT, 0.5, 1)
        cv2.putText(canvas, s, (ML - tw - 6, MT + int((v - y0) * ppm) + 5), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "metres: x ->, y down", (ML, MT + h + 18), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    for j, s in enumerate(["colour = open floor, one colour per room (number = room)   blue line = room boundary",
                           "black = wall/obstacle   dark red = furniture   grey = not seen",
                           "grid: dark every 1 m, light every 0.5 m"]):
        cv2.putText(canvas, s, (ML, MT + h + 38 + 15 * j), FONT, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    os.makedirs(f"{st.dir}/views", exist_ok=True)
    k = len(glob.glob(f"{st.dir}/views/view_*.png")) + 1
    p = f"{st.dir}/views/view_{k:03d}.png"
    cv2.imwrite(p, canvas)
    what = "whole map" if win is None else f"window x {x0:g}-{x1:g}, y {y0:g}-{y1:g}"
    print(f"{_host(p)}  ({what}, {ppm:.0f} px per metre)")
    return p


def _text(img, s, x, y, scale, thick):
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
    org = (int(x - tw / 2), int(y + th / 2))
    cv2.putText(img, s, org, FONT, scale, (255, 255, 255), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)


def stats(st):
    lab, res = st.lab, st.res
    H, W = lab.shape
    ids = st.ids()
    # boundaries between rooms: cells on either side of a 4-neighbour label change
    pr = {}
    for a_, b_, ra, ca in ((lab[:, :-1], lab[:, 1:], *np.mgrid[0:H, 0:W - 1]), (lab[:-1, :], lab[1:, :], *np.mgrid[0:H - 1, 0:W])):
        m = (a_ > 0) & (b_ > 0) & (a_ != b_)
        lo, hi = np.minimum(a_[m], b_[m]), np.maximum(a_[m], b_[m])
        for x, y, r, c in zip(lo, hi, ra[m], ca[m]):
            pr.setdefault((int(x), int(y)), []).append((r, c))
    pairs = {}
    for key, cells in pr.items():
        P = st.to_pic(*np.array(cells).T)
        q = P - P.mean(0)
        if len(P) > 1:
            _, _, vt = np.linalg.svd(q, full_matrices=False)
            t = q @ vt[0]
            length = float(t.max() - t.min() + res)
        else:
            length = res
        pairs[key] = (length, P.mean(0))
    # objects
    o = np.load(f"{st.dir}/objects.npz")
    onames = {int(k): v for k, v in json.loads(str(o["names"])).items()}
    obj = {}
    if len(o["n"]):
        dist, (ir, ic) = ndimage.distance_transform_edt(~st.free, return_indices=True)
        rr, cc = o["cell"] // W, o["cell"] % W
        room = np.where(dist[rr, cc] * res <= OBJ_REACH_M, lab[ir[rr, cc], ic[rr, cc]], 0)
        for l in ids:
            k = room == l
            if k.any():
                cnt = np.bincount(o["cls"][k], weights=o["n"][k], minlength=256)
                tot = cnt.sum()
                top = [(onames.get(i, str(i)), int(cnt[i])) for i in np.argsort(cnt)[::-1][:8] if cnt[i] >= max(30, 0.02 * tot)]
                obj[l] = top
    print(f"Map {st.stem}: {len(ids)} rooms.  Coordinates: picture metres (x right, y down).")
    for l in ids:
        m = lab == l
        area = m.sum() * res * res
        rr, cc = np.nonzero(m)
        P = st.to_pic(rr, cc)
        x0, y0 = P.min(0)
        x1, y1 = P.max(0)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), (w_, h_), _ = cv2.minAreaRect(np.vstack(cnts))
        n_parts = _pieces(m, res)
        X, Y = st.label_point(l)
        print(f"\n{st.title(l)}: {area:.1f} m2, about {max(w_, h_) * res:.1f} x {min(w_, h_) * res:.1f} m, "
              f"spans x {x0:.1f}-{x1:.1f}, y {y0:.1f}-{y1:.1f}; label at ({X:.1f}, {Y:.1f})"
              + (f"; IN {n_parts} SEPARATE PIECES" if n_parts > 1 else ""))
        nb = sorted(((k_[1] if k_[0] == l else k_[0]), v) for k_, v in pairs.items() if l in k_)
        if nb:
            print("  borders: " + "; ".join(f"room {b} over {v[0]:.1f} m (middle at ({v[1][0]:.1f}, {v[1][1]:.1f}))" for b, v in nb))
        else:
            print("  borders: no other room")
        if l in obj and obj[l]:
            print("  objects seen (camera points, most first): " + ", ".join(f"{n} {c}" for n, c in obj[l]))
        else:
            print("  objects seen: none recognised")


def _pieces(m, res, min_m2=0.5):
    """pieces of a room of at least min_m2 (specks of floor between furniture don't count)."""
    comp, n = ndimage.label(m)
    if n <= 1:
        return n
    areas = ndimage.sum(np.ones_like(comp), comp, index=np.arange(1, n + 1)) * res * res
    return int((areas >= min_m2).sum())


def cut(st, x1, y1, x2, y2):
    P1, P2 = np.array([x1, y1], float), np.array([x2, y2], float)
    d = P2 - P1
    Lm = float(np.linalg.norm(d))
    if Lm < 0.05:
        sys.exit("line too short")
    ang = np.arctan2(d[1], d[0])
    k = np.round(ang / (np.pi / 2))
    snapped = abs(ang - k * np.pi / 2) < np.radians(SNAP_DEG)
    if snapped:
        ang = k * np.pi / 2
        mid = (P1 + P2) / 2
        u = np.array([np.cos(ang), np.sin(ang)])
        P1, P2 = mid - u * Lm / 2, mid + u * Lm / 2
    u = np.array([np.cos(ang), np.sin(ang)])
    H, W = st.lab.shape

    def is_free(P):
        r, c = st.to_cell(P[0], P[1])
        r, c = int(round(r[0])), int(round(c[0]))
        return 0 <= r < H and 0 <= c < W and st.free[r, c]

    ends = []
    for which, sgn in ((0, -1.0), (1, 1.0)):
        P = (P1, P2)[which].copy()
        if not is_free(P):
            ends.append((P, "wall/unseen"))
            continue
        hit = None
        for s in np.arange(st.res / 2, EXTEND_M + 1e-9, st.res / 2):
            Q = P + sgn * u * s
            if not is_free(Q):
                hit = Q
                break
        ends.append((hit, "carried on to a wall") if hit is not None else (P, "OPEN FLOOR (no wall within 0.5 m)"))
    P1, P2 = ends[0][0], ends[1][0]
    r1, c1 = st.to_cell(P1[0], P1[1])
    r2, c2 = st.to_cell(P2[0], P2[1])
    line = np.zeros((H, W), np.uint8)
    cv2.line(line, (int(round(c1[0])), int(round(r1[0]))), (int(round(c2[0])), int(round(r2[0]))), 1, 1, lineType=8)
    line = line.astype(bool)
    touched = [int(l) for l in np.unique(st.lab[line]) if l > 0]
    head = (f"Line ({P1[0]:.2f}, {P1[1]:.2f}) to ({P2[0]:.2f}, {P2[1]:.2f})"
            + (" [snapped straight]" if snapped else f" [at {np.degrees(ang):.0f} deg, not snapped]")
            + f"; ends: {ends[0][1]} / {ends[1][1]}.")
    if not touched:
        print(head + " It crosses no room's floor: nothing changed.")
        return
    new = st.lab.copy()
    nxt = max(st.ids()) + 1
    report = []
    for a in touched:
        ma = st.lab == a
        comp, n = ndimage.label(ma & ~line)
        areas = ndimage.sum(np.ones_like(comp), comp, index=np.arange(1, n + 1)) * st.res ** 2
        big = [i + 1 for i in np.argsort(areas)[::-1] if areas[i] >= MIN_PIECE_M2]
        if len(big) < 2:
            report.append(f"{st.title(a)} stays one piece (the line leaves a way round)")
            continue
        new[ma] = 0
        ids_a = []
        for j, ci in enumerate(big):
            lid = a if j == 0 else nxt
            if j:
                nxt += 1
            new[comp == ci] = lid
            ids_a.append(lid)
        src = np.where(np.isin(new, ids_a), new, 0)
        _, (ir, ic) = ndimage.distance_transform_edt(src == 0, return_indices=True)
        fill = ma & (new == 0)
        new[fill] = src[ir[fill], ic[fill]]
        report.append(f"{st.title(a)} split into " + ", ".join(f"room {i} ({(new == i).sum() * st.res ** 2:.1f} m2)" for i in ids_a))
    if (new == st.lab).all():
        print(head + " Nothing split: " + "; ".join(report) + ". Nothing changed. Make sure both ends reach a wall.")
        return
    st.lab = new
    st.push(f"cut {x1} {y1} {x2} {y2}")
    print(head + " " + "; ".join(report) + ".")


def merge(st, a, others):
    ids = st.ids()
    for l in [a] + others:
        if l not in ids:
            sys.exit(f"no room {l}")
    for b in others:
        st.lab[st.lab == b] = a
        st.names.pop(str(b), None)
    st.push(f"merge {a} " + " ".join(map(str, others)))
    n_parts = _pieces(st.lab == a, st.res)
    print(f"Merged {', '.join(f'room {b}' for b in others)} into {st.title(a)}: {(st.lab == a).sum() * st.res ** 2:.1f} m2"
          + (f"; WARNING: room {a} is now in {n_parts} separate pieces" if n_parts > 1 else "") + ".")


def name(st, a, text):
    if a not in st.ids():
        sys.exit(f"no room {a}")
    st.names[str(a)] = text
    st.push(f"name {a} {text}")
    print(f"Room {a} named \"{text}\".")


def _window_cells(st, x0, y0, x1, y1):
    rr, cc = np.nonzero(st.free)
    P = st.to_pic(rr, cc)
    k = (P[:, 0] >= min(x0, x1)) & (P[:, 0] <= max(x0, x1)) & (P[:, 1] >= min(y0, y1)) & (P[:, 1] <= max(y0, y1))
    m = np.zeros(st.free.shape, bool)
    m[rr[k], cc[k]] = True
    return m


def seen_cmd(st, x0, y0, x1, y1):
    sn = SN.load(f"{st.dir}/seen.npz")
    if sn is None:
        print("No seen-from counts for this map (its scans were not saved).")
        return
    m = _window_cells(st, x0, y0, x1, y1)
    if not m.any():
        print("No open floor in that window.")
        return
    cnt = SN.by_room(sn, st.lab)[m].sum(0)
    hard = SN.hard_floor(st.run) & m
    now = ", ".join(f"{st.title(l)} {(m & (st.lab == l)).sum() * st.res ** 2:.2f} m2" for l in st.ids() if (m & (st.lab == l)).any())
    if cnt.sum() == 0:
        print(f"Open floor in the window: {m.sum() * st.res ** 2:.2f} m2 (now in: {now}); no ray of any scan crossed it.")
        return
    print(f"Open floor in the window: {m.sum() * st.res ** 2:.2f} m2, of which {hard.sum() * st.res ** 2:.2f} m2 the chair can't get onto "
          f"(narrower than the chair, or sealed off). Now in: {now}.\n"
          f"Seen from (where the chair was when its cameras' rays crossed this floor): "
          + ", ".join(f"{st.title(l)} {100 * cnt[l] / cnt.sum():.0f}%" for l in np.argsort(cnt)[::-1] if l > 0 and cnt[l] / cnt.sum() >= 0.01))


def _seen_flags(st):
    """pieces of floor the chair can't get onto that are in one room but were mostly seen from another."""
    sn = SN.load(f"{st.dir}/seen.npz")
    if sn is None:
        return []
    new, mv = SN.reassign(st.run, st.lab, sn)
    out = []
    comp, n = ndimage.label(mv, structure=np.ones((3, 3)))
    for i in range(1, n + 1):
        m = comp == i
        a = m.sum() * st.res ** 2
        if a < 0.1:
            continue
        rr, cc = np.nonzero(m)
        P = st.to_pic(rr, cc)
        frm = np.bincount(st.lab[m], minlength=st.lab.max() + 1)
        to = np.bincount(new[m], minlength=new.max() + 1)
        out.append(f"{a:.2f} m2 of floor the chair can't get onto, around x {P[:, 0].min():.1f}-{P[:, 0].max():.1f}, "
                   f"y {P[:, 1].min():.1f}-{P[:, 1].max():.1f}, is in {st.title(int(np.argmax(frm)))} but was seen mostly from "
                   f"{st.title(int(np.argmax(to)))}: it probably belongs there (narrow strips are seen almost only from the room they open into)")
    return out


def check(st, final=False):
    res = st.res
    issues = []
    for l in st.ids():
        m = st.lab == l
        a = m.sum() * res * res
        if a < SMALL_ROOM_M2:
            issues.append(f"{st.title(l)} is only {a:.1f} m2 (rooms under {SMALL_ROOM_M2} m2 are usually part of a neighbour)")
        n = _pieces(m, res)
        if n > 1:
            comp, k = ndimage.label(m)
            areas = sorted(ndimage.sum(np.ones_like(comp), comp, index=np.arange(1, k + 1)) * res * res, reverse=True)
            issues.append(f"{st.title(l)} is in {n} separate pieces ({', '.join(f'{x:.2f}' for x in areas[:n])} m2)")
        if not st.names.get(str(l)):
            issues.append(f"room {l} has no name")
    orphan = st.free & (st.lab == 0)
    if orphan.sum() * res * res > 0.05:
        issues.append(f"{orphan.sum() * res * res:.2f} m2 of open floor is in no room")
    if os.environ.get("ROOM_TOOL_SEEN_FLAGS") == "1":   # opt-in: right on 4 of 6 test maps, wrong on 2 (see seen.py)
        issues += _seen_flags(st)
    print("check: " + ("all fine" if not issues else f"{len(issues)} issue(s)\n  " + "\n  ".join(issues)))
    return issues


def undo(st):
    if len(st.hist) <= 1:
        print("Nothing to undo (this is the automatic split).")
        return
    note = str(np.load(st.hist[-1])["note"])
    os.remove(st.hist[-1])
    st2 = State(st.stem)
    print(f"Undid: {note}.  Now {len(st2.ids())} rooms.")


def _renumber(st):
    """rooms 1..n in reading order (top to bottom in 2 m bands, then left to right); edits leave gaps."""
    ids = st.ids()
    pts = {l: st.label_point(l) for l in ids}
    order = sorted(ids, key=lambda l: (int(pts[l][1] // 2.0), pts[l][0]))
    if order == list(range(1, len(order) + 1)):
        return
    remap = np.zeros(max(ids) + 1, np.int32)
    for k, l in enumerate(order):
        remap[l] = k + 1
    st.lab = remap[st.lab]
    st.names = {str(remap[int(l)]): n for l, n in st.names.items() if int(l) in ids}
    st.push("renumber " + ", ".join(f"{l}->{remap[l]}" for l in order))
    print("Rooms renumbered 1.." + str(len(order)) + ": " + ", ".join(f"{l} -> {remap[l]}" for l in order if remap[l] != l) + ".")


def save(st):
    _renumber(st)
    issues = check(st)
    np.savez_compressed(f"{st.dir}/final.npz", lab=st.lab, names=json.dumps(st.names), run=st.run.run)
    rooms = [dict(id=l, name=st.names.get(str(l), ""), area_m2=round(float((st.lab == l).sum() * st.res ** 2), 2)) for l in st.ids()]
    json.dump(dict(map=st.stem, run=st.run.run, rooms=rooms, open_issues=issues), open(f"{st.dir}/rooms.json", "w"), indent=1)
    p = show(st)
    shutil.copy(p, f"{st.dir}/rooms.png")
    print(f"Saved {len(rooms)} rooms: " + ", ".join(f"{r['id']} {r['name'] or '(no name)'} {r['area_m2']} m2" for r in rooms))


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    stem, cmd, args = argv[0], argv[1], argv[2:]
    if cmd == "init":
        if len(args) != 1:
            sys.exit("usage: MAP init RUN")
        return init(stem, args[0])
    st = State(stem)
    try:
        if cmd == "show":
            if len(args) not in (0, 4):
                sys.exit("usage: MAP show [x0 y0 x1 y1]")
            show(st, [float(v) for v in args] if args else None)
        elif cmd == "stats":
            stats(st)
        elif cmd == "cut":
            if len(args) != 4:
                sys.exit("usage: MAP cut x1 y1 x2 y2")
            cut(st, *(float(v) for v in args))
        elif cmd == "merge":
            if len(args) < 2:
                sys.exit("usage: MAP merge A B [C ...]")
            merge(st, int(args[0]), [int(v) for v in args[1:]])
        elif cmd == "name":
            if len(args) < 2:
                sys.exit("usage: MAP name A TEXT")
            name(st, int(args[0]), " ".join(args[1:]))
        elif cmd == "seen":
            if len(args) != 4:
                sys.exit("usage: MAP seen x0 y0 x1 y1")
            seen_cmd(st, *(float(v) for v in args))
        elif cmd == "check":
            check(st)
        elif cmd == "undo":
            undo(st)
        elif cmd == "save":
            save(st)
        else:
            sys.exit(f"unknown command {cmd}\n" + __doc__)
    except ValueError as e:
        sys.exit(f"bad argument: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
