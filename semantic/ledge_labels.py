"""What the segmentation calls the wall ledges.

Most outer walls carry a ~0.75 m ledge jutting 12-15 cm out; the exporter finds it by hit height
(occupied cells near unknown space whose wall-band hits all sit high: p10 >= 0.50 m).  This places
the labelled DB points with a run's final poses, finds those ledge cells and plain full-height wall
cells the same way, and compares the raw ADE20K classes of their points.

  python3 /app/semantic/ledge_labels.py KP/mapping/02/KP_02.db KP_02_dev_3
Writes output/<stem>/semantic/ledge_labels.png (ledge cells coloured by majority label) and prints
class shares.
"""
import json
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_scans as L  # noqa: E402

RES = 0.025
ZLO, ZHI = 0.10, 1.00          # exporter wall band (base_link z)
LEDGE_P10 = 0.50               # exporter kLedgeZmin
NEAR_UNK = 10                  # cells, exporter kLedgeNearUnk
MIN_PTS = 20


def main():
    db_rel, run = sys.argv[1], sys.argv[2]
    stem = os.path.splitext(os.path.basename(db_rel))[0]
    run_dir = os.path.join(L.OUT_DIR, stem, run)
    sem_dir = os.path.join(L.OUT_DIR, stem, "semantic")
    id2label = {int(k): v for k, v in json.load(open(os.path.join(L.MODEL_DIR, "config.json")))["id2label"].items()}
    lut = L.ade_to_group(id2label)
    db = L.DB(os.path.join(L.DB_DIR, db_rel))
    poses = L.load_pose_csv(os.path.join(run_dir, "poses_final.csv"))
    ade = np.load(os.path.join(sem_dir, "labels_ade.npz"))

    # in-view test per camera (calibrated extrinsics; image size = 2 * principal point)
    calib = yaml.safe_load(open(os.path.join(sem_dir, "realsense_calib.yaml")))
    cams = {}
    for cname in L.CAMS:
        T = np.array(calib[cname]["T_base_optical"])
        fx, fy, cx, cy = calib[cname]["intrinsics_fx_fy_cx_cy"]
        cams[cname] = (np.linalg.inv(T), fx, fy, cx, cy)

    def in_view(pb):
        seen = np.zeros(len(pb), bool)
        for Ti, fx, fy, cx, cy in cams.values():
            q = pb @ Ti[:3, :3].T + Ti[:3, 3]
            z = q[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u, v = fx * q[:, 0] / z + cx, fy * q[:, 1] / z + cy
            seen |= (z > 0.1) & (u >= 0) & (u < 2 * cx) & (v >= 0) & (v < 2 * cy)
        return seen

    xyz, lab, vis = [], [], []
    for nid in ade["ids"]:
        nid = int(nid)
        if nid not in poses:
            continue
        p = db.scan(nid)
        a = ade[f"n{nid}"]
        if p is None or len(p) != len(a):
            continue
        r = np.hypot(p[:, 0], p[:, 1])
        m = np.isfinite(p).all(1) & (p[:, 2] >= 0.05) & (p[:, 2] <= 2.0) & (r >= 0.3) & (r <= 2.5)
        T = poses[nid]
        xyz.append(p[m] @ T[:3, :3].T + T[:3, 3])
        lab.append(a[m])
        vis.append(in_view(p[m]))
    xyz, lab, vis = np.concatenate(xyz), np.concatenate(lab), np.concatenate(vis)
    print(f"{len(xyz)} points, {np.mean(lab != 255) * 100:.1f}% labelled, {np.mean(vis) * 100:.1f}% inside a RealSense image")

    # grid of the run (PGM row 0 = max y)
    name = run
    pgm = cv2.imread(os.path.join(run_dir, "grid", f"{name}.pgm"), cv2.IMREAD_UNCHANGED)
    gy = yaml.safe_load(open(os.path.join(run_dir, "grid", f"{name}.yaml")))
    ox, oy = gy["origin"][:2]
    H, W = pgm.shape
    unk = (pgm == 205).astype(np.uint8)
    d_unk = cv2.distanceTransform(1 - unk, cv2.DIST_L2, 5)
    occ = pgm < 50

    band = (xyz[:, 2] >= ZLO) & (xyz[:, 2] <= ZHI)
    c = ((xyz[:, 0] - ox) / RES).astype(int)
    rr = H - 1 - ((xyz[:, 1] - oy) / RES).astype(int)
    ok = band & (c >= 0) & (c < W) & (rr >= 0) & (rr < H)
    cell = rr[ok] * W + c[ok]
    zb, lb, vb = xyz[ok, 2], lab[ok], vis[ok]
    order = np.argsort(cell, kind="stable")
    cell, zb, lb, vb = cell[order], zb[order], lb[order], vb[order]
    uc, start, cnt = np.unique(cell, return_index=True, return_counts=True)
    p10 = np.array([np.percentile(zb[s:s + n], 10) for s, n in zip(start, cnt)])
    p90 = np.array([np.percentile(zb[s:s + n], 90) for s, n in zip(start, cnt)])
    ur, ucol = uc // W, uc % W
    near = d_unk[ur, ucol] <= NEAR_UNK
    is_occ = occ[ur, ucol]
    ledge = is_occ & near & (cnt >= MIN_PTS) & (p10 >= LEDGE_P10)
    wall = is_occ & near & (cnt >= MIN_PTS) & (p10 <= 0.20) & (p90 >= 0.80)
    print(f"cells near unknown: ledge-like {ledge.sum()}, full-height wall {wall.sum()}")

    def shares(sel, title):
        idx = np.concatenate([np.arange(s, s + n) for s, n in zip(start[sel], cnt[sel])]) if sel.any() else np.array([], int)
        l = lb[idx]
        lab_ = l[l != 255]
        v = vb[idx]
        print(f"\n{title}: {len(l)} points, {len(lab_) / max(1, len(l)) * 100:.0f}% labelled;"
              f" z median {np.median(zb[idx]):.2f} m; inside a RealSense image {v.mean() * 100:.0f}%"
              f" (labelled {np.mean(l[v] != 255) * 100:.0f}% of those)")
        if len(lab_) == 0:
            return
        ids, n = np.unique(lab_, return_counts=True)
        for i in np.argsort(-n)[:12]:
            print(f"  {id2label[int(ids[i])]:22s} {n[i] / len(lab_) * 100:5.1f}%  -> {L.GROUPS[lut[ids[i]]]}")
        g, gn = np.unique(lut[lab_], return_counts=True)
        print("  groups: " + ", ".join(f"{L.GROUPS[a]} {b / len(lab_) * 100:.0f}%" for a, b in zip(g, gn)))

    shares(ledge, "LEDGE cells (occupied, near unknown, hit p10 >= 0.50 m)")
    shares(wall, "FULL-HEIGHT WALL cells (occupied, near unknown, p10 <= 0.20, p90 >= 0.80)")

    # ledge cells' points split by height: the top/front of the ledge vs above it
    # image: grid, ledge cells coloured by majority group of their labelled points
    img = np.dstack([pgm] * 3).astype(np.uint8)
    img[pgm == 205] = (200, 200, 200)
    for k in np.nonzero(ledge | wall)[0]:
        l = lb[start[k]:start[k] + cnt[k]]
        l = l[l != 255]
        if len(l) < 3:
            col = (140, 140, 140) if ledge[k] else (60, 60, 60)
        else:
            g = np.bincount(lut[l], minlength=len(L.GROUPS)).argmax()
            col = L.COLORS[L.GROUPS[g]]
            if wall[k]:
                col = tuple(int(v * 0.45) for v in col)
        img[ur[k], ucol[k]] = col
    S = 3
    img = cv2.resize(img, (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, "ledge cells (bright) / full-height wall cells (dark), by majority label",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    out = os.path.join(sem_dir, "ledge_labels.png")
    cv2.imwrite(out, img)
    print(f"\n[img] {out}")


if __name__ == "__main__":
    main()
