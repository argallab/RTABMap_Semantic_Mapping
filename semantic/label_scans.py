"""Semantic labels for the LUCI point clouds stored in an RTAB-Map database.

The DB scans come from LUCI's own depth cameras (frame base_camera); the RealSense colour cameras
recorded alongside (camera bag) see the same scene from a few cm away.  This script

  1. calibrates base_link <- each RealSense colour optical frame against the LUCI cloud
     (point-to-plane ICP over time-matched, slow-turning frames; /tf_static is only the start),
  2. segments the colour frame nearest each DB node with an ADE20K model (SegFormer), after
     rotating the image upright (the RealSenses are mounted rolled ~90 deg),
  3. projects every LUCI point of the node into both cameras; a point takes a label only where
     the RealSense depth agrees with it (|dz| < 5 cm), so occluded points and the chair's own
     frame don't pick up labels.  Each point's class comes from the network scores at its pixel
     with height rules (base_link z, floor at ~-0.17 m): outdoor classes never win, "ceiling"
     below 1.6 m is a table top seen from below by the low cameras (-> table), "floor" above
     -0.05 m falls back to the next class,
  4. writes per-point labels (aligned with the raw DB scan point order) and a top-down map.

Run inside the container (ROS sourced), e.g.
  python3 /app/semantic/label_scans.py KP/mapping/02/KP_02.db
(camera bag default: <db dir>/../camera/<stem>_mapping, i.e. KP/mapping/camera/KP_02_mapping)

Outputs in output/<stem>/semantic/:
  realsense_calib.yaml   calibrated base_link <- {left,right}_realsense_color_optical_frame
  labels.bin             per node: int32 id, uint32 n, uint8 group[n]   (magic "WCSEM1", see GROUPS)
  labels_ade.npz         per node: raw ADE20K class per point (255 = unlabelled), for analysis
  semantic_map.png       top-down majority group per 2.5 cm cell (frozen-run poses), with legend
"""
import argparse
import os
import struct
import sqlite3
import sys
import time
import zlib

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(ROOT, "databases")
OUT_DIR = os.path.join(ROOT, "output")
MODEL_DIR = os.path.join(ROOT, "models", "segformer-b5-ade-640")
MODEL_ID = "nvidia/segformer-b5-finetuned-ade-640-640"
CAMS = ("left", "right")

# Groups the exporter acts on (uint8 in labels.bin).  ADE20K classes are mapped by name.
GROUPS = ["unlabelled", "structure", "door", "glass", "floor", "ceiling", "furniture", "dynamic", "other"]
G = {n: i for i, n in enumerate(GROUPS)}
UNLABELLED = 0
ADE_GROUP = {
    "structure": "wall building column fence railing bannister stairs stairway step house skyscraper "
                 "painting poster signboard bulletin board curtain blind radiator sconce clock".split(),
    "door": ["door", "screen door"],
    "glass": ["windowpane", "mirror"],
    "floor": "floor rug road sidewalk earth path field grass land runway".split() + ["dirt track"],
    "ceiling": ["ceiling", "light", "chandelier", "hood"],
    "dynamic": ["person", "animal"],
    "other": "sky tree mountain car water sea rock sand river bridge hill palm boat bus truck tower airplane "
             "streetlight traffic light ship van lake waterfall pier canopy awning".split(),
}
COLORS = {  # BGR
    "unlabelled": (200, 200, 200), "structure": (40, 40, 40), "door": (0, 140, 255), "glass": (255, 200, 0),
    "floor": (180, 230, 180), "ceiling": (230, 180, 230), "furniture": (40, 40, 220), "dynamic": (255, 0, 255),
    "other": (0, 200, 200),
}


def ade_to_group(id2label):
    """lookup table ADE id -> group id; everything not listed is furniture/object."""
    by_name = {}
    for g, names in ADE_GROUP.items():
        for n in names:
            by_name[n] = G[g]
    lut = np.full(256, UNLABELLED, np.uint8)
    for i, name in id2label.items():
        key = name.strip().lower()
        lut[int(i)] = by_name.get(key, by_name.get(key.split(",")[0].strip(), G["furniture"]))
    return lut


# ---------------------------------------------------------------------------------------------
# bags (rosbag2_py; ROS must be sourced)
# ---------------------------------------------------------------------------------------------
def bag_reader(uri, topics):
    import rosbag2_py
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=uri, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    return r


def header_stamp(raw):
    sec, nsec = struct.unpack_from("<iI", raw, 4)          # CDR: 4-byte encapsulation, then header.stamp
    return sec + nsec * 1e-9


def decode_image(raw):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    m = deserialize_message(raw, Image)
    a = np.frombuffer(bytes(m.data), np.uint16 if m.encoding == "16UC1" else np.uint8)
    return a.reshape(m.height, m.width, -1).squeeze()


def tf_static_chain(map_bag, child, root="base_link"):
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage
    static = {}
    r = bag_reader(map_bag, ["/tf_static"])
    while r.has_next():
        for tr in deserialize_message(r.read_next()[1], TFMessage).transforms:
            static[tr.child_frame_id] = (tr.header.frame_id, tr.transform)
    T, f = np.eye(4), child
    while f != root:
        p, tf = static[f]
        A = np.eye(4)
        A[:3, :3] = Rot.from_quat([tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w]).as_matrix()
        A[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
        T, f = A @ T, p
    return T


def fallback_extrinsic(stem, cam):
    """base_link <- cam optical frame from another run's calibration (same site first), for bags whose
    /tf_static lacks the RealSense chain (R03_03: no right_realsense_link).  ICP refines it anyway."""
    import glob
    import yaml
    site = stem.split("_")[0]
    paths = sorted(glob.glob(os.path.join(OUT_DIR, f"{site}_*", "semantic", "realsense_calib.yaml")))
    paths += sorted(p for p in glob.glob(os.path.join(OUT_DIR, "*", "semantic", "realsense_calib.yaml")) if p not in paths)
    for p in paths:
        if f"{os.sep}{stem}{os.sep}" in p:
            continue
        try:
            cy = yaml.safe_load(open(p))
            return np.array(cy[cam]["T_base_optical"]), p
        except Exception:
            continue
    return None


def camera_infos(cam_bag):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo
    out = {}
    r = bag_reader(cam_bag, [f"/camera/{c}_realsense/color/camera_info" for c in CAMS])
    while r.has_next() and len(out) < len(CAMS):
        topic, data, _ = r.read_next()
        c = topic.split("/")[2].replace("_realsense", "")
        m = deserialize_message(data, CameraInfo)
        out.setdefault(c, (m.k[0], m.k[4], m.k[2], m.k[5]))
    return out


# ---------------------------------------------------------------------------------------------
# DB
# ---------------------------------------------------------------------------------------------
class DB:
    def __init__(self, path):
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.node = {}
        for nid, stamp, pose in self.con.execute("select id, stamp, pose from Node where id > 0"):
            P = np.eye(4)
            P[:3, :] = np.frombuffer(pose, np.float32).reshape(3, 4)
            self.node[nid] = (stamp, P)
        self.ids = np.array(sorted(self.node))
        self.stamps = np.array([self.node[i][0] for i in self.ids])

    def scan(self, nid):
        """raw LUCI points in base_link, in DB order (non-finite rows kept as NaN)."""
        row = self.con.execute("select scan, scan_info from Data where id=?", (int(nid),)).fetchone()
        if row is None or row[0] is None or len(row[0]) == 0:
            return None
        p = np.frombuffer(zlib.decompress(row[0]), np.float32).reshape(-1, 3).astype(np.float64)
        a = np.frombuffer(row[1], np.float32)
        Ts = np.eye(4)
        Ts[:3, :] = a[7:19].reshape(3, 4)
        return p @ Ts[:3, :3].T + Ts[:3, 3]

    def turn_rate(self):
        yaw = np.unwrap([np.arctan2(self.node[i][1][1, 0], self.node[i][1][0, 0]) for i in self.ids])
        return np.degrees(np.abs(np.gradient(yaw)) / np.maximum(np.gradient(self.stamps), 1e-3))


def nearest(sorted_stamps, t):
    k = np.clip(np.searchsorted(sorted_stamps, t), 1, len(sorted_stamps) - 1)
    lo, hi = sorted_stamps[k - 1], sorted_stamps[k]
    return np.where(np.abs(hi - t) < np.abs(lo - t), hi, lo)


def frame_stamps(cam_bag):
    topics = {f"/camera/{c}_realsense/{k}": (c, k) for c in CAMS for k in ("color/image_raw", "aligned_depth_to_color/image_raw")}
    hs = {v: [] for v in topics.values()}
    r = bag_reader(cam_bag, list(topics))
    while r.has_next():
        topic, data, _ = r.read_next()
        hs[topics[topic]].append(header_stamp(data))
    return topics, {k: np.sort(np.array(v)) for k, v in hs.items()}


# ---------------------------------------------------------------------------------------------
# 1. calibration
# ---------------------------------------------------------------------------------------------
def back_project(dep_m, K, step=4, zmin=0.5, zmax=2.5):
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:dep_m.shape[0]:step, 0:dep_m.shape[1]:step]
    z = dep_m[v, u]
    ok = (z > zmin) & (z < zmax)                 # > 0.5 m skips the chair's own frame in view
    return np.c_[(u[ok] - cx) * z[ok] / fx, (v[ok] - cy) * z[ok] / fy, z[ok]]


def calibrate(db, cam_bag, T_init, K, stamps, topics_inv, max_frames=160, log=print):
    rate = db.turn_rate()
    out = {}
    for c in CAMS:
        dep_st = stamps[(c, "aligned_depth_to_color/image_raw")]
        near = nearest(dep_st, db.stamps)
        good = np.where((np.abs(near - db.stamps) < 0.008) & (rate < 8))[0]
        good = good[np.linspace(0, len(good) - 1, min(max_frames, len(good))).astype(int)]
        want = {round(near[g], 6): int(db.ids[g]) for g in good}
        frames = []
        r = bag_reader(cam_bag, [topics_inv[(c, "aligned_depth_to_color/image_raw")]])
        while r.has_next():
            _, data, _ = r.read_next()
            key = round(header_stamp(data), 6)
            if key in want:
                frames.append((want[key], decode_image(data).astype(np.float64) / 1000.0))
        data = []
        for nid, dep in frames:
            L = db.scan(nid)
            if L is None:
                continue
            L = L[np.isfinite(L).all(1)]
            if len(L) < 50:          # near-empty LUCI scan (R03_03 has a node with 3 points): no normals
                continue
            tree = cKDTree(L)
            _, nb = tree.query(L, 12)
            Q = L[nb] - L[nb].mean(1, keepdims=True)
            w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
            data.append((back_project(dep, K[c]), L, tree, v[:, :, 0], w[:, 0] / np.maximum(w.sum(1), 1e-12) < 0.02))
        hold = np.random.default_rng(0).random(len(data)) < 0.25

        def med_dist(T):
            ds = []
            for (pc, L, tree, n, flat), h in zip(data, hold):
                if h:
                    d, _ = tree.query(pc @ T[:3, :3].T + T[:3, 3], distance_upper_bound=0.15)
                    ds.append(d[np.isfinite(d)])
            ds = np.concatenate(ds)
            return np.median(ds) * 100, (ds < 0.02).mean() * 100

        T = T_init[c].copy()
        for it in range(60):
            A, b = np.zeros((6, 6)), np.zeros(6)
            thr = 0.10 if it < 10 else 0.04
            for (pc, L, tree, n, flat), h in zip(data, hold):
                if h:
                    continue
                pb = pc @ T[:3, :3].T + T[:3, 3]
                d, j = tree.query(pb, distance_upper_bound=thr)
                ok = np.isfinite(d)
                ok[ok] &= flat[j[ok]]
                p, q, nn = pb[ok], L[j[ok]], n[j[ok]]
                J = np.c_[np.cross(p, nn), nn]
                A += J.T @ J
                b += J.T @ np.einsum("ij,ij->i", p - q, nn)
            x = -np.linalg.solve(A, b)
            dT = np.eye(4)
            dT[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix()
            dT[:3, 3] = x[3:]
            T = dT @ T
            if np.linalg.norm(x) < 1e-6:
                break
        corr = T @ np.linalg.inv(T_init[c])
        before, after = med_dist(T_init[c]), med_dist(T)
        log(f"[calib] {c}: {len(data)} frames, correction rpy {np.round(Rot.from_matrix(corr[:3, :3]).as_euler('xyz', degrees=True), 2)} deg "
            f"t {np.round(corr[:3, 3] * 1000, 1)} mm; held-out RealSense->LUCI median {before[0]:.2f} -> {after[0]:.2f} cm "
            f"(within 2 cm {before[1]:.0f}% -> {after[1]:.0f}%)")
        out[c] = (T, before, after, len(data))
    return out


# ---------------------------------------------------------------------------------------------
# 2-3. segmentation + projection
# ---------------------------------------------------------------------------------------------
class Segmenter:
    def __init__(self):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
            from huggingface_hub import snapshot_download
            snapshot_download(MODEL_ID, local_dir=MODEL_DIR)
        self.torch = torch
        self.proc = SegformerImageProcessor.from_pretrained(MODEL_DIR)
        self.model = SegformerForSemanticSegmentation.from_pretrained(MODEL_DIR).cuda().eval().half()
        self.id2label = self.model.config.id2label

        names = {int(i): n.strip().lower() for i, n in self.id2label.items()}
        ids = lambda group: [i for i, n in names.items() if n in group]
        self.ceiling_ids = ids(ADE_GROUP["ceiling"])
        self.floor_ids = ids(ADE_GROUP["floor"])
        self.table_id = [i for i, n in names.items() if n == "table"][0]
        never = torch.zeros(len(names), dtype=torch.bool)
        never[ids(ADE_GROUP["other"])] = True              # outdoor classes: never in this apartment
        self.never = never.cuda()

    def logits(self, rgb, angle_deg):
        """ADE20K scores on the image rotated by angle_deg (upright), and the affine from image to that canvas."""
        torch = self.torch
        h, w = rgb.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        W, H = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += W / 2 - w / 2
        M[1, 2] += H / 2 - h / 2
        up = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR)
        with torch.no_grad():
            x = self.proc(images=up, return_tensors="pt")["pixel_values"].cuda().half()
            lg = torch.nn.functional.interpolate(self.model(pixel_values=x).logits, size=(H, W),
                                                 mode="bilinear", align_corners=False)[0]
        return lg, M

    def classify_points(self, lg, M, u, v, z, ceiling_min_z=1.6, floor_max_z=-0.05):
        """ADE class for image points (u, v) with heights z (base_link, floor at ~-0.17 m).
        Outdoor classes never win; a ceiling class below ceiling_min_z is the underside of a table seen from
        the low cameras (-> table); a floor class above floor_max_z falls back to the next class."""
        torch = self.torch
        if len(u) == 0:
            return np.zeros(0, np.uint8), np.zeros(2, np.int64)
        H, W = lg.shape[1:]
        uv1 = np.c_[u, v, np.ones(len(u))] @ M.T
        cu = np.clip(np.round(uv1[:, 0]).astype(np.int64), 0, W - 1)
        cv_ = np.clip(np.round(uv1[:, 1]).astype(np.int64), 0, H - 1)
        with torch.no_grad():
            s = lg[:, torch.from_numpy(cv_).cuda(), torch.from_numpy(cu).cuda()].T.float()   # (N, C)
            s[:, self.never] = -1e4
            zt = torch.from_numpy(z.astype(np.float32)).cuda()
            best = s.argmax(1)
            low_ceiling = torch.isin(best, torch.tensor(self.ceiling_ids, device=s.device)) & (zt <= ceiling_min_z)
            best[low_ceiling] = self.table_id
            high_floor = torch.isin(best, torch.tensor(self.floor_ids, device=s.device)) & (zt >= floor_max_z)
            if high_floor.any():
                s2 = s[high_floor]
                s2[:, self.floor_ids] = -1e4
                best[high_floor] = s2.argmax(1)
            return best.byte().cpu().numpy(), np.array([int(low_ceiling.sum()), int(high_floor.sum())])


def upright_angle(T_base_cam):
    g = T_base_cam[:3, :3].T @ np.array([0.0, 0.0, -1.0])     # gravity in the optical frame
    return -np.degrees(np.arctan2(g[0], g[1]))                  # rotate so "down" points down in the image


def project(pb, T, K, shape):
    fx, fy, cx, cy = K
    pc = (pb - T[:3, 3]) @ T[:3, :3]
    z = pc[:, 2]
    ok = np.isfinite(z) & (z > 0.3)
    zs = np.where(ok, z, 1.0)
    u = np.round(fx * pc[:, 0] / zs + cx).astype(np.int64)
    v = np.round(fy * pc[:, 1] / zs + cy).astype(np.int64)
    ok &= (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    return u, v, z, ok


def label_all(db, cam_bag, Tbc, K, stamps, topics, lut, seg, max_dt=0.035, depth_tol=0.05, log=print):
    """per node: ADE class per raw scan point (255 = unlabelled)."""
    topics_inv = {v: k for k, v in topics.items()}
    plan = {}                                         # (cam, kind, stamp) -> list of node ids
    node_dt = {}
    for c in CAMS:
        col_st = stamps[(c, "color/image_raw")]
        dep_st = stamps[(c, "aligned_depth_to_color/image_raw")]
        nc = nearest(col_st, db.stamps)
        nd = nearest(dep_st, nc)
        for nid, t, a, b in zip(db.ids, db.stamps, nc, nd):
            if abs(a - t) <= max_dt and abs(b - a) <= 0.02:
                plan.setdefault((c, "color/image_raw", round(a, 6)), []).append(int(nid))
                plan.setdefault((c, "aligned_depth_to_color/image_raw", round(b, 6)), []).append(int(nid))
                node_dt[(int(nid), c)] = (round(a, 6), round(b, 6), a - t)
    angle = {c: upright_angle(Tbc[c]) for c in CAMS}
    labels = {}
    pending = {}                                       # (nid, cam) -> {"color": rgb, "depth": dep}
    stats = np.zeros(4, np.int64)                      # points: in view, depth-confirmed, labelled-unique, total
    stats_printed = 0
    fixes = np.zeros(2, np.int64)                      # low "ceiling" -> table, high "floor" -> next class
    t0 = time.time()
    r = bag_reader(cam_bag, list(topics))
    while r.has_next():
        topic, data, _ = r.read_next()
        c, kind = topics[topic]
        key = (c, kind, round(header_stamp(data), 6))
        if key not in plan:
            continue
        img = decode_image(data)
        for nid in plan[key]:
            slot = pending.setdefault((nid, c), {})
            slot["color" if kind.startswith("color") else "depth"] = img
            if len(slot) < 2:
                continue
            del pending[(nid, c)]
            pb = db.scan(nid)
            if pb is None:
                continue
            lab = labels.setdefault(nid, np.full(len(pb), 255, np.uint8))
            lg, M = seg.logits(slot["color"], angle[c])
            dep = slot["depth"].astype(np.float64) / 1000.0
            u, v, z, ok = project(pb, Tbc[c], K[c], slot["color"].shape[:2])
            vis = ok.copy()
            vis[ok] &= np.abs(dep[v[ok], u[ok]] - z[ok]) < depth_tol
            new = vis & (lab == 255)                   # first camera to see a point labels it
            cls, fix = seg.classify_points(lg, M, u[new], v[new], pb[new, 2])
            lab[new] = cls
            fixes += fix
            stats += [ok.sum(), vis.sum(), new.sum(), 0]
        if len(labels) // 400 > stats_printed:
            stats_printed = len(labels) // 400
            log(f"[label] {len(labels)} nodes, {time.time() - t0:.0f} s")
    for nid in labels:
        stats[3] += len(labels[nid])
    lab_all = np.concatenate(list(labels.values()))
    log(f"[label] {len(labels)} of {len(db.ids)} nodes labelled in {time.time() - t0:.0f} s; points: {stats[3]} total, "
        f"{(lab_all != 255).mean() * 100:.0f}% labelled (in a camera view {stats[0]}, depth-confirmed {stats[1]})")
    log(f"[label] height rules: {fixes[0]} low 'ceiling' points -> table (camera below a table top), "
        f"{fixes[1]} 'floor' points above the floor -> next class; outdoor classes excluded")
    gl = lut[lab_all[lab_all != 255]]
    log("[label] groups: " + ", ".join(f"{GROUPS[g]} {(gl == g).mean() * 100:.1f}%" for g in range(1, len(GROUPS)) if (gl == g).any()))
    return labels


# ---------------------------------------------------------------------------------------------
# 4. outputs
# ---------------------------------------------------------------------------------------------
def write_labels(path_bin, path_npz, labels, lut):
    with open(path_bin, "wb") as f:
        f.write(b"WCSEM1")
        f.write(struct.pack("<I", len(labels)))
        for nid in sorted(labels):
            g = np.where(labels[nid] == 255, UNLABELLED, lut[labels[nid]]).astype(np.uint8)
            f.write(struct.pack("<iI", nid, len(g)))
            f.write(g.tobytes())
    np.savez_compressed(path_npz, ids=np.array(sorted(labels)), **{f"n{nid}": labels[nid] for nid in labels})


def load_pose_csv(path):
    import csv
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            T = np.eye(4)
            T[:3, :3] = Rot.from_quat([float(row[k]) for k in ("qx", "qy", "qz", "qw")]).as_matrix()
            T[:3, 3] = [float(row[k]) for k in ("x", "y", "z")]
            out[int(row["id"])] = T
    return out


def render_map(path_png, db, labels, lut, poses, grid_pgm=None, grid_yaml=None, res=0.025, zband=(0.10, 1.00)):
    pts, grp = [], []
    for nid, lab in labels.items():
        if nid not in poses:
            continue
        pb = db.scan(nid)
        m = np.isfinite(pb).all(1) & (pb[:, 2] > zband[0]) & (pb[:, 2] < zband[1]) & (lab != 255)
        q = pb[m, :2] @ poses[nid][:2, :2].T + poses[nid][:2, 3]
        pts.append(q)
        grp.append(lut[lab[m]])
    P, Gp = np.concatenate(pts), np.concatenate(grp)
    if grid_pgm and os.path.exists(grid_pgm):
        import yaml
        bg = cv2.imread(grid_pgm, cv2.IMREAD_GRAYSCALE)
        meta = yaml.safe_load(open(grid_yaml))
        lo = np.array(meta["origin"][:2])
        res = meta["resolution"]
        H, W = bg.shape
        img = cv2.cvtColor(np.where(bg < 100, 150, np.where(bg > 250, 255, 225)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        lo = P.min(0) - 0.5
        W, H = (np.ceil((P.max(0) + 0.5 - lo) / res)).astype(int)
        img = np.full((H, W, 3), 255, np.uint8)
    c = ((P[:, 0] - lo[0]) / res).astype(int)
    r = H - 1 - ((P[:, 1] - lo[1]) / res).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    cell = r[ok] * W + c[ok]
    votes = np.zeros((H * W, len(GROUPS)), np.int32)
    np.add.at(votes, (cell, Gp[ok]), 1)
    has = votes.sum(1) >= 3
    win = votes.argmax(1)
    flat = img.reshape(-1, 3)
    for g, name in enumerate(GROUPS):
        if g == UNLABELLED:
            continue
        flat[has & (win == g)] = COLORS[name]
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    y = 22
    for g, name in enumerate(GROUPS[1:], start=1):
        n = int((has & (win == g)).sum())
        if n == 0:
            continue
        cv2.rectangle(img, (10, y - 14), (28, y + 2), COLORS[name], -1)
        cv2.putText(img, f"{name} ({n * res * res:.2f} m2)", (34, y), 0, 0.55, (0, 0, 0), 1)
        y += 22
    cv2.imwrite(path_png, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db", help="path under databases/, e.g. KP/mapping/02/KP_02.db")
    ap.add_argument("--camera-bag", default=None,
                    help="RealSense bag under databases/ (default: <db dir>/../camera/<stem>_mapping)")
    ap.add_argument("--map-bag", default=None, help="bag with /tf_static (default: <db dir>/<stem>_mapping)")
    ap.add_argument("--poses", default=None, help="pose CSV for the map (default: output/<stem>/<stem>_frozen/poses_final.csv)")
    ap.add_argument("--recalibrate", action="store_true")
    a = ap.parse_args()
    stem = os.path.splitext(os.path.basename(a.db))[0]
    db_path = os.path.join(DB_DIR, a.db)
    if a.camera_bag is None:   # <db dir>/../camera/ (KP, R03) or ../cameras/ (R01)
        for sub in ("camera", "cameras"):
            a.camera_bag = os.path.normpath(os.path.join(os.path.dirname(a.db), "..", sub, stem + "_mapping"))
            if os.path.isdir(os.path.join(DB_DIR, a.camera_bag)):
                break
    cam_bag = os.path.join(DB_DIR, a.camera_bag)
    map_bag = a.map_bag and os.path.join(DB_DIR, a.map_bag) or os.path.join(os.path.dirname(db_path), stem + "_mapping")
    out = os.path.join(OUT_DIR, stem, "semantic")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(s):
        print(s)
        logf.write(s + "\n")
        logf.flush()

    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  db={a.db} camera_bag={a.camera_bag}")
    db = DB(db_path)
    K = camera_infos(cam_bag)
    topics, stamps = frame_stamps(cam_bag)
    calib_path = os.path.join(out, "realsense_calib.yaml")
    import yaml
    cy = None
    if os.path.exists(calib_path) and not a.recalibrate:
        cy = yaml.safe_load(open(calib_path))
        if not (isinstance(cy, dict) and all(c in cy for c in CAMS)):
            log(f"[calib] {calib_path} unreadable, recalibrating")
            cy = None
    if cy is not None:
        Tbc = {c: np.array(cy[c]["T_base_optical"]) for c in CAMS}
        log(f"[calib] loaded {calib_path}")
    else:
        T_init = {}
        for c in CAMS:
            try:
                T_init[c] = tf_static_chain(map_bag, f"{c}_realsense_color_optical_frame")
            except KeyError as e:
                fb = fallback_extrinsic(stem, c)
                if fb is None:
                    raise
                T_init[c] = fb[0]
                log(f"[calib] {c}: /tf_static has no chain to base_link (missing {e}); starting from {fb[1]}")
        res = calibrate(db, cam_bag, T_init, K, stamps, {v: k for k, v in topics.items()}, log=log)
        Tbc = {c: res[c][0] for c in CAMS}
        with open(calib_path + ".tmp", "w") as f:
            f.write("# base_link <- RealSense colour optical frame, fitted to the LUCI cloud in the DB "
                    "(point-to-plane ICP; /tf_static was the start)\n")
            yaml.safe_dump({c: {"T_base_optical": np.round(res[c][0], 6).tolist(),
                                "T_tf_static": np.round(T_init[c], 6).tolist(),
                                "frames": int(res[c][3]),
                                "heldout_median_cm_before_after": [round(float(res[c][1][0]), 2), round(float(res[c][2][0]), 2)],
                                "intrinsics_fx_fy_cx_cy": [float(k) for k in K[c]]} for c in CAMS}, f, sort_keys=False)
        os.replace(calib_path + ".tmp", calib_path)
    seg = Segmenter()
    lut = ade_to_group(seg.id2label)
    labels = label_all(db, cam_bag, Tbc, K, stamps, topics, lut, seg, log=log)
    write_labels(os.path.join(out, "labels.bin"), os.path.join(out, "labels_ade.npz"), labels, lut)
    poses_csv = a.poses or os.path.join(OUT_DIR, stem, f"{stem}_frozen", "poses_final.csv")
    if os.path.exists(poses_csv):
        run = os.path.dirname(poses_csv)
        name = os.path.basename(run)
        render_map(os.path.join(out, "semantic_map.png"), db, labels, lut, load_pose_csv(poses_csv),
                   os.path.join(run, "grid", f"{name}.pgm"), os.path.join(run, "grid", f"{name}.yaml"))
        log(f"[map] {os.path.join(out, 'semantic_map.png')} (poses {poses_csv})")
    log(f"[done] outputs in {out}")


if __name__ == "__main__":
    sys.exit(main())
