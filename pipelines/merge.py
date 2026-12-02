"""Merge re-recordings into a recording: one map from several drives of the same home (dev pipeline only).

  python3 -m pipelines.merge BASE_DB EXTRA_DB [EXTRA_DB ...] [--base-run RUN] [--run EXTRA_DB=RUN ...]

1. Map builds: the base recording (for its tags_final.csv) and each re-recording with WC_DUMP_SCANS=1 (its
   tags_final.csv and scans_final.bin).  Builds given with --base-run / --run are reused if they have those files.
2. Alignment: the rigid transform from each re-recording's map frame into the base's, fitted on the floor tags
   both saw (tags don't move; their positions agreed to ~2 cm across the KP recordings).  Least squares, then
   tags off by more than 3x the median (and > 3 cm) or > 10 cm are dropped and the fit repeated.  Refused if
   fewer than 3 tags are shared or the median residual is over 5 cm.  KP_01 -> KP_02: 43 tags, within 1.3 cm of
   the ground-truth transform.
   Each re-recording scan is assigned to the base room it was taken in and cropped to that room (its floor and
   the faces of its walls): a re-recording changes only the rooms it re-drove, and long views into other rooms
   are the least accurate part of a scan (uncropped, KP_01's room-2 scans narrowed the hallway and a bedroom
   passage by 10-13 cm).  --rooms limits the merge to some rooms; --fine adds a per-room ICP to the base's walls.
3. Merged map build of the base with WC_MERGE_SCANS: the re-recordings' scans go into the same raytrace as the
   base's, so every recording's passes count for the walls.  Objects seen in either recording stay (pooling):
   something moved between the recordings shows up in both places.
4. The recording check on the merged map, counting visits from all recordings.
Output: output/<base>/<merged run>/ (the map), .../check/ (the report), .../merge.json."""
import argparse
import csv
import json
import os
import struct

import numpy as np
from scipy import ndimage

from . import settings as S
from . import exporter
from . import rooms as R
from . import align as AL
from .maps import Recording, Run, stem_of
from .recording_check import check

MIN_TAGS, MAX_MEDIAN = 3, 0.05
HEAD = struct.Struct("<id3f2fi")       # node id, stamp, pose x y yaw, origin x y, n points (scans_final.bin)


def read_scans(path):
    """scans_final.bin -> (buffer, [(node id, origin x, origin y, offset, size, n points)])."""
    raw = memoryview(open(path, "rb").read())
    if bytes(raw[:8]) != b"WCSCAN01":
        raise SystemExit(f"{path} is not a scan dump")
    ns = struct.unpack_from("<i", raw, 8)[0]
    off, recs = 12, []
    for _ in range(ns):
        nid, stamp, px, py, pyaw, ox, oy, n = HEAD.unpack_from(raw, off)
        size = HEAD.size + n * 13
        recs.append((nid, ox, oy, off, size, n))
        off += size
    return raw, recs


def scan_arrays(raw, rc):
    """(header fields, xyz (n, 3) float32, sem (n,) uint8) of one scan, in its own map frame."""
    _, _, _, off, size, n = rc
    head = HEAD.unpack_from(raw, off)
    xyz = np.frombuffer(raw[off + HEAD.size: off + HEAD.size + 12 * n], np.float32).reshape(n, 3)
    sem = np.frombuffer(raw[off + HEAD.size + 12 * n: off + size], np.uint8)
    return head, xyz, sem


def write_cropped(dst, raw, recs, keep_of):
    """write recs to dst, each scan's points reduced to keep_of(xyz) (bool mask); -> points kept, points total."""
    kept = tot = 0
    with open(dst, "wb") as f:
        f.write(b"WCSCAN01")
        f.write(struct.pack("<i", len(recs)))
        for rc in recs:
            head, xyz, sem = scan_arrays(raw, rc)
            k = keep_of(xyz)
            f.write(HEAD.pack(*head[:7], int(k.sum())))
            f.write(np.ascontiguousarray(xyz[k]).tobytes())
            f.write(np.ascontiguousarray(sem[k]).tobytes())
            kept += int(k.sum())
            tot += len(k)
    return kept, tot


def load_tags(run_dir):
    p = f"{run_dir}/tags_final.csv"
    if not os.path.exists(p):
        return None
    return {int(r["tag"]): (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(p))}


def fit_rigid(src, dst):
    """2D rigid transform (tx, ty, yaw) moving src points onto dst (least squares)."""
    ca, cb = src.mean(0), dst.mean(0)
    Hm = (src - ca).T @ (dst - cb)
    U, _, Vt = np.linalg.svd(Hm)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = cb - R @ ca
    return np.array([t[0], t[1], np.arctan2(R[1, 0], R[0, 0])])


def apply(T, P):
    c, s = np.cos(T[2]), np.sin(T[2])
    return np.c_[c * P[:, 0] - s * P[:, 1] + T[0], s * P[:, 0] + c * P[:, 1] + T[1]]


def align(base_tags, other_tags):
    common = sorted(set(base_tags) & set(other_tags))
    info = dict(shared=len(common))
    if len(common) < MIN_TAGS:
        return None, info
    A = np.array([other_tags[t] for t in common])
    B = np.array([base_tags[t] for t in common])
    keep = np.ones(len(common), bool)
    for _ in range(5):
        T = fit_rigid(A[keep], B[keep])
        res = np.hypot(*(apply(T, A) - B).T)
        new = (res <= max(0.03, 3 * np.median(res[keep]))) & (res <= 0.10)
        if new.sum() < MIN_TAGS or (new == keep).all():
            break
        keep = new
    T = fit_rigid(A[keep], B[keep])
    res = np.hypot(*(apply(T, A) - B).T)
    # scale the two maps disagree by (diagnostic only; the merge is rigid)
    a0, b0 = A[keep] - A[keep].mean(0), B[keep] - B[keep].mean(0)
    scale = float(np.sqrt((b0 ** 2).sum() / max((a0 ** 2).sum(), 1e-9)))
    info.update(tags=int(keep.sum()), dropped=[t for t, k in zip(common, keep) if not k],
                resid_median=float(np.median(res[keep])), resid_max=float(res[keep].max()), scale=scale)
    return T, info


def ensure_run(db_rel, run_name, need_dump, purpose):
    stem = stem_of(db_rel)
    if run_name:
        d = f"{S.OUTPUT}/{stem}/{run_name}"
        ok = os.path.exists(f"{d}/tags_final.csv") and (not need_dump or os.path.exists(f"{d}/scans_final.bin"))
        if ok:
            print(f"  {stem}: using map build {run_name}")
            return run_name
        print(f"  {stem}: {run_name} has no {'tags_final.csv / scans_final.bin' if need_dump else 'tags_final.csv'} "
              f"(made before 2026-11-18), building again")
    print(f"  {stem}: building the map{' and saving its scans' if need_dump else ''} (about 2-3 min) ...", flush=True)
    return exporter.run(db_rel, purpose, {"WC_DUMP_SCANS": "1"} if need_dump else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="the first recording, e.g. KP/mapping/02/KP_02.db (its map frame is kept)")
    ap.add_argument("extra", nargs="+", help="re-recordings to merge into it")
    ap.add_argument("--base-run", help="existing map build of the base (must have tags_final.csv)")
    ap.add_argument("--run", action="append", default=[], help="EXTRA_DB=RUN: existing build of a re-recording")
    ap.add_argument("--fine", action="store_true", help="also align each room's scans to the base's walls in that room "
                                                       "(off by default: on KP_02 + KP_01 it pulled the re-recording onto the base's "
                                                       "own pose error and added blobs; the tag fit alone was closer to ground truth)")
    ap.add_argument("--rooms", help="only merge re-recording scans taken inside these rooms of the base map, e.g. 2,4 "
                                    "(room numbers as in the base's recording check); default: all its scans")
    a = ap.parse_args()
    given = dict(x.split("=", 1) for x in a.run)
    for db in [a.base] + a.extra:
        Recording(db)                                 # fail early on a missing database
    print("[merge 1/4] map builds")
    base_run = ensure_run(a.base, a.base_run, False, "merge: base")
    extra_runs = [ensure_run(db, given.get(db), True, "merge: re-recording, scans saved") for db in a.extra]
    print("[merge 2/4] lining the recordings up on their floor tags")
    base_dir = f"{S.OUTPUT}/{stem_of(a.base)}/{base_run}"
    base_tags = load_tags(base_dir)
    merge_info = [dict(recording=stem_of(a.base), run=base_run, T=None, tags=len(base_tags))]
    room_ids = [int(x) for x in a.rooms.split(",")] if a.rooms else None
    brun = Run(stem_of(a.base), base_run)
    lab, rooms, doors = R.split(brun.g, brun.res, brun.sem)
    if room_ids:
        unknown = set(room_ids) - {r["id"] for r in rooms}
        if unknown:
            raise SystemExit(f"rooms {sorted(unknown)} not in the base map (it has {[r['id'] for r in rooms]})")
        print(f"  only re-recording scans taken in room(s) {', '.join(map(str, room_ids))} of {stem_of(a.base)}")
    _, (ir, ic) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    near_lab = lab[ir, ic]
    walls = AL.Walls(brun)
    parts, extra = [], []
    for db, r in zip(a.extra, extra_runs):
        d = f"{S.OUTPUT}/{stem_of(db)}/{r}"
        T, info = align(base_tags, load_tags(d))
        if T is None:
            raise SystemExit(f"cannot merge {stem_of(db)}: only {info['shared']} tags shared with {stem_of(a.base)} "
                             f"(need {MIN_TAGS})")
        print(f"  {stem_of(db)}: {info['tags']} of {info['shared']} shared tags used, move {T[0]:+.3f} {T[1]:+.3f} m "
              f"{np.degrees(T[2]):+.2f} deg, residual median {info['resid_median'] * 100:.1f} cm max {info['resid_max'] * 100:.1f} cm, "
              f"map scale differs by {(info['scale'] - 1) * 100:+.2f}%")
        if info["resid_median"] > MAX_MEDIAN:
            raise SystemExit(f"cannot merge {stem_of(db)}: tags don't line up (median residual "
                             f"{info['resid_median'] * 100:.1f} cm > {MAX_MEDIAN * 100:.0f} cm)")
        # group the re-recording's scans by the base room they were taken in, align each group to the base's walls
        raw, recs = read_scans(f"{d}/scans_final.bin")
        c, s = np.cos(T[2]), np.sin(T[2])
        groups = {}
        for rc in recs:
            rr, cc = brun.cell(c * rc[1] - s * rc[2] + T[0], s * rc[1] + c * rc[2] + T[1])
            room = int(near_lab[rr, cc]) if brun.inside(rr, cc) else 0
            if room_ids and room not in room_ids:
                continue
            groups.setdefault(room, []).append(rc)
        node_T, ginfo = {}, []
        print(f"  {stem_of(db)}: {sum(len(g) for g in groups.values())} of {len(recs)} scans used, each cropped to the room it "
              f"was taken in{', then aligned to ' + stem_of(a.base) + chr(39) + 's walls in that room' if a.fine else ''}:")
        for room, grp in sorted(groups.items()):
            if room == 0:
                print(f"    {len(grp)} scans taken outside the base map's rooms: left out")
                continue

            def in_room(xyz, T_=T, room=room):
                cs_, sn_ = np.cos(T_[2]), np.sin(T_[2])
                rr, cc = brun.cell(cs_ * xyz[:, 0] - sn_ * xyz[:, 1] + T_[0], sn_ * xyz[:, 0] + cs_ * xyz[:, 1] + T_[1])
                ok = brun.inside(rr, cc)
                out = np.zeros(len(xyz), bool)
                out[ok] = near_lab[rr[ok], cc[ok]] == room
                return out
            # this room's own points only (its floor and the faces of its walls): a re-recording changes only
            # the room it re-drove, and long views into other rooms are the least accurate part of a scan
            P = []
            for rc in grp:
                _, xyz, _ = scan_arrays(raw, rc)
                xyz = xyz[in_room(xyz)]
                k = (xyz[:, 2] > 0.10) & (xyz[:, 2] < 1.00) & (np.hypot(xyz[:, 0] - rc[1], xyz[:, 1] - rc[2]) < 2.5)
                P.append(xyz[k][::10, :2].astype(float))
            P = np.concatenate(P) if P else np.zeros((0, 2))
            P = np.c_[c * P[:, 0] - s * P[:, 1] + T[0], s * P[:, 0] + c * P[:, 1] + T[1]]
            if not a.fine:
                x, cen = np.zeros(3), np.zeros(2)
                gi = dict(points=int(len(P)), result="tag fit")
            else:
                x, cen, gi = AL.refine(walls, P)
            Tg = AL.compose(T, x, cen)
            fname = f"{d}/merge_into_{stem_of(a.base)}_room{room}.bin"
            kept, tot = write_cropped(fname, raw, grp, in_room)
            parts.append(f"{fname}@{Tg[0]:.6f},{Tg[1]:.6f},{Tg[2]:.8f}")
            for rc in grp:
                node_T[rc[0]] = tuple(Tg)
            ginfo.append(dict(room=room, scans=len(grp), points_kept=kept, points_total=tot, T=Tg.tolist(), **gi))
            line = f"    room {room}: {len(grp):4d} scans, {kept / max(tot, 1) * 100:.0f}% of their points in the room"
            if gi.get("before_median") is not None:
                line += (f"; distance to walls median {gi['before_median'] * 100:.1f} -> {gi['after_median'] * 100:.1f} cm, "
                         f"correction {gi['shift_m'][0] * 100:+.1f} {gi['shift_m'][1] * 100:+.1f} cm {gi['rot_deg']:+.2f} deg: {gi['result']}")
            else:
                line += f"; {gi['result']}"
            print(line)
        merge_info.append(dict(recording=stem_of(db), run=r, T=T.tolist(), **info, groups=ginfo))
        extra.append((db, r, tuple(T), sorted(node_T) if room_ids else None, node_T))
    print("[merge 3/4] merged map build (about 3-5 min) ...", flush=True)
    merged = exporter.run(a.base, "merge: " + " + ".join(stem_of(d) for d in [a.base] + a.extra),
                          {"WC_MERGE_SCANS": ";".join(parts)})
    mdir = f"{S.OUTPUT}/{stem_of(a.base)}/{merged}"
    # the merged build re-runs the base's pose stage; its map frame must be the one the tags were fitted in
    mt = load_tags(mdir)
    drift = max(np.hypot(mt[t][0] - base_tags[t][0], mt[t][1] - base_tags[t][1]) for t in base_tags if t in mt) if mt else np.inf
    if drift > 0.005:
        print(f"WARNING: the merged build's tags moved up to {drift * 100:.1f} cm from the base build's; the alignment may be off")
    for m in merge_info:
        m["frame_check_max_tag_shift_m"] = float(drift)
    json.dump(merge_info, open(f"{mdir}/merge.json", "w"), indent=1)
    print(f"[merge 4/4] recording check on the merged map {merged}")
    check(a.base, merged, extra=extra, merge=merge_info, rooms_from=(brun, lab, rooms, doors))


if __name__ == "__main__":
    main()
