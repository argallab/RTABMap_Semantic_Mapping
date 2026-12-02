# Pipelines

Two steps from a wheelchair mapping recording to a Nav2 map. Neither uses ground truth, so they work in any home.

1. **Recording check**: what needs re-recording, and why. Run it right after recording.
2. **Map build**: a Nav2-ready map from a recording the check passed.
3. **Merge** (dev only): adds a re-recording of some rooms to the first recording; see "Merging a re-recording".

Both run inside the `offline_pipeline` container. Recordings are found under `/app/databases`, and each database's bag sits next to it as `<name>_mapping/`.

## Running

From the host:

```bash
scripts/recording_check.sh KP/mapping/02/KP_02.db              # builds the map (~2-3 min), then checks (~10 s)
scripts/recording_check.sh KP/mapping/02/KP_02.db --run KP_02_dev_61   # check an existing map build
scripts/build_map.sh KP/mapping/02/KP_02.db --run KP_02_dev_61 [--name home_a] [--force]
```

Or inside the container:

```bash
source /opt/ros/humble/setup.bash && cd /app
python3 -m pipelines.recording_check <db> [--run <map build>]
python3 -m pipelines.build_map <db> [--run <map build>] [--name <name>] [--force]
```

## 1. Recording check

Output goes to `output/<recording>/<map build>/check/`:

| File | Contents |
|---|---|
| `report.md` | The verdict and redo list, a per-room table, recording health, and narrow passages. |
| `report.png` | Left: rooms, red where another pass is needed. Right: walls coloured by how often they were seen from inside their room, plus incidents, scans left out, and passages to check. |
| `report.json` | Everything above, for automation. |

Steps:

1. **Map build.** Runs the exporter directly (no slam_toolbox) with the switches in `settings.EXPORTER_ENV`.
2. **Rooms.** Splits the map into rooms and a hallway automatically, using doorway gaps in wall lines and the hallway's shape (`rooms.py`).
3. **Coverage.** For each wall surface, counts the separate visits (more than 15 s apart) during which it was seen from inside the room it faces.
   - A room needs another pass when less than 70% of its walls have 2 visits.
   - On six recordings checked against ground truth, walls seen once were more than 3 cm off twice as often as walls seen twice (16% vs 8%).
   - "Two passes disagree" did not predict error, so the check never asks for a 3rd pass.
4. **Driving tips** (advice only). These are shown when more than a third of a room's driving was affected:
   - faster than 0.3 m/s
   - turning while driving
   - walls only seen from more than 1.75 m

   Each raised scan noise by about 15–30%.
5. **Health** (`health.py`):
   - LUCI clock jumps and dropped encoder frames, from the bag's `/rosout`. Each is placed in its room and flagged if the chair was turning; KP_04 lost 15° in one of these.
   - Data gaps while the chair was moving.
   - Scans the map build left out because their data was stale.
   - Tag sightings.
   - The map's wall spread, a self-consistency number.
6. **Passages** (`passages.py`). For narrow spots the chair drove through, compares the map width with the width single depth scans see.
   - Single-scan widths are pose-free and were within ±3 cm of a tape measure at 5 spots.
   - Next to furniture they can read too wide, because the low cameras miss table tops, sofa tops and window ledges. Treat those rows as "look", not as errors.

## 2. Map build

Output goes to `output/maps/<name>/`:

| File | Contents |
|---|---|
| `<name>.pgm`, `<name>.yaml` | The occupancy map for Nav2's `map_server`. The yaml is plain (no ground-truth keys) and loads in `nav2_map_server`. |
| `<name>_semantic.png` | The labelled picture. |
| `rooms.png`, `check.md` | The recording check's picture and report. |
| `map_info.json` | The source database, map build, exporter settings, exporter code hash, check verdict, and whether `--force` was used. |

It refuses to package a recording the check says needs re-recording, unless `--force` is given.

## Merging a re-recording (dev only)

When the check asks for another pass in a room, re-drive that room and merge the new recording into the first:

```bash
python3 -m pipelines.merge KP/mapping/02/KP_02.db KP/mapping/01/KP_01.db [--rooms 2] [--base-run R] [--run DB=R] [--fine]
```

The steps:

1. **Map builds.**
   - The first recording is built for its tag positions, written to `tags_final.csv` by the dev exporter.
   - Each re-recording is built with `WC_DUMP_SCANS=1`, which saves the exact scans its grid used to `scans_final.bin`.
2. **Tag alignment.**
   - A rigid fit on the floor tags both recordings saw, with outlying tags dropped.
   - It refuses with fewer than 3 shared tags, or a median residual over 5 cm.
   - KP_01 → KP_02: 43 tags, and the fit is within 1.3 cm of the ground-truth transform.
3. **Cropping by room.** Each re-recording scan is assigned to the first map's room it was taken in. It is cropped to that room: its floor and the faces of its walls.
   - Uncropped, KP_01's room-2 scans narrowed a hallway passage by 13 cm and a bedroom passage by 10 cm, through long views out of the room.
   - Cropped, everything outside room 2 stays exactly as in KP_02 alone.
   - `--rooms` merges only some rooms.
4. **Merged build.** The first recording is built again with `WC_MERGE_SCANS`, so the re-recording's scans go through the same raytrace and both recordings' passes count.
   - The check runs on the merged map with the first map's room numbers.
   - It writes `merge.json`, with each recording's transform and tag residuals.

**Pooling keeps anything seen in either recording.** An object moved between the two drives appears in both places. KP_01 and KP_02 differ by one object in room 2, and the merged map shows it.

**`--fine` adds a per-room ICP onto the first map's walls.** It is off by default. On KP_02 + KP_01 it pulled the re-recording onto the first recording's own pose error, which was further from ground truth, and added blobs.

The merge runs the dev exporter (`database_exporter_dev`), which has `WC_DUMP_SCANS` / `WC_MERGE_SCANS`.

Since 2026-11-30 the frozen `database_exporter` is a copy of the dev pipeline at its defaults (dev source 65b783a1dfb1), with camera labels off. So it has these switches too.

## Settings

Everything tunable is in `settings.py`, with the reason and measurement behind each value. The exporter switches turned on there are off by default in the exporter itself:

| Switch | What it does |
|---|---|
| `WC_ODOM_TWIST_YAW=1` | Takes heading from the wheel twist. Fixes the KP_04 spin heading loss. |
| `WC_STALE_SCANS=1` | Drops scans whose data is older than their stamp. Fixes the KP_04 ghost walls. |
| `WC_THIN_SIDE=2` | Redraws walls by side. Passages come out about 3 cm closer to their scanned width. |

Delete a line in `settings.EXPORTER_ENV` to stop using one.

## Known limits

- **All tuning comes from one home.** The test recordings KP, BK and R03 are all the same apartment. The thresholds and the wall rule have not yet been checked anywhere else.
- **The room split is a heuristic.**
  - On the earlier maps of all six test recordings it agreed 96–98% with hand-drawn outlines.
  - On the current KP_04 map it misses the small bottom-middle room, which ends up shared between neighbours. This happens with or without the wall rule. Look at `report.png`: a wrong split moves walls into the wrong room's count.
  - Room numbers are not consistent between recordings.
  - Opt-in `ROOMS_POCKETS=1` (env; `rooms.split(..., pockets=True)`): fenced floor too narrow for the chair (a bathtub) goes to the room whose box it squares off, instead of the nearest room. On the six test maps the mean outline IoU (best single room per outline) rose from 0.845 to 0.876, none got worse, and the tub went to the bathroom on all six. Off by default until a second home is tested. `scripts/room_tool.sh` passes it through.
- **The coverage rule over-flags.** About half the rooms it flagged on the test recordings were within 3 cm anyway.
- **Coverage misses some pose errors.** Errors shared by every pass, such as KP_04's, are invisible to it. The health incidents point at those instead.
- **Merging is dev-only and tested on one pair.** It has only been run on KP_02 + KP_01, two full drives of the same home standing in for a re-recording. `build_map --run <merged build>` packages a merged map.
