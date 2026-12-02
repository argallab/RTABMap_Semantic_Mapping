"""Settings shared by both pipelines.  Everything here is a deliberate, visible choice; the exporter's own
defaults are unchanged."""

EXPORTER = "/app/build/database_exporter_dev"
DATABASES = "/app/databases"
OUTPUT = "/app/output"

# Exporter switches both pipelines turn on.  Each is off by default in the exporter; delete a line to drop it.
EXPORTER_ENV = {
    # heading from the /wheel_odom twist: keeps in-place turns right through LUCI clock glitches (KP_04, 2026-11-13)
    "WC_ODOM_TWIST_YAW": "1",
    # drop depth scans whose data is older than their stamp after a clock glitch (KP_04 ghost walls, 2026-11-13)
    "WC_STALE_SCANS": "1",
    # wall redraw by side: passages ~3 cm closer to their scanned width on all six test recordings (2026-11-18)
    "WC_THIN_SIDE": "2",
}

# The chair (luci_ws .../awl_navigation/params/nav2_params_custom.yaml footprint).
CHAIR_WIDTH = 0.65          # m
NAV_NARROW = 1.30           # m, Nav2 adaptive inflation narrow_threshold

# Scans: the exporter's camera offset correction (WC_CAMERA_OFFSET_CM default 0, 2 cm), applied the same way here.
SCAN_DX, SCAN_DY = 0.0, 0.02
SCAN_ZLO, SCAN_ZHI = 0.10, 1.00   # the map's wall band

# --- recording check -------------------------------------------------------------------------------------------
# Coverage (measured 2026-11-17 on six recordings with ground truth): walls seen once from inside their room are
# > 3 cm off twice as often as walls seen twice (16 % vs 8 %); a 3rd pass only helps where two disagree, and
# "two passes disagree" did not predict error, so it is not used.
MIN_VISITS = 2              # visits from inside the room a wall face needs
VISIT_GAP_S = 15.0          # sightings of a wall cell more than this apart are separate visits
ROOM_OK_SHARE = 0.70        # a room is fine if >= this share of the walls facing it has MIN_VISITS
WALL_CELL = 0.05            # m, wall cells counted for visits

# Driving tips (per-scan noise vs ground truth, 2026-11-17).  These raise scan noise by ~15-30 %; they are
# advice, not re-record triggers.
FAST = 0.30                 # m/s: scans 1.15x noisier above this
TURN_WHILE_DRIVING = (0.10, 30.0)   # moving faster than m/s while turning faster than deg/s: 1.16x
WALL_FAR = 1.75             # m: walls seen from further than this are 1.21x noisier
TIP_SHARE = 0.33            # tip shown if more than this share of the room's time / sightings is affected

# Health: LUCI clock jumps and wheel_odom encoder discards (in /rosout).  KP_04 lost 15 deg of an in-place
# spin at one; the map build corrects heading (WC_ODOM_TWIST_YAW) and drops stale scans (WC_STALE_SCANS), but
# the room around such an event is worth a look.
STARTUP_S = 20.0            # events this soon after the first node are start-up noise
EVENT_TURN_DEG = 10.0       # the chair turned more than this within +-2 s of the event: heading was at risk
DATA_GAP_S = 2.0            # gaps between map nodes longer than this are reported...
GAP_MOVE_M, GAP_TURN_DEG = 0.30, 20.0   # ...if the chair moved / turned more than this across them (nodes are only
                                        # added when the chair moves, so standing still leaves gaps too)

# Passages (map QA): single-scan widths matched a tape measure within +-3 cm at 5 spots, but the low cameras
# can't see table / sofa tops or window ledges from close by, so next to furniture the scans read too wide.
PASS_DIFF = 0.05            # m, map vs scans difference reported
