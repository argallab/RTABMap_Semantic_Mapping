# Frozen pipeline v1 (source sha256 2a1c38ba5275)

The frozen `database_exporter` used for every `*_frozen` build up to 2026-11-29: 15 builds, the cross-participant comparison standard until then.
It was replaced on 2026-11-30 by the dev pipeline at its defaults, with camera labels off.

- This copy is the working-tree version, which was never committed. Git HEAD has an older one (076f239050cf).
- It differs from HEAD only in comments and in reading `/tf` only from bags; bag detections are off.

To rebuild old frozen maps:
1. Copy these files back to `src/` and `include/`.
2. Rebuild `database_exporter`.
