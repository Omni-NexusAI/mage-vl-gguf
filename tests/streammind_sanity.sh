#!/usr/bin/env bash
set -euo pipefail

if (( $# != 6 )); then
    echo "usage: $0 RUNNER BACKBONE MMPROJ EPFE CLASSIFIER VIDEO_MCV" >&2
    exit 2
fi

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
"$1" "$2" "$3" "$4" "$5" "$6" >"$tmp"
python3 - "$tmp" <<'PY'
import json, math, sys
rows = []
for line in open(sys.argv[1]):
    if not line.startswith("{"):
        continue
    record = json.loads(line)
    if "decision" in record:
        rows.append(record)
assert rows, "no StreamMind decisions"
frames = [r["frame"] for r in rows]
assert frames == sorted(set(frames)), "frames are not strictly ordered"
for row in rows:
    assert row["decision"] in {"silent", "speak"}
    assert 0.0 <= row["speak_probability"] <= 1.0
    assert all(math.isfinite(row[k]) for k in ("silent_logit", "speak_logit"))
print(f"PASS StreamMind timestamps={len(rows)} frame_range={frames[0]}..{frames[-1]}")
PY
