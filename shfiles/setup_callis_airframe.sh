#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CALLIS_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
if [[ $# -ne 1 ]]; then
  printf 'usage: %s /path/to/PX4-Autopilot-v1.14.4\n' "$0" >&2
  exit 2
fi

PX4_ROOT="$(cd -- "$1" 2>/dev/null && pwd -P)" || {
  printf 'error: PX4 work tree does not exist: %s\n' "$1" >&2
  exit 2
}
PX4_VERSION="$(git -C "$PX4_ROOT" describe --tags --exact-match HEAD 2>/dev/null || true)"
if [[ "$PX4_VERSION" != "v1.14.4" ]]; then
  printf 'error: expected PX4 v1.14.4, found %s in %s\n' "${PX4_VERSION:-untagged revision}" "$PX4_ROOT" >&2
  exit 2
fi

AIRFRAME_NAME=10060_gazebo-classic_callis
PX4_AIRFRAMES="$PX4_ROOT/ROMFS/px4fmu_common/init.d-posix/airframes"
PX4_CMAKE="$PX4_AIRFRAMES/CMakeLists.txt"
SOURCE_AIRFRAME="$CALLIS_ROOT/catkin_ws/src/callis_sim/px4/$AIRFRAME_NAME"
test -d "$PX4_AIRFRAMES" && test -f "$PX4_CMAKE" && test -f "$SOURCE_AIRFRAME" || {
  printf 'error: expected PX4 airframe source tree under %s\n' "$PX4_ROOT" >&2
  exit 2
}

python3 - "$PX4_AIRFRAMES" "$PX4_CMAKE" "$SOURCE_AIRFRAME" "$AIRFRAME_NAME" <<'PY'
from pathlib import Path
import re
import sys

airframes = Path(sys.argv[1])
cmake = Path(sys.argv[2])
source = Path(sys.argv[3])
name = sys.argv[4]
target = airframes / name
managed_marker = f"# CALLIS_MANAGED_AIRFRAME: {name}"

conflicts = sorted(path.name for path in airframes.glob("10060_*") if path.name != name)
if conflicts:
    raise SystemExit("ID 10060 is already assigned to another airframe: " + ", ".join(conflicts))
source_text = source.read_text(encoding="utf-8")
target_text = target.read_text(encoding="utf-8") if target.exists() else None
if target_text is not None and target_text != source_text and managed_marker not in target_text:
    raise SystemExit(f"refusing to overwrite unmanaged airframe file: {target}")

cmake_text = cmake.read_text(encoding="utf-8")
registered = re.findall(r"(?m)^[ \t]*(10060_[^ \t#]+)[ \t]*$", cmake_text)
wrong = [entry for entry in registered if entry != name]
if wrong:
    raise SystemExit("ID 10060 is already registered to another airframe: " + ", ".join(wrong))
if len(registered) > 1:
    raise SystemExit("ID 10060 has multiple registrations in " + str(cmake))

if target_text != source_text:
    target.write_text(source_text, encoding="utf-8")
if not registered:
    marker = re.compile(r"(?m)^([ \t]*10018_gazebo-classic_iris_foggy_lidar[ \t]*)$")
    updated, count = marker.subn(r"\1\n\t" + name, cmake_text, count=1)
    if count != 1:
        raise SystemExit("could not find the expected airframe registration anchor in " + str(cmake))
    cmake.write_text(updated, encoding="utf-8")
PY

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
OVERRIDE="$TMP_DIR/px4-volume.yaml"
python3 - "$PX4_ROOT" "$OVERRIDE" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
override = Path(sys.argv[2])
override.write_text(
    "services:\n"
    "  dev:\n"
    "    volumes:\n"
    "      - type: bind\n"
    f"        source: {json.dumps(str(root))}\n"
    "        target: /workspace/px4\n",
    encoding="utf-8",
)
PY

docker compose \
  -f "$CALLIS_ROOT/docker/compose.yaml" \
  -f "$OVERRIDE" \
  run --build --rm dev bash -lc '
    set -euo pipefail
    cd /workspace/px4
    make px4_sitl_default
    test -f build/px4_sitl_default/etc/init.d-posix/airframes/10060_gazebo-classic_callis
  '

printf 'Installed and built %s in %s\n' "$AIRFRAME_NAME" "$PX4_ROOT"
