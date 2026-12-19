#!/usr/bin/env bash

# Locate the workspace relative to this script, not the current directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
WORKSPACE="$SCRIPT_DIR"
while [[ "${WORKSPACE##*/}" != "moveit_ws" ]]; do
    if [[ "$WORKSPACE" == / ]]; then
        echo "ERROR: moveit_ws not found above $SCRIPT_DIR" >&2
        exit 1
    fi
    WORKSPACE="$(dirname -- "$WORKSPACE")"
done
CONFIG_DIR="$WORKSPACE/src/panda_moveit_task/type_b/config"
PACKAGE="panda_moveit_task"

# Reuse current ROS environment; otherwise auto-detect /opt/ros/<distro>.
if ! command -v ros2 >/dev/null 2>&1; then
    ROS_SETUP=""
    for candidate in /opt/ros/*/setup.bash; do
        if [ -f "$candidate" ]; then
            ROS_SETUP="$candidate"
            break
        fi
    done
    if [ -z "$ROS_SETUP" ]; then
        echo "ERROR: ROS2 environment not found."
        exit 1
    fi
    source "$ROS_SETUP"
fi

if [ ! -f "$WORKSPACE/install/setup.bash" ]; then
    echo "ERROR: $WORKSPACE/install/setup.bash not found. Build workspace first."
    exit 1
fi
source "$WORKSPACE/install/setup.bash"

# One fixed orientation reference for the complete task sequence.
# IMPORTANT: the bridge creates/overwrites this file at BRIDGE STARTUP.
# run_tasks_all.sh must NEVER delete it and must NEVER recapture Q0.
export PANDA_TASK_ORIENTATION_REFERENCE="/tmp/panda_task_initial_orientation.json"

echo "Using BRIDGE-START GLOBAL Q0: $PANDA_TASK_ORIENTATION_REFERENCE"

if [ ! -f "$PANDA_TASK_ORIENTATION_REFERENCE" ]; then
    echo "ERROR: Global Q0 reference does not exist."
    echo "Start/restart the MuJoCo bridge first, then run this script."
    exit 1
fi

# Validate that the bridge-created reference has the expected orientation-only schema.
python3 - "$PANDA_TASK_ORIENTATION_REFERENCE" <<'PY_Q0_CHECK'
import json
import math
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

q = [float(data[k]) for k in ("qx", "qy", "qz", "qw")]
n = math.sqrt(sum(v*v for v in q))
if n <= 1e-12:
    raise SystemExit("ERROR: bridge Q0 quaternion is zero/invalid")

q = [v/n for v in q]
print("BRIDGE-START GLOBAL Q0 =", q)
print("Reference file =", path)
PY_Q0_CHECK

if [ $? -ne 0 ]; then
    echo "ERROR: Invalid bridge-start GLOBAL Q0 reference."
    echo "Restart the MuJoCo bridge to regenerate it."
    exit 1
fi

TASKS=(    
    "pick_place|4_pick_place.yaml"
    "regrasp|5_regrasp.yaml"
    "pick_place|6_pick_place.yaml"
    "pick_place|7_pick_place.yaml"
    "screw|8_screw.yaml"
    "return|9_return.yaml"
    "pick_place|10_pick_place.yaml"
    "pick_place|11_pick_place.yaml"
    "screw|12_screw.yaml"
    "return|13_return.yaml"
    "move|14_move.yaml"
    "pick_place|15_pick_place.yaml"
    "regrasp|16_regrasp.yaml"
    "move|17_move.yaml"
    "move|18_move.yaml"
    "screw|19_screw.yaml"
    "return|20_return.yaml"
    "move|21_move.yaml"
    "pick_place|22_pick_place.yaml"
    "regrasp|23_regrasp.yaml"
    "move|24_move.yaml"
    "move|25_move.yaml"
    "screw|26_screw.yaml"
    "return|27_return.yaml"
)

echo "============================================================"
echo " AUTOMATIC TASK SEQUENCE"
echo "============================================================"

# Record the entire sequence through the MuJoCo bridge.
record_video() {
    local reply
    if ! reply=$(timeout 45s ros2 service call /mujoco/record_video \
        std_srvs/srv/SetBool "{data: $1}" 2>&1); then
        printf '%s\n' "$reply" >&2
        return 1
    fi
    printf '%s\n' "$reply"
    grep -Eq 'success=(True|true)|success:[[:space:]]*(True|true)' <<< "$reply"
}

RECORDING_REQUESTED=0
cleanup_recording() {
    local status=$?
    trap - EXIT
    trap '' INT TERM
    if [[ "$RECORDING_REQUESTED" == 1 ]]; then
        if ! record_video false; then
            echo 'ERROR: Could not confirm video save.' >&2
            if [[ "$status" == 0 ]]; then status=1; fi
        fi
    fi
    if declare -F cleanup_pause >/dev/null; then cleanup_pause; fi
    exit "$status"
}
trap cleanup_recording EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
RECORDING_REQUESTED=1
if ! record_video true; then
    echo 'ERROR: Could not start recording. Check the MuJoCo bridge.' >&2
    exit 1
fi

for ROW in "${TASKS[@]}"; do
    EXECUTABLE="${ROW%%|*}"
    YAML_NAME="${ROW#*|}"
    YAML="$CONFIG_DIR/$YAML_NAME"
    INSTANCE="${YAML_NAME%.*}"

    echo
    echo "============================================================"
    echo " START $INSTANCE"
    echo " executable: $EXECUTABLE"
    echo " yaml:       $YAML_NAME"
    echo "============================================================"

    if [ ! -f "$YAML" ]; then
        echo "ERROR: YAML not found: $YAML"
        exit 1
    fi

    if ! ros2 pkg executables "$PACKAGE" | grep -q "^$PACKAGE $EXECUTABLE$"; then
        echo "ERROR: executable not found: $PACKAGE $EXECUTABLE"
        echo "Rebuild the package and source install/setup.bash."
        exit 1
    fi

    ros2 run "$PACKAGE" "$EXECUTABLE" --ros-args --params-file "$YAML"
    STATUS=$?

    if [ $STATUS -ne 0 ]; then
        echo "ERROR: $INSTANCE failed with exit code $STATUS"
        echo "Stopping remaining tasks."
        exit $STATUS
    fi

    echo "FINISHED $INSTANCE"
    sleep 1
done

echo
echo "============================================================"
echo " ALL TASKS FINISHED"
echo "============================================================"
