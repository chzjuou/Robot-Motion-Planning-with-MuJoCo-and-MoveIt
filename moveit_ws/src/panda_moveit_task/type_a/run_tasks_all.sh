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
CONFIG_DIR="$WORKSPACE/src/panda_moveit_task/type_a/config"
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
    "pick_place|0_pick_place.yaml"
    "pick_place|1_pick_place.yaml"
    "pick_place|2_pick_place.yaml"
    "screw|3_screw.yaml"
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
    "pick_place|28_pick_place.yaml"
    "pick_place|29_pick_place.yaml"
    "pick_place|30_pick_place.yaml"
    "return|31_return.yaml"
    "move|32_move.yaml"
    "rotate|33_rotate.yaml"
    "move|34_move.yaml"
    "move|35_move.yaml"
    "return|36_return.yaml"
    "pick_place|37_pick_place.yaml"
    "pick_place|38_pick_place.yaml"
    "pick_place|39_pick_place.yaml"
    "return|40_return.yaml"
    "screw|41_screw.yaml"
    "return|42_return.yaml"
    "pick_place|43_pick_place.yaml"
    "pick_place|44_pick_place.yaml"
    "regrasp|45_regrasp.yaml"
    "pick_place|46_pick_place.yaml"
    "pick_place|47_pick_place.yaml"
    "move|48_move.yaml"
    "move|49_move.yaml"
    "regrasp|50_regrasp.yaml"
    "push|51_push.yaml"
    "return|52_return.yaml"
    "pick_place|53_pick_place.yaml"
    "pick_place|54_pick_place.yaml"
    "screw|55_screw.yaml"  
    "move|56_move.yaml"
    "return|57_return.yaml"
    "pick_place|58_pick_place.yaml"
    "regrasp|59_regrasp.yaml"
    "move|60_move.yaml"
    "pick_place|61_pick_place.yaml"
    "pick_place|62_pick_place.yaml"
    "move|63_move.yaml"
    "screw|64_screw.yaml"
    "return|65_return.yaml"
    "pick_place|66_pick_place.yaml"
    "return|67_return.yaml"
    "pick_place|68_pick_place.yaml"
    "screw|69_screw.yaml"
    "return|70_return.yaml"
    "pick_place|71_pick_place.yaml"
    "pick_place|72_pick_place.yaml"
    "pick_place|73_pick_place.yaml"
    "screw|74_screw.yaml"
    "regrasp|75_regrasp.yaml"
    "move|76_move.yaml"
    "move|77_move.yaml"
    "push|78_push.yaml"
    "return|79_return.yaml"
    "pick_place|80_pick_place.yaml"
    "push|81_push.yaml"
    "pick_place|82_pick_place.yaml"
    "screw|83_screw.yaml"
    "return|84_return.yaml"
)

# Enter control uses /dev/tty so ROS child processes cannot consume the keystroke.
# First Enter requests pause at the next task boundary; next Enter resumes.
PAUSE_DIR="$(mktemp -d)"
PAUSE_STATE="$PAUSE_DIR/state"
printf 'running\n' > "$PAUSE_STATE"
PAUSE_READER_PID=""
cleanup_pause() {
    if [[ -n "$PAUSE_READER_PID" ]]; then
        kill "$PAUSE_READER_PID" 2>/dev/null || true
        wait "$PAUSE_READER_PID" 2>/dev/null || true
    fi
    rm -rf "$PAUSE_DIR"
}
trap cleanup_pause EXIT

if [[ -r /dev/tty ]]; then
    (
        while IFS= read -r _ < /dev/tty; do
            state="$(cat "$PAUSE_STATE" 2>/dev/null)"
            case "$state" in
                running)
                    printf 'requested\n' > "$PAUSE_STATE"
                    echo '[CONTROL] Pause requested; current task will finish first.' > /dev/tty
                    ;;
                paused)
                    printf 'resume\n' > "$PAUSE_STATE"
                    echo '[CONTROL] Resume requested.' > /dev/tty
                    ;;
                requested)
                    echo '[CONTROL] Pause already requested; wait until task finishes.' > /dev/tty
                    ;;
            esac
        done
    ) &
    PAUSE_READER_PID=$!
    echo '[CONTROL] Enter = pause after current task; Enter again while paused = resume.'
else
    echo '[CONTROL] No interactive terminal; running automatically.'
fi

wait_at_task_boundary() {
    local state
    state="$(cat "$PAUSE_STATE")"
    if [[ "$state" == requested ]]; then
        printf 'paused\n' > "$PAUSE_STATE"
        echo '============================================================'
        echo ' PAUSED BETWEEN TASKS — press Enter to continue'
        echo '============================================================'
        while true; do
            state="$(cat "$PAUSE_STATE")"
            if [[ "$state" == resume ]]; then
                printf 'running\n' > "$PAUSE_STATE"
                echo '[CONTROL] Resuming task sequence.'
                break
            fi
            sleep 0.1
        done
    fi
}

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
    wait_at_task_boundary
    sleep 1
done

echo
echo "============================================================"
echo " ALL TASKS FINISHED"
echo "============================================================"
