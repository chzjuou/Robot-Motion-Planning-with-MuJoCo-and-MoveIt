# WRS Parts Assembly with MuJoCo and MoveIt — Complete Version

This repository provides two complete robotic assembly sequences for the WRS parts assembly tasks using ROS 2 Humble, MoveIt 2, MuJoCo, and two Franka Emika Panda robots.

## 1. Assembly Sequences

Both sequences install the drive pulley first. The difference is the assembly order of the tension pulley and the driven pulley.

| Assembly sequence | First pulley | Second pulley | Third pulley | Total motion steps |
|---|---|---|---|---:|
| Type&nbsp;A&nbsp;(`type_a`) | Drive pulley (駆動プーリ) | Tension pulley (テンションプーリ) | Driven pulley (従動プーリ) | 85 (0–84) |
| Type&nbsp;B&nbsp;(`type_b`) | Drive pulley (駆動プーリ) | Driven pulley (従動プーリ) | Tension pulley (テンションプーリ) | 81 (0–80) |

The two sequences share the same simulation environment and robot motion primitives, with separate execution scripts and YAML configurations.

## 2. Environment Setup and Workspace Build

For software installation and dependencies, refer to the [Task 1 README](https://github.com/chzjuou/Robot-Motion-Planning-with-MuJoCo-and-MoveIt/tree/Task1). FFmpeg is also required for automatic video recording:

```bash
sudo apt install ffmpeg
```

Ensure that the mesh files referenced by `mujoco_pj/wrs.xml` are available in the corresponding directory (`mujoco_pj/wrs/` in the current scene configuration).

After switching to this branch, rebuild the ROS 2 workspace. Run the following from the repository root:

```bash
source /opt/ros/humble/setup.bash
cd moveit_ws
colcon build --symlink-install
source install/setup.bash
```

## 3. Running the Simulation

Open three terminals and navigate to the repository root in each terminal before running the corresponding commands. Keep Terminals 1 and 2 running throughout task execution.

### Terminal 1 — MuJoCo Bridge

```bash
source /opt/ros/humble/setup.bash
source moveit_ws/install/setup.bash

ros2 launch mujoco_moveit_bridge bridge.launch.py \
    scene_xml:="$(pwd)/mujoco_pj/wrs.xml" \
    panda_xml:="$(pwd)/mujoco_pj/panda.xml"
```

### Terminal 2 — MoveIt 2 and RViz

```bash
source /opt/ros/humble/setup.bash
source moveit_ws/install/setup.bash

ros2 launch panda_mujoco_moveit_config moveit_mujoco.launch.py
```

### Terminal 3 — Assembly Execution

Wait until the MuJoCo bridge and MoveIt 2 are ready, then select **one** of the following sequences.

**Type A — Drive → Tension → Driven**

```bash
bash moveit_ws/src/panda_moveit_task/type_a/run_tasks_all.sh
```

**Type B — Drive → Driven → Tension**

```bash
bash moveit_ws/src/panda_moveit_task/type_b/run_tasks_all.sh
```

Restart the simulation from its initial state before executing a different complete sequence.

During execution of `run_tasks_all.sh`, press Enter to request a pause after the current motion step finishes. Press Enter again while paused to resume the sequence.

## 4. Individual Tasks and Subtasks

Each sequence also provides `run_task_1.sh`, `run_task_2.sh`, and seven individual subtask scripts (`run_subtask_1.sh` through `run_subtask_7.sh`).

For example, to execute an individual subtask:

```bash
bash moveit_ws/src/panda_moveit_task/type_a/run_subtask_1.sh
# or
bash moveit_ws/src/panda_moveit_task/type_b/run_subtask_1.sh
```

Individual scripts assume that any required preceding assembly operations have already been completed. Use `run_tasks_all.sh` for the complete assembly sequence.

## 5. Robot Motion Primitives

| Primitive | Description |
|---|---|
| `pick_place` | Pick up, transport, and place a component. |
| `regrasp` | Adjust the grasp or orientation of a component. |
| `screw` | Perform screw manipulation and fastening operations. |
| `move` | Move the robot to a specified target pose. |
| `return` | Return the robot to a designated reference pose. |
| `rotate` | Rotate around an attached component's center axis, detach, and retreat. |
| `push` | Perform contact-aware linear pushing and retreat. |

## 6. Task Configuration

```text
moveit_ws/src/panda_moveit_task/
├── panda_moveit_task/        # Shared motion primitive implementations
├── type_a/
│   ├── config/              # Type A motion parameters (YAML)
│   ├── run_tasks_all.sh
│   ├── run_task_1.sh
│   ├── run_task_2.sh
│   └── run_subtask_1.sh ... run_subtask_7.sh
└── type_b/
    ├── config/              # Type B motion parameters (YAML)
    ├── run_tasks_all.sh
    ├── run_task_1.sh
    ├── run_task_2.sh
    └── run_subtask_1.sh ... run_subtask_7.sh
```

Modify the execution scripts to change the motion sequence and the corresponding YAML files to adjust motion parameters.

## 7. Automatic Video Recording

The execution scripts automatically start and stop MuJoCo video recording through the bridge. The recording is saved at:

```text
~/Videos/mujoco_recording.mp4
```

The video is recorded at 3840 × 2160 (4K) and 30 FPS, using the MuJoCo viewer's camera. Each successful recording replaces the previous video. Rename or copy the video before running another sequence if both recordings are to be retained.
