"""
The monitor's base planner: whether a robot base can drive from one floor pose to another, and how.

Copied from husky-assembly-teleop (each file names its source and commit) and kept close to it, so it can be re-synced.

- `lattice.plan_drive`: plan a path in a synced `world.PlanningWorld`.
- ! No ROS, viser or monitor code: only numpy, scipy, pybullet and `scaffolding_assembly_core`.
- ! crl_husky is optional and used only by `follow`, for where the follower drives a move and a path found: without
  it the search is geometry only, and the caller must say so (`DriveIn.followed`).
- ! Import the modules you need: this file imports nothing, so the package costs nothing until used.
"""
