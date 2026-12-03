"""Where a mobile robot's base may stand for its arm poses, and how far it may miss: one arm or two, the same code.

Shared by the design workflow (Rhino: RSIKKeyframe, RSIKKeyframeAll, ResolveCollision, CheckIK) and whoever has to judge
a base later, e.g. the execution monitor, where the drive really put the robot.

- `arms`: `Arm`, and which pairs of parts a base can change (`base_groups`).
- `frame`: a base nudged in its ground plane.
- `branch`: one arm followed by Newton's method, and the test that it kept its IK branch.
- `chain`: every chain of IK branches at a base (`chain_table`), from ssik.
- `probe`: `ChainProbe`, one chain at other bases, and what is left there until it fails.
- `tolerance`: how far the drive may miss a base (`certify`), and moving it to where that is more (`raise_margin`).
- `solve`: the ranked solve at a base, the move, the certification, compas_fab's last check.

Nothing here reads a scene. The distances come in as one `World` per pose:

    ready(band) -> the PyBullet client, with that pose's world in it
    distances(base_mm, joints, band) -> {(part, part): signed metres}, below 0: overlap, the robot standing at that base

The design workflow's is `core.process_planning.PoseWorld`, on scaffolding_assembly_core's mirror, so the pairs and the
allowed contacts are the plan check's. Bases are (4, 4) matrices in millimetres, joints {name: radians}, flange targets
compas `Frame`s in metres.
"""

import importlib
import sys


def reload_all() -> None:
    """Load the package's modules again, each after the ones it uses: for a session that keeps them, e.g. Rhino's."""
    for name in ("arms", "frame", "branch", "chain", "tolerance", "probe", "solve"):
        if f"{__name__}.{name}" in sys.modules:
            importlib.reload(sys.modules[f"{__name__}.{name}"])
