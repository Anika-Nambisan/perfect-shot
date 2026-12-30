"""Which joints are in range, drifting, or behind the #1 fix. Used to colour the skeleton."""

JOINTS = ("elbow", "knee", "trunk", "arm")
METRIC_JOINT = {
    "elbow_release": "elbow",
    "knee_dip": "knee",
    "knee_lag": "knee",
    "dip_to_release": "knee",  # tempo is coached through the legs
    "alignment": "trunk",
    "sway": "trunk",
    "release_height": "arm",
    "trajectory_angle": "arm",
    "shoulder_release": "arm",
    "hitch": "arm",
}


def joint_status(assessment: dict) -> dict:
    """"good", "drift" or "miss" per joint, from what coach.assess returns."""
    states = dict.fromkeys(JOINTS, "good")
    for key, row in {**assessment["metrics"], **assessment["mechanics"]}.items():
        if row["delta"] != 0 and key in METRIC_JOINT:
            states[METRIC_JOINT[key]] = "drift"
    flaw = METRIC_JOINT.get(assessment["fix"]["metric"])
    if flaw:
        states[flaw] = "miss"
    return states
