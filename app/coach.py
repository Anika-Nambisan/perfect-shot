"""Turn measurements into make %, similarity score and the one thing to fix."""
from . import baseline as baselines
from .model import calibrate
from .synthetic import MISS_RULE

# (spoken cue, full coaching line) for a value below / above its window.
CUES = {
    "elbow_release": (("Extend your elbow", "Extend your elbow fully and hold the follow-through."),
                      ("Relax your elbow", "Finish smoothly without snapping the elbow locked.")),
    "knee_dip": (("Shallower dip", "Don't sink so low; shorten your dip."),
                 ("Bend your knees", "Bend your knees more so your legs power the shot.")),
    "alignment": (("Square up", "Turn your shoulders and hips together."),
                  ("Square up", "Turn your shoulders and hips together toward the rim.")),
    "release_height": (("Release higher", "Release higher; finish with your arm up."),
                       ("Don't overreach", "Stay balanced; don't stretch past your natural release.")),
    "dip_to_release": (("Slow down", "Slow down slightly and let your legs lead."),
                       ("Quicker release", "Go up in one motion; don't pause at your set point.")),
    "trajectory_angle": (("Shoot it up", "Push up through the ball; your release path is flat."),
                         ("Follow through", "Push toward the rim, not straight up.")),
    "knee_lag": (("Legs first", "Start your legs before your arm."),
                 ("Use your legs", "Flow from your legs into the release; don't let the leg power die.")),
    "sway": (("Stay balanced", "Go straight up and land where you started."),
             ("Stay balanced", "Go straight up; you're drifting sideways.")),
    "shoulder_release": (("Elbow up", "Finish with your elbow higher."),
                         ("Shoot forward", "Release out toward the rim, not back over your head.")),
    "hitch": (("One motion", "Keep the ball moving in one smooth motion."),
              ("One motion", "Your arm stalls on the way up; make it one smooth motion.")),
}
GOOD = ("Great form", "Everything is in range. Repeat that shot.")
# Which measurements each sequence channel's attribution counts towards.
CHANNEL_METRICS = {"elbow": ("elbow_release", "hitch"), "knee": ("knee_dip",),
                   "shoulder": ("shoulder_release",), "wrist_height": ("release_height",)}


MIN_MODE_SHARE = 0.45   # the likeliest miss type must stand out from an even third
MODE_EVIDENCE = 0.5     # and rest on a delta at least this share of the rep's largest (in tolerances)
MISS_NOTES = {"short": "This pattern tends to come up short.", "flat": "This pattern tends to miss flat.",
              "off_line": "This pattern tends to miss off line."}
SHORT_HOLD_S = 0.2      # follow-through dropped sooner than this
FORWARD_PUSH = 0.3      # drive ratio (up / forward wrist speed) below this is mostly forward
HOLD_IT = ("Hold it", "Your angles are in range; hold your follow-through a beat longer.")


def _mode_metrics(rows: dict, mode: str, baseline: dict) -> list[str]:
    """Out-of-window measurements, on the side that the rule ties to this miss type, large enough to cite."""
    info = {**baseline["metrics"], **baseline["mechanics"]}
    size = {k: abs(row["delta"]) / info[k]["tolerance"] for k, row in rows.items() if row["delta"] != 0}
    return [k for k in size if k in MISS_RULE[mode] and MISS_RULE[mode][k][0] * rows[k]["delta"] >= 0
            and size[k] >= MODE_EVIDENCE * max(size.values())]


def miss_mode_to_show(chances: dict | None, rows: dict, baseline: dict) -> str | None:
    """The likeliest miss type, or None unless it stands out and the measured deltas support it."""
    if not chances:
        return None
    mode = max(chances, key=chances.get)
    return mode if chances[mode] >= MIN_MODE_SHARE and _mode_metrics(rows, mode, baseline) else None


def top_fix(rows: dict, by_feature: dict, by_channel: dict, baseline: dict, mode: str | None = None,
            features: dict | None = None) -> dict:
    """Among out-of-window measurements, the one the model says costs the most.

    With a miss type (from miss_mode_to_show), the choice is among the measurements that lead to it.
    """
    features = features or {}
    hold, drive = (features.get(k, float("nan")) for k in ("follow_through_hold", "drive_ratio"))
    outside = [k for k, row in rows.items() if row["delta"] != 0]
    if not outside:
        cue, text = HOLD_IT if hold < SHORT_HOLD_S else GOOD
        return {"metric": None, "cue": cue, "text": text}
    if mode:
        outside = _mode_metrics(rows, mode, baseline) or outside
    cost = {k: by_feature.get(k, 0.0) for k in outside}
    for channel, keys in CHANNEL_METRICS.items():
        for key in keys:
            if key in cost:
                cost[key] += by_channel[channel] / len(keys)
    worst = min(outside, key=cost.get)
    if cost[worst] >= 0:  # model sees no cost: fall back to the biggest miss
        info = {**baseline["metrics"], **baseline["mechanics"]}
        worst = max(outside, key=lambda k: abs(rows[k]["delta"]) / info[k]["tolerance"])
    cue, text = CUES[worst][rows[worst]["delta"] > 0]
    if mode:
        text += " " + MISS_NOTES[mode]
    if hold < SHORT_HOLD_S and worst in ("elbow_release", "shoulder_release", "release_height"):
        text += " Hold the follow-through; it dropped early."
    if drive < FORWARD_PUSH and worst == "trajectory_angle":
        text += " Your wrist is moving more forward than up at release."
    return {"metric": worst, "cue": cue, "text": text}


def assess(features: dict, sequence, angle: str, model, baseline: dict) -> dict:
    comparison = baselines.compare(features, angle, baseline)
    mechanics = baselines.compare_mechanics(features, angle, baseline)
    probability, spread = model.predict(features, sequence, angle)
    similarity = round(baselines.similarity(comparison))
    # My Baseline moves the Form Score and coaching, never the make estimate, which keeps the pro windows.
    pro = baselines.compare(features, angle, {**baseline, "windows": baseline.get("pro_windows", baseline["windows"])})
    probability = calibrate(probability, round(baselines.similarity(pro)), model.info)
    by_feature, by_channel = model.attribute(features, sequence, angle)
    rows = {**comparison, **mechanics}
    chances = model.predict_modes(features, sequence, angle)
    mode = miss_mode_to_show(chances, rows, baseline)
    return {
        "miss_modes": None if chances is None else {k: round(v, 3) for k, v in chances.items()},
        "miss_mode": mode,
        "make_probability": round(100 * probability),
        "uncertainty": round(100 * spread),
        "similarity": similarity,
        "targets": "mine" if angle in baseline.get("sources", {}) else "pro",
        "metrics": comparison,
        "mechanics": mechanics,
        "fix": top_fix(rows, by_feature, by_channel, baseline, mode, features),
    }


def recurring_flaw(assessments: list[dict]) -> dict | None:
    """The most frequent #1 fix across a session."""
    flaws = [a["fix"] for a in assessments if a["fix"]["metric"]]
    if not flaws:
        return None
    keys = [f["metric"] for f in flaws]
    worst = max(dict.fromkeys(keys), key=keys.count)
    fix = next(f for f in flaws if f["metric"] == worst)
    return {**fix, "count": keys.count(worst), "total": len(assessments)}
