"""Turn measurements into make %, similarity score and the one thing to fix."""
from . import baseline as baselines
from .model import calibrate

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


def top_fix(rows: dict, by_feature: dict, by_channel: dict, baseline: dict) -> dict:
    """Among out-of-window measurements, the one the model says costs the most."""
    outside = [k for k, row in rows.items() if row["delta"] != 0]
    if not outside:
        return {"metric": None, "cue": GOOD[0], "text": GOOD[1]}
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
    return {"metric": worst, "cue": cue, "text": text}


def assess(features: dict, sequence, angle: str, model, baseline: dict) -> dict:
    comparison = baselines.compare(features, angle, baseline)
    mechanics = baselines.compare_mechanics(features, angle, baseline)
    probability, spread = model.predict(features, sequence, angle)
    similarity = round(baselines.similarity(comparison))
    probability = calibrate(probability, similarity, model.info)
    by_feature, by_channel = model.attribute(features, sequence, angle)
    return {
        "make_probability": round(100 * probability),
        "uncertainty": round(100 * spread),
        "similarity": similarity,
        "metrics": comparison,
        "mechanics": mechanics,
        "fix": top_fix({**comparison, **mechanics}, by_feature, by_channel, baseline),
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
