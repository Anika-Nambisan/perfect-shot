"""Turn measurements into make %, similarity score and the one thing to fix."""
from . import baseline as baselines
from .metrics import METRIC_KEYS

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
}
GOOD = ("Great form", "Everything is in range. Repeat that shot.")


def reference_rep(angle: str, baseline: dict) -> dict:
    return {k: sum(baseline["windows"][angle][k]) / 2 for k in METRIC_KEYS}


def top_fix(comparison: dict, attribution: dict, baseline: dict) -> dict:
    """Among out-of-window metrics, the one the model says costs the most."""
    outside = [k for k in METRIC_KEYS if comparison[k]["delta"] != 0]
    if not outside:
        return {"metric": None, "cue": GOOD[0], "text": GOOD[1]}
    worst = min(outside, key=lambda k: attribution[k])
    if attribution[worst] >= 0:  # model sees no cost: fall back to the biggest miss
        worst = max(outside, key=lambda k: abs(comparison[k]["delta"]) / baseline["metrics"][k]["tolerance"])
    cue, text = CUES[worst][comparison[worst]["delta"] > 0]
    return {"metric": worst, "cue": cue, "text": text}


def assess(metrics: dict, angle: str, model, baseline: dict) -> dict:
    comparison = baselines.compare(metrics, angle, baseline)
    attribution = model.attribute(metrics, reference_rep(angle, baseline), angle)
    return {
        "make_probability": round(100 * model.predict(metrics, angle)),
        "similarity": round(baselines.similarity(comparison)),
        "metrics": comparison,
        "fix": top_fix(comparison, attribution, baseline),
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
