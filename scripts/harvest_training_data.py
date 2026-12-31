#!/usr/bin/env python3
"""Collect shooting form from elite NBA and WNBA shooters, keeping the two leagues balanced.

    python scripts/harvest_training_data.py --dry-run                 # show the searches; no network
    python scripts/harvest_training_data.py --search --player "Sue Bird"
    python scripts/harvest_training_data.py --add URL --player "Sue Bird" --label benchmark --start 5 --end 25 --preview

--search only reads video titles. --add downloads that clip; --preview saves a picture of what
was tracked and nothing else. Drop --preview once the picture shows the right person.
"""
import argparse
import hashlib
import itertools
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import baseline, ingest, realdata, youtube  # noqa: E402
from app.metrics import METRIC_KEYS, rep_metrics  # noqa: E402
from app.sequence import rep_sequence  # noqa: E402

ROSTER_PATH = ROOT / "config" / "elite_shooters.json"
OUT_DIR = ROOT / "data" / "harvest"
LEAGUES = ("NBA", "WNBA")
MAX_LEAD = 5  # shots one league may be ahead of the other
MAX_VIDEO_S = 20 * 60
MIN_SHOT_VISIBILITY = 0.75
MIN_HEIGHT = 0.30      # head to floor, as a share of frame height
NOSE_TO_ANKLE = 0.87   # that span as a share of standing height
MIN_ANKLE_VISIBILITY = 0.70
# Adult proportions with room for perspective and a bent dip. Torso is shoulders to hips; leg is hip-knee-ankle.
TORSO_OF_HEIGHT = (0.18, 0.45)
LEG_OF_HEIGHT = (0.30, 0.70)
LEG_OF_TORSO = (1.0, 2.4)
MAX_STEP = 0.01        # camera shift (share of width) or zoom between samples
MAX_DRIFT = 0.04       # total camera shift across one shot


def load_roster(path: Path = ROSTER_PATH) -> dict:
    return json.loads(path.read_text())


def find_player(roster: dict, name: str) -> dict:
    for player in roster["players"]:
        if player["name"].lower() == name.strip().lower():
            return player
    raise SystemExit(f"{name!r} is not in {ROSTER_PATH.name}")


def counts(folder: Path = realdata.REAL_DIR) -> dict:
    shots = realdata.load(folder)
    leagues = [] if shots is None else list(shots["leagues"])
    return {league: leagues.count(league) for league in (*LEAGUES, "user")}


def queries(roster: dict, league=None, player=None) -> list[tuple[dict, str]]:
    """One (player, search) pair each, alternating leagues so a partial run stays balanced."""
    chosen = [find_player(roster, player)] if player else [
        p for p in roster["players"] if league in (None, p["league"])]
    by_league = [[p for p in chosen if p["league"] == name] for name in LEAGUES]
    order = [p for pair in itertools.zip_longest(*by_league) for p in pair if p]
    return [(p, template.format(name=p["name"])) for template in roster["queries"] for p in order]


def unwanted(title: str, roster: dict) -> str | None:
    """The word that suggests game footage rather than one person practising."""
    for word in roster["reject_title_words"]:
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", title, re.IGNORECASE):
            return word
    return None


def balance_problem(league: str, adding: int, have: dict) -> str | None:
    other = LEAGUES[1 - LEAGUES.index(league)]
    lead = have[league] + adding - have[other]
    if have[league] >= have[other] and have[league] and lead > MAX_LEAD:
        return (f"{league} would lead {other} by {lead} shots ({have[league]} + {adding} vs {have[other]}). "
                f"Harvest {other} next, or pass --allow-imbalance.")
    return None


def camera_motion(frames: list, person_boxes: list) -> str | None:
    """Follow background features between sampled frames; None means the camera held still."""
    import cv2
    import numpy as np

    total = np.zeros(2)
    for before, after, box in zip(frames, frames[1:], person_boxes):
        height, width = before.shape[:2]
        mask = np.full((height, width), 255, np.uint8)
        x0, y0, x1, y1 = box
        mask[int(max(y0 - 0.05, 0) * height):int(min(y1 + 0.05, 1) * height),
             int(max(x0 - 0.05, 0) * width):int(min(x1 + 0.05, 1) * width)] = 0  # ignore the shooter
        gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (before, after)]
        points = cv2.goodFeaturesToTrack(gray[0], 200, 0.01, 8, mask=mask)
        if points is None or len(points) < 12:
            return "could not confirm the camera was still (plain background)"
        moved, status, _ = cv2.calcOpticalFlowPyrLK(gray[0], gray[1], points, None)
        keep = status.ravel() == 1
        matrix = cv2.estimateAffinePartial2D(points[keep], moved[keep])[0] if keep.sum() >= 12 else None
        if matrix is None:
            return "camera moved or the shot was cut"
        centre = np.array([width / 2, height / 2])
        shift = (matrix[:, :2] @ centre + matrix[:, 2] - centre) / width
        total += shift
        if np.linalg.norm(shift) > MAX_STEP or abs(np.hypot(*matrix[0, :2]) - 1) > MAX_STEP:
            return "camera moved or zoomed"
    return "camera drifted" if np.linalg.norm(total) > MAX_DRIFT else None


def anatomy_problem(sequence, span: slice, height: float) -> str | None:
    """Catch skeletons that are not a whole person: cropped close-ups, or joints strung across the background."""
    import numpy as np

    ankles = float(np.median(sequence.vis[span, 27:29], axis=0).min())
    if ankles < MIN_ANKLE_VISIBILITY:
        return f"an ankle is only {ankles:.2f} visible (need {MIN_ANKLE_VISIBILITY:.2f})"
    points = sequence.image[span] * [sequence.aspect, 1.0]  # both axes in frame heights
    torso = np.linalg.norm(points[:, [11, 12]].mean(1) - points[:, [23, 24]].mean(1), axis=-1)
    bone = lambda a, b: np.linalg.norm(points[:, a] - points[:, b], axis=-1)
    leg = (bone(23, 25) + bone(25, 27) + bone(24, 26) + bone(26, 28)) / 2
    torso, leg = float(np.median(torso)), float(np.median(leg))
    for name, value, (low, high) in (("torso to height", torso / height, TORSO_OF_HEIGHT),
                                     ("leg to height", leg / height, LEG_OF_HEIGHT),
                                     ("leg to torso", leg / max(torso, 1e-6), LEG_OF_TORSO)):
        if not low <= value <= high:
            return f"body proportions are not human: {name} is {value:.2f} (expected {low} to {high})"
    return None


def quality_problem(sequence, rep, visibility: float, frames: dict) -> str | None:
    """Why a detected shot is not good enough to learn from. frames: index -> picture."""
    import numpy as np

    if visibility < MIN_SHOT_VISIBILITY:
        return f"joints only {visibility:.2f} visible (need {MIN_SHOT_VISIBILITY})"
    span = slice(rep.dip, rep.release + 1)
    height = float(np.median(sequence.image[span, 27:29, 1].max(1) - sequence.image[span, 0, 1])) / NOSE_TO_ANKLE
    if height < MIN_HEIGHT:
        return f"shooter fills {height:.0%} of the frame height (need {MIN_HEIGHT:.0%})"
    problem = anatomy_problem(sequence, span, height)
    if problem:
        return problem
    picked = sorted(frames)
    boxes = []
    for i in picked:
        seen = sequence.image[i][sequence.vis[i] > 0.5]
        boxes.append((*seen.min(0), *seen.max(0)) if len(seen) else (0, 0, 0, 0))
    return camera_motion([frames[i] for i in picked], boxes)


def shot_frames(video, start, end, sequence, reps) -> list[dict]:
    """A few pictures around each shot, about 0.2 s apart, for the camera check."""
    from app.pose import read_frames

    wanted = []
    for rep in reps:
        inside = [i for i, t in enumerate(sequence.t) if rep.t_dip - 0.5 <= t <= rep.t_release + 0.3]
        step = max(round(0.2 / max(float(sequence.t[1] - sequence.t[0]), 1e-3)), 1)
        wanted.append(set(inside[::step]))
    everything = set().union(*wanted)
    pictures = {i: frame for i, (_, frame) in enumerate(read_frames(video, start, end)) if i in everything}
    return [{i: pictures[i] for i in indices if i in pictures} for indices in wanted]


def search(pairs, roster: dict, per_query: int) -> list[dict]:
    """Video titles and links only; nothing is downloaded."""
    found, seen = [], set()
    options = {**ingest.NETWORK_OPTIONS, "quiet": True, "no_warnings": True, "extract_flat": True,
               "skip_download": True}

    def results(query):
        return youtube.run(options, lambda ydl: ydl.extract_info(f"ytsearch{per_query}:{query}", download=False))

    for player, query in pairs:
        for item in results(query).get("entries") or []:
            title, url = item.get("title") or "", item.get("url") or ""
            surname = player["name"].split()[-1].lower()
            if (url in seen or surname not in title.lower() or unwanted(title, roster)
                    or (item.get("duration") or 0) > MAX_VIDEO_S):
                continue
            seen.add(url)
            found.append({"player": player["name"], "league": player["league"], "title": title,
                          "url": url, "seconds": item.get("duration")})
    return found


def contact_sheet(video, start, end, sequence, reps, hand: str, path: Path) -> None:
    """The release frame of each detected shot with the tracked skeleton, for a human to check."""
    import cv2
    import numpy as np

    from app import overlay
    from app.events import signals
    from app.pose import read_frames

    sig, labels = signals(sequence, hand), overlay.phases(sequence, reps, hand)
    wanted = {rep.release: number for number, rep in enumerate(reps[:6], 1)}
    tiles = []
    for i, (_, frame) in enumerate(read_frames(video, start, end)):
        if i in wanted:
            drawn = overlay.annotate(frame, sequence, i, hand, sig, labels[i], wanted[i])
            tiles.append(cv2.resize(drawn, (round(drawn.shape[1] * 480 / drawn.shape[0]), 480)))
    if tiles:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.hstack(tiles))


def record(player: dict, label: str, angle: str, key: str, shots: list, folder: Path = realdata.REAL_DIR,
           baseline_path: Path = baseline.BASELINE_PATH) -> None:
    """Tag and store the shots; benchmarks also move the target windows."""
    standards = baseline.load(baseline_path)
    for angles in standards["benchmarks"].values():
        angles.pop(key, None)  # a clip that was relabelled must not stay a benchmark
    if label == "benchmark":
        measured = [{**{k: features[k] for k in METRIC_KEYS}, "league": player["league"]} for features, _ in shots]
        standards = baseline.add_benchmark(standards, angle, key, measured)
    baseline.save(standards, baseline_path)
    realdata.save(key, [label] * len(shots), angle, shots, folder,
                  player=player["name"], league=player["league"])


def rejected_note(args, player: dict, reason: str) -> None:
    print(f"  rejected {reason}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "rejected.jsonl", "a") as log:
        log.write(json.dumps({"player": player["name"], "url": args.add, "reason": reason}) + "\n")


def add(args, roster: dict) -> int:
    player = find_player(roster, args.player)
    if args.label == "unsure":
        print("Discarded: the outcome is unsure, so nothing was downloaded or saved.")
        return 0
    if not args.label and not args.preview:
        raise SystemExit("--add needs --label (or --preview to look first)")
    with tempfile.TemporaryDirectory() as tmp:
        video, start, end, sequence, reps, rejected = ingest.analyze_source(
            args.add, Path(tmp), player["hand"], args.start, args.end, args.slowmo)
        print(f"{player['name']} ({player['league']}, {player['hand']}-handed): "
              f"{len(reps)} shot(s), {len(rejected)} rejected")
        for item in rejected:
            print(f"  rejected at {item.time:.1f}s: {item.reason}")
        if not reps:
            return 1
        key = f"{args.add}|{args.start}|{args.end}|{player['hand']}"
        sheet = OUT_DIR / f"{hashlib.sha1(key.encode()).hexdigest()[:12]}.jpg"
        contact_sheet(video, start, end, sequence, reps, player["hand"], sheet)
        print(f"Check the skeleton is on {player['name']}: {sheet}")
        measured = [(rep_metrics(sequence, r, player["hand"]), rep_sequence(sequence, r, player["hand"])) for r in reps]
        shots = []
        for rep, shot, pictures in zip(reps, measured, shot_frames(video, start, end, sequence, reps)):
            reason = quality_problem(sequence, rep, shot[0]["visibility"], pictures)
            if reason:
                rejected_note(args, player, f"shot at {rep.t_release:.1f}s: {reason}")
            else:
                shots.append(shot)
        print(f"{len(shots)} of {len(reps)} shot(s) passed the quality gates")
        if args.preview:
            return 0
        if not shots:
            return 1
    problem = balance_problem(player["league"], len(shots), counts())
    if problem and not args.allow_imbalance:
        print(problem, file=sys.stderr)
        return 2
    record(player, args.label, args.angle, key, shots)
    print(f"Added: {player['league']} {args.label} {len(shots)}")
    if not args.no_train:
        from app import model  # imported late: PyTorch is slow to load

        accepted, report = model.gated_train()
        print("Retrained model installed" if accepted else f"Model unchanged: {report['gate']['problems']}")
    print(f"Shots so far: {counts()}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="print the searches without going online")
    action.add_argument("--search", action="store_true", help="list candidate videos (titles only)")
    action.add_argument("--add", metavar="URL", help="download one clip and record its shots")
    parser.add_argument("--player")
    parser.add_argument("--league", choices=LEAGUES)
    parser.add_argument("--per-query", type=int, default=3)
    parser.add_argument("--label", choices=(*ingest.LABELS, "unsure"), help="unsure is discarded")
    parser.add_argument("--start", help="seconds or M:SS")
    parser.add_argument("--end", help="seconds or M:SS")
    parser.add_argument("--angle", default="45", choices=baseline.ANGLES)
    parser.add_argument("--slowmo", type=float, default=1.0, help="4 if the footage is 4x slow motion")
    parser.add_argument("--preview", action="store_true", help="show what was tracked; save nothing")
    parser.add_argument("--no-train", action="store_true")
    parser.add_argument("--allow-imbalance", action="store_true")
    args = parser.parse_args(argv)
    roster = load_roster()

    if args.add:
        if not args.player:
            parser.error("--add needs --player")
        if args.slowmo <= 0:
            parser.error("--slowmo must be positive")
        try:
            return add(args, roster)
        except Exception as error:  # yt-dlp and OpenCV raise many types
            print(f"Harvest failed: {error}", file=sys.stderr)
            return 1
    pairs = queries(roster, args.league, args.player)
    if args.dry_run:
        for player, query in pairs:
            print(f"[{player['league']:<4}] {query}")
        by_league = {name: sum(p["league"] == name for p, _ in pairs) for name in LEAGUES}
        print(f"\n{len(pairs)} searches: {by_league}. Shots stored: {counts()}. Nothing was contacted.")
        return 0
    try:
        found = search(pairs, roster, args.per_query)
    except youtube.YouTubeError as error:
        print(f"Search failed: {error}", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "candidates.json").write_text(json.dumps(found, indent=2) + "\n")
    for item in found:
        print(f"[{item['league']:<4}] {item['player']}: {item['title']} ({item['seconds']}s) {item['url']}")
    print(f"\n{len(found)} candidates saved to {OUT_DIR / 'candidates.json'}. Review them before downloading.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
