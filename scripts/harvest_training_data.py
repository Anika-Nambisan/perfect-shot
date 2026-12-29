#!/usr/bin/env python3
"""Collect shooting form from elite NBA and WNBA shooters, keeping the two leagues balanced.

    python scripts/harvest_training_data.py --dry-run                 # show the searches; no network
    python scripts/harvest_training_data.py --search --player "Sue Bird"
    python scripts/harvest_training_data.py --add URL --player "Sue Bird" --label benchmark --start 0:05 --end 0:25 --preview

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

from app import baseline, ingest, realdata  # noqa: E402
from app.metrics import METRIC_KEYS, rep_metrics  # noqa: E402
from app.sequence import rep_sequence  # noqa: E402

ROSTER_PATH = ROOT / "config" / "elite_shooters.json"
OUT_DIR = ROOT / "data" / "harvest"
LEAGUES = ("NBA", "WNBA")
MAX_LEAD = 5  # shots one league may be ahead of the other
MAX_VIDEO_S = 20 * 60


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


def search(pairs, roster: dict, per_query: int) -> list[dict]:
    """Video titles and links only; nothing is downloaded."""
    import yt_dlp

    found, seen = [], set()
    options = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}
    with yt_dlp.YoutubeDL(options) as ydl:
        for player, query in pairs:
            for item in ydl.extract_info(f"ytsearch{per_query}:{query}", download=False).get("entries") or []:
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


def add(args, roster: dict) -> int:
    player = find_player(roster, args.player)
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
        if args.preview:
            return 0
        shots = [(rep_metrics(sequence, r, player["hand"]), rep_sequence(sequence, r, player["hand"])) for r in reps]
    problem = balance_problem(player["league"], len(shots), counts())
    if problem and not args.allow_imbalance:
        print(problem, file=sys.stderr)
        return 2
    record(player, args.label, args.angle, key, shots)
    if not args.no_train:
        from app import model  # imported late: PyTorch is slow to load

        model.train()
        print(f"Retrained; see {model.MODEL_PATH.parent / model.REPORT_NAME}")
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
    parser.add_argument("--label", choices=ingest.LABELS)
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
    found = search(pairs, roster, args.per_query)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "candidates.json").write_text(json.dumps(found, indent=2) + "\n")
    for item in found:
        print(f"[{item['league']:<4}] {item['player']}: {item['title']} ({item['seconds']}s) {item['url']}")
    print(f"\n{len(found)} candidates saved to {OUT_DIR / 'candidates.json'}. Review them before downloading.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
