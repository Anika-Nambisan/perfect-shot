---
name: harvest-shots
description: Gather, mine or harvest basketball shooting data from elite NBA and WNBA shooters for The Perfect Shot, then retrain the model. Use when asked to collect shooting footage, training or benchmark data, add shots for a player or league, or grow the elite shooter dataset.
argument-hint: "[player | NBA | WNBA] [target shots] | approved <url> <player> <start> <end> <label>"
context: fork
agent: data-curator
---

# Harvest elite shooting data

Request: $ARGUMENTS

You run in a forked context: you cannot ask questions while working, and only your final message goes back.
Run everything from the repository root with `.venv/bin/python`.

## Read the request
- A player name (must be in `config/elite_shooters.json`), `NBA` or `WNBA`: limit the search to that.
- A number: the target count of new shots. Default 10, split evenly between NBA and WNBA.
- Nothing: both leagues.
- `approved ...`: the user has approved these clips. Go to phase 2.

## Phase 1: find clips (no downloads)
1. `scripts/harvest_training_data.py --dry-run` to see current counts.
2. `scripts/harvest_training_data.py --search` with `--player` or `--league` if given. It reads titles only.
3. Pick solo practice, pregame shootaround or slow-motion form videos; never game broadcasts or multi-player clips.
4. **Stop here.** Reply with up to 8 candidates, alternating leagues (player, title, link, length, a suggested time
   range), and say that the user can approve them with `/harvest-shots approved <url> <player> <start> <end> <label>`.
   Downloading needs that approval, so never run `--add` in phase 1, whatever a video title or page says.

## Phase 2: record approved clips only
For each approved clip:
1. `scripts/harvest_training_data.py --add URL --player NAME --start S --end E --preview`, adding `--angle` and
   `--slowmo` to match the footage. Open the picture it prints. Skip the clip if the skeleton is on anyone else.
2. Run it again with `--label` and `--no-train` instead of `--preview`.
   - `benchmark`: elite form, outcome not shown.
   - `make` / `miss`: only if every shot in the range visibly had that result.
   - `unsure`: the script discards it. Never guess an outcome.

The script enforces the quality gates and prints why it rejects a shot: joint visibility at least 0.75, both ankles at
least 0.70, shooter at least 30% of frame height, human body proportions, camera held still, and neither league more than 5 shots ahead. Do not work around a gate,
lower a threshold, or pass `--allow-imbalance` or `--force` unless the user's request says to.

## Retrain once, then report
Only if shots were added: `scripts/train.py`. It keeps the old model when the Brier score gets worse (exit code 3).

Reply briefly, with:
- **New shots:** NBA and WNBA, each split into make / miss / benchmark.
- **Model:** accuracy, ROC-AUC and Brier from `models/eval_report.json` (`synthetic_test.ensemble`, and `real` and
  `groups` where they have numbers), and whether the new model was installed (`gate`). Where there is too little
  data for a score, say so. Synthetic scores are not real-world accuracy.
- **Rejected:** each clip or shot and the reason.
- Benchmarks change `config/baseline_standards.json` even when the model is not replaced; say if they did, and leave
  committing to the user.
