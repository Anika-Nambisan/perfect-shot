# The Perfect Shot

[![CI](https://github.com/Anika-Nambisan/perfect-shot/actions/workflows/ci.yml/badge.svg)](https://github.com/Anika-Nambisan/perfect-shot/actions/workflows/ci.yml)

Mobile-first basketball shooting-form analyzer. See [ARCHITECTURE.md](ARCHITECTURE.md) for how it works.

## Run with Docker
```bash
docker build -t perfect-shot . && docker run --rm -p 8000:8000 perfect-shot
```
Then open http://localhost:8000. The container is set up for a public portfolio: YouTube import and retraining are
both **off** (`PERFECT_SHOT_YOUTUBE=0`, `PERFECT_SHOT_TRAINING=0`; pass `-e ...=1` to turn one on). Phones need https
for the camera, so put it behind a host or proxy that provides it. There is no login.

## Setup
Developed on macOS (Apple silicon) with Python 3.15.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
npm install    # the pose library that live mode runs in the browser
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
curl -L -o models/efficientdet_lite0.tflite https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/latest/efficientdet_lite0.tflite
```

## Run
```bash
.venv/bin/uvicorn app.main:app --port 8000
```
The model trains itself on first use, which takes about a minute.

In Slump-Buster mode, a video file is analysed in the browser and never uploaded, unless the browser cannot read it.
In Slump-Buster, tap your numbered box in the preview (use **Seek frame** to find a clear moment) if other people are in view, and mark each shot **Make**, **Miss** or
**Skip** at the bottom of the results. Each label retrains the model in the background.

## Use it on your phone (live Rep-Counter)
Phones only allow camera access over https, so run this on a computer on the same Wi-Fi:

```bash
.venv/bin/python scripts/serve_https.py
```
It prints an address like `https://192.168.1.20:8443`. Open it on the phone. The certificate is one you made
yourself, so the browser warns you: choose to continue to the site (Safari: Show Details, then "visit this website").
There is no login, so only run it on a network you trust. Outdoor courts often have no Wi-Fi; a phone hotspot that
your laptop joins works too.

Stand the phone upright with the selfie camera facing you, tap **Start Session**, allow the camera, and walk back during the
countdown. For the 90° Side (Preferred) view, first tap the left and right edges of the rim on screen. Turn the ringer and volume
up so you can hear the coach.

## Ingest clips
```bash
.venv/bin/python scripts/ingest_youtube.py "<youtube-url>" --label benchmark --start 0:12 --end 0:40 --angle front   # Under the Basket
.venv/bin/python scripts/ingest_youtube.py my_makes.mov --label make --angle 45      # 45° Water Bottle
```
`benchmark` clips shift the target windows; `make` and `miss` clips are saved to `data/real_shots/` and fine-tune the
model. A label applies to every shot in the clip, so use `--start`/`--end` to keep makes and misses separate.
Add `--slowmo 4` for 4x slow-motion footage.

In Claude Code, `/harvest-shots` (or `/harvest-shots WNBA 12`) finds elite-shooter clips, asks before downloading, then records and retrains.

## Train and evaluate
```bash
.venv/bin/python scripts/train.py
```
Simulates a 12,000-shot corpus (cached in `data/`), trains the ensemble, fine-tunes on real shots once there are 5+ real
misses beside makes, and writes `models/shot_model_v4.pt` and `models/eval_report.json`. The app runs this itself if the
model is missing or does not fit the code. Restart the server after updating the code. It keeps the old model if the new one has a worse Brier score (`--force` overrides). The first
run takes about a minute.

If YouTube asks to confirm you are not a bot, the app tries the YouTube cookies of Chrome, Safari, then Firefox on
a Mac (read for that request only, never saved or logged). Set `PERFECT_SHOT_COOKIES_BROWSER` to one browser, or to
`none` to turn this off. It is always off in Docker, CI and with `PERFECT_SHOT_TRAINING=0`. macOS may ask for your
keychain password for Chrome, and Safari needs Full Disk Access for the app running the server. While cookies are on,
anyone who can reach the server fetches videos as you, so turn them off on a shared network.

YouTube's terms restrict downloading. Set `PERFECT_SHOT_YOUTUBE=0` to turn off URL import in the web app
(recommended for any public deployment).

The last 20 downloaded clips (200 MB at most) are kept in `data/cache/youtube/`, so analysing the same window again
does not download it. Delete the folder to clear it.

## Develop
```bash
.venv/bin/pytest              # needs Node for the live-mode tests
.venv/bin/pip install ruff && .venv/bin/ruff check .
.venv/bin/python scripts/train.py --smoke-test
npm run css                   # only after changing classes in static/
```

## CI
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push to `main` and `feat/*` and on every pull
request, in two jobs:
* **Lint and test:** `ruff check .`, the full `pytest` suite, and a small training run that must export a model and
  write `eval_report.json`.
* **Build the container:** builds the Docker image, starts it, and checks that the app answers with YouTube and
  retraining off.

It verifies that the app can be deployed; it does not deploy anywhere.
