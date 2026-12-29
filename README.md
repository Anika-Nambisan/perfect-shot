# The Perfect Shot

Mobile-first basketball shooting-form analyzer. See [ARCHITECTURE.md](ARCHITECTURE.md) for how it works.

## Setup
Developed on macOS (Apple silicon) with Python 3.15.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
npm install    # the pose library that live mode runs in the browser
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

## Run
```bash
.venv/bin/uvicorn app.main:app --port 8000
```
The model trains itself on first use, which takes about a minute.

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
countdown. For the 90° side view, first tap the left and right edges of the rim on screen. Turn the ringer and volume
up so you can hear the coach.

## Ingest clips
```bash
.venv/bin/python scripts/ingest_youtube.py "<youtube-url>" --label benchmark --start 0:12 --end 0:40 --angle front
.venv/bin/python scripts/ingest_youtube.py my_makes.mov --label make --angle 45
```
`benchmark` clips shift the target windows; `make` and `miss` clips are saved to `data/real_shots/` and fine-tune the
model. A label applies to every shot in the clip, so use `--start`/`--end` to keep makes and misses separate.
Add `--slowmo 4` for 4x slow-motion footage.

In Claude Code, `/harvest-shots` (or `/harvest-shots WNBA 12`) finds elite-shooter clips, asks before downloading, then records and retrains.

## Train and evaluate
```bash
.venv/bin/python scripts/train.py
```
Simulates shots (cached in `data/`), trains the ensemble, fine-tunes on any real shots and writes
`models/eval_report.json`. It keeps the old model if the new one has a worse Brier score (`--force` overrides). The first
run takes about a minute.

YouTube's terms restrict downloading. Set `PERFECT_SHOT_YOUTUBE=0` to turn off URL import in the web app
(recommended for any public deployment).

## Develop
```bash
.venv/bin/pytest              # needs Node for the live-mode tests
npm run css                   # only after changing classes in static/
```
