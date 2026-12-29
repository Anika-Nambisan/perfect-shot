# The Perfect Shot

Mobile-first basketball shooting-form analyzer. See [ARCHITECTURE.md](ARCHITECTURE.md) for how it works.

## Setup
Developed on macOS (Apple silicon) with Python 3.15.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

## Run
```bash
.venv/bin/uvicorn app.main:app --port 8000
```
To open it from a phone on the same Wi-Fi, add `--host 0.0.0.0` and visit `http://<your-computer-ip>:8000`.
There is no login, so only do that on a network you trust.

The model trains itself on first use, which takes about a minute.

## Ingest clips
```bash
.venv/bin/python scripts/ingest_youtube.py "<youtube-url>" --label benchmark --start 0:12 --end 0:40 --angle front
.venv/bin/python scripts/ingest_youtube.py my_makes.mov --label make --angle 45
```
`benchmark` clips shift the target windows; `make` and `miss` clips are saved to `data/real_shots/` and fine-tune the
model. A label applies to every shot in the clip, so use `--start`/`--end` to keep makes and misses separate.
Add `--slowmo 4` for 4x slow-motion footage.

## Train and evaluate
```bash
.venv/bin/python scripts/train.py
```
Simulates shots (cached in `data/`), trains the ensemble, fine-tunes on any real shots and writes
`models/eval_report.json`. The first run takes about a minute.

YouTube's terms restrict downloading. Set `PERFECT_SHOT_YOUTUBE=0` to turn off URL import in the web app
(recommended for any public deployment).

## Develop
```bash
.venv/bin/pytest
npm install && npm run css    # only after changing classes in static/
```
