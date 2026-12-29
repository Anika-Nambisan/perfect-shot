# How The Perfect Shot works

```
video or YouTube link
  -> 3D pose per frame        app/pose.py      (MediaPipe)
  -> dip, set point, release  app/events.py
  -> five measurements        app/metrics.py
  -> compare with baseline    app/baseline.py  (config/baseline_standards.json)
  -> make %, #1 fix           app/model.py, app/coach.py  (PyTorch)
  -> skeleton video + UI      app/overlay.py, app/main.py, static/
```

## Libraries

| Library | Job |
|---|---|
| MediaPipe Pose Landmarker | Finds 33 body points in each frame, in 3D |
| OpenCV | Reads video (respecting phone rotation) and draws the skeleton |
| NumPy | Geometry and smoothing |
| PyTorch | The make-probability network |
| yt-dlp + imageio-ffmpeg | YouTube download (video only) and H.264 output |
| FastAPI + Uvicorn | Web server and job queue (one video at a time) |
| Tailwind CSS, plain JavaScript | Mobile UI; Web Speech API for the voice coach |

## The math

### 3D world landmarks
MediaPipe returns each point twice: in pixels (used only to draw the overlay) and as an estimated 3D position in
metres with the hips at the origin. All measurements use the 3D set, so a phone looking up from the ground distorts
them much less than 2D pixel angles would. It is still an estimate from one camera, with depth the weakest axis.

### Smoothing
Raw points jitter. Each frame is replaced by a weighted average of its neighbours: a bell curve in *time*
(about 40 ms wide) multiplied by how confident MediaPipe was. Gaps under 0.25 s are filled.

### Angle at a joint
For joint B between points A and C: `angle = arccos( (A-B)·(C-B) / (|A-B| |C-B|) )`. A straight limb is 180°.

### "Up" and body units
"Up" is the direction from the middle of the hips to the middle of the shoulders, so a tilted phone does not skew
heights. Lengths are divided by the torso length (median over the clip), which cancels height and camera distance.

### Finding a shot
MediaPipe cannot see the ball, so everything is inferred from the body.

1. **Rep gate:** the shooting wrist rises above the nose. After a shot, a 2.5 s cooldown applies.
2. **Release:** the moment the elbow is extending fastest (at least 90°/s), refined to the first frame within 5° of
   full extension. The elbow must reach 130°, or it is not counted.
3. **Dip:** the lowest knee angle in the 1.5 s before release (the last frame near the minimum, where the drive starts).
4. **Set point:** the most-bent elbow between dip and release with the wrist at shoulder height or higher.

A shot is skipped, with a reason shown, if the arm or legs were hidden or the clip starts mid-shot.

### The five measurements

| Metric | Definition |
|---|---|
| Elbow extension at release | Shoulder-elbow-wrist angle |
| Knee angle at dip | Hip-knee-ankle angle, weighted toward the better-seen leg |
| Shoulder-hip twist | Angle between shoulder line and hip line, seen from along the torso, at release |
| Release height | Wrist height above the hips ÷ torso length |
| Dip-to-release time | Seconds, corrected for slow motion |

## The baseline
`config/baseline_standards.json` holds a target window per metric, separately for Front and 45°.

**These are mostly not scientific optima.** Only the knee window comes from a study: Cabarkapa et al. (2022),
*Sports* 10(1):2, reported mean knee angles of about 104-110° (SD about 11°) in 29 recreational male players, and
found no difference between proficient and non-proficient shooters. It was read from a summarised web copy, so check
the PDF before quoting it. That study's elbow angles are from the loading phase and its release height is measured to
the ball, so neither transfers. The other four windows are coaching conventions chosen for this project.

**Benchmark clips** move the windows. The observed window is the 10th-90th percentile of benchmark reps, and it is
blended with the original: `weight = n / (n + 10)`. One rep moves a window 9% of the way; 30 reps move it 75%.

**Deltas** are the distance to the nearest window edge (0 inside). Each metric scores
`100 · exp(-½ (delta / tolerance)²)`, and the **similarity score** is the average of the five.

## The neural network

```
6 inputs -> Linear(32) -> ReLU -> Linear(16) -> ReLU -> Linear(1) -> sigmoid = make probability
```
* **Inputs:** the five metrics plus a front/45° flag, each shifted and scaled to mean 0, spread 1.
* **Linear layer:** each neuron is a weighted sum of its inputs plus a bias.
* **ReLU:** replaces negatives with zero. This lets the network learn "too little *and* too much are both bad".
* **Sigmoid:** squashes the final number into 0-1.
* **Size:** 224 + 528 + 17 = 769 learned numbers.
* **Training:** binary cross-entropy loss, Adam optimiser, 40 passes, batches of 256, small weight decay.

### Training data, and what "make %" means
There is no public dataset of these metrics with outcomes, so `app/synthetic.py` invents 20,000 reps using a rule we
chose: about 65% make inside every window, falling toward 8% as metrics drift outside. **Until real clips are added,
the network has only learned that rule.** Its output is a form score shaped like a probability, not a measured
chance of scoring. Real `make`/`miss` reps count 20 times a synthetic one, and the UI shows how many it has.

The test-set loss reported by training is measured on synthetic reps, so it says nothing about real accuracy.
To check that, hold out real clips the model never trained on.

### Choosing the #1 fix
**Integrated gradients:** walk in small steps from an ideal rep (middle of every window) to your rep, and add up how
much each input pushed the network's output along the way. Among the metrics *outside* their window, the one with the
most negative push becomes the fix, so the coach never "fixes" something already in range. In Rep-Counter mode the
most frequent fix is reported as the recurring flaw.

## Limits
* Shot detection and accuracy have been tested on synthetic motion only. Check against real footage and tune the
  thresholds in `app/events.py`.
* Pose follows one person. Clips with a rebounder or crowd can track the wrong one.
* A catch above the head followed by a full arm extension could count as a rep.
* Front-on views make elbow and knee angles less reliable, since they bend mostly in depth.
* Rep-Counter counts during playback of an uploaded video, not live from the camera.
* Jobs live in memory and there is no login: intended for local or single-user use.
