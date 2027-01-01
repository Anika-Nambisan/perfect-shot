# How The Perfect Shot works

```
video file (on the device)
  -> 3D pose in the browser   static/device-run.mjs    (MediaPipe for web, 15 FPS)
  -> shooter and shots        static/device.mjs        (the live detector and shooter lock)
  -> POST /api/score-rep      app/live.py -> same measurements, model and coach as below
  -> skeleton over the video  static/replay.mjs

YouTube link, or a video the browser cannot read (uploaded)
  -> people and balls         app/detect.py    (MediaPipe ObjectDetector)
  -> 3D pose of the shooter   app/pose.py      (MediaPipe)
  -> dip, set point, release  app/events.py
  -> measurements + sequence  app/metrics.py, app/sequence.py
  -> compare with baseline    app/baseline.py  (config/baseline_standards.json)
  -> make %, #1 fix           app/model.py, app/coach.py  (PyTorch)
  -> skeleton video + UI      app/overlay.py, app/main.py, static/

live camera (Rep-Counter)
  -> 3D pose in the browser   static/live/live.mjs     (MediaPipe for web)
  -> dip, set point, release  static/live/detector.mjs
  -> POST /api/score-rep      app/live.py -> same measurements, model and coach as above
  -> result card, voice      static/live/live.mjs
```

## Libraries

| Library | Job |
|---|---|
| MediaPipe Pose Landmarker | Finds 33 body points in each frame, in 3D |
| MediaPipe Object Detector | Finds people and basketballs, to pick and box the shooter |
| OpenCV | Reads video (respecting phone rotation) and draws the skeleton |
| NumPy | Geometry and smoothing |
| PyTorch | The make-probability network |
| yt-dlp + imageio-ffmpeg | YouTube download (video only, 480p to 720p MP4 on landscape video, just the requested window; recent clips are cached in `data/cache/youtube/`, at most 20 or 200 MB) and H.264 output |
| FastAPI + Uvicorn | Web server and job queue (one video at a time) |
| Tailwind CSS, plain JavaScript | Mobile UI; Web Speech API for the voice coach |

## Following the shooter

Before tracking, ffmpeg turns every clip into H.264 at 15 FPS with a longer side of at most 960 px, cut to the chosen
range, so HEVC, VP9 and 4K footage all decode quickly. Models are loaded once per process and reused. On a Mac they run
on the GPU (`PERFECT_SHOT_GPU=0` forces the CPU); GPU and CPU results can differ where the shooter is hard to see.

1. **Detect.** MediaPipe's ObjectDetector (EfficientDet-Lite0, float16, 7.3 MB) finds `person` and `sports ball` boxes
   in every frame (`app/detect.py`). It sees a 320 x 320 copy of the picture, so small or blurred balls are often missed.
2. **Look.** About 3 frames a second, each person box (the four biggest, plus any with a ball) is posed on its own.
   A ball at someone's wrists or chest is theirs.
3. **Follow.** Boxes are linked over time by overlap and centre distance, and each track is ranked over its whole life:
   first by how often it takes a ball up, then by size, raised by arms going above the head and by having a ball, and
   lowered when the pose model rarely finds a body in it (`app/tracking.py`). Each frame takes the best track in view,
   coasting for up to 1 s over a missed detection. With no ball ever detected, size and arm raises decide.
4. **Pose.** The box is joined with its neighbours in time (3 frames each side), grown by 15% on each side, and everything outside it is
   blacked out. A frame with no person box is not posed, so the skeleton cannot land on the background or a net.
   The price: a player the detector does not see is not tracked at all.

A tap overrides the choice: the tapped person is followed on their own box, or on a crop around their last position
when the detector misses them.

The browser (`static/live/detect.mjs`) cannot look ahead, so it keeps the earlier causal lock (`tracker.mjs`): ball
taken up, else arm above the head. Once someone is locked only their box is posed, with a look at up to three people
about once a second; before that, up to three boxes are posed. The live screen runs the detector every 100 ms. It can
pick differently from the server.

A video file picked in the browser is not uploaded. The page seeks through it, tracks it with the same `full` pose
model, and sends only the landmarks around each shot; the replay is the local file with the skeleton on a canvas.
It follows the shooter by the live screen's rules, so scores can differ a little from the server's: the two decode
and track the picture separately, and a shot near a threshold may count on one and not the other. If the browser
cannot open or track the video, the page says so and uploads it instead.

Uploaded results are shown as soon as they are scored; the replay video is drawn afterwards.

## Labels and retraining
Each shot of a video, uploaded or analysed on the device, can be marked make or miss (and on the 90° Side (Preferred) live view it is judged automatically). The shot is saved
to `data/real_shots/` and the model retrains in the background, one run at a time, behind the Brier-score gate below.
`PERFECT_SHOT_TRAINING=0` turns this off.

## The math

### 3D world landmarks
MediaPipe returns each point twice: in pixels (used only to draw the overlay) and as an estimated 3D position in
metres with the hips at the origin. All measurements use the 3D set, so a phone looking up from the ground distorts
them much less than 2D pixel angles would. It is still an estimate from one camera, with depth the weakest axis.

### Smoothing
Raw points jitter. Each frame is replaced by a weighted average of its neighbours: a bell curve in *time*
(about 40 ms wide) multiplied by how confident MediaPipe was. Gaps under 0.25 s are filled.

Before that, tracked joints pass through a **One-Euro filter** (`pose.one_euro`, and `OneEuro` in
`static/live/tracker.mjs`): a frame-to-frame low-pass whose cutoff is 1.5 Hz plus 30 Hz per m/s of joint speed, so it
steadies a still joint and barely touches a fast one. On the clips it was tuned on, shot events stayed within one
15 FPS frame, peak elbow extension within 0.3° and the same shots were found. The gain is small: frame-to-frame joint
acceleration fell about 12%.

### Camera view
Slump-Buster does not ask for the view. `app/angle.py` (and `static/live/angle.mjs`) takes `atan2(|dz|, |dx|)` of the
shoulder and hip lines, on frames from dip to release with a hand above its shoulder, and takes the median: under 30°
is Under the Basket, 50° or more is 90° Side, otherwise 45°. The result carries `angle` and `angle_detected`. The
thresholds were set on a handful of clips and have not been tested on others. A view from behind is often read as 45°
or 90°. Live Rep-Counter keeps its picker.

### Angle at a joint
For joint B between points A and C: `angle = arccos( (A-B)·(C-B) / (|A-B| |C-B|) )`. A straight limb is 180°.

### "Up" and body units
"Up" is the direction from the middle of the hips to the middle of the shoulders, so a tilted phone does not skew
heights. Lengths are divided by the torso length (median over the clip), which cancels height and camera distance.

### Finding a shot
The ball is only used to choose the shooter, so shots are inferred from the body.

Slump-Buster does not ask which hand shoots: `detect_reps(seq, "auto")` (`RepDetector("auto")`) tells it for each
shot with `pick_hand`. One pass watches both arms, so a two-hand follow-through is one shot. The shooting arm is the
one whose wrist ends higher in the picture through release and follow-through and whose elbow is more bent just before
it extends; peak elbow speed only breaks a near tie, and 3D wrist height is not used, because on real clips both
often favoured the guide arm. With one arm hidden, a clearly seen arm is taken; with neither clear, the shot is
skipped. The rule was set on a few clips (left-handers only as mirrored copies). Filmed from the guide-hand side or
behind, it can name the guide hand. Live Rep-Counter and the harvest scripts use the chosen hand.

1. **Rep gate:** the shooting wrist rises above the nose. After a shot, a 2.5 s cooldown applies.
2. **Release:** the moment the elbow is extending fastest (at least 90°/s), refined to the first frame within 5° of
   full extension. The elbow must reach 130°, or it is not counted.
3. **Dip:** the lowest knee angle from 1.5 s to 0.15 s before release (the last frame near the minimum, where the
   drive starts). Stopping short of release keeps knees that bend again in mid-air from counting as the dip.
4. **Set point:** the most-bent elbow between dip and release with the wrist at shoulder height or higher.

A shot is skipped, with a reason shown, if the arm or legs were hidden or the clip starts mid-shot.

It is also skipped when the legs did not drive it: the hips climb less than 0.15 torso heights in the picture and the
knees straighten less than 30° from the dip. That turns down catching a pass and showing the arm motion, and starts no
cooldown, so the shot after a catch still counts. Either sign is enough because hip rise needs a still camera. The ball
leaving the hand is not checked, and a shot taken with almost no leg bend and no hop is turned down too.

### The five measurements

| Metric | Definition |
|---|---|
| Elbow extension at release | Shoulder-elbow-wrist angle |
| Knee angle at dip | Hip-knee-ankle angle, weighted toward the better-seen leg |
| Shoulder-hip twist | Angle between shoulder line and hip line, seen from along the torso, at release |
| Release height | Wrist height above the hips ÷ torso length |
| Dip-to-release time | Seconds, corrected for slow motion |

### Shot mechanics

| Feature | Definition |
|---|---|
| Wrist path into release | Angle above horizontal of the line from the wrist 0.2 s before release to the wrist at release. This is the wrist, not the ball |
| Peak elbow / knee speed | Fastest straightening, in degrees per second |
| Leg drive to release | Time from the knees being halfway straight (where a smooth drive is fastest) to release |
| Sideways drift | Largest horizontal movement of the trunk in the picture, in torso lengths. Under the Basket and a still camera only |
| Elbow lift at release | Angle between trunk and upper arm |
| Arm hitch | How far elbow speed drops and recovers during the stroke: 0 is one push |
| Visibility | Average MediaPipe confidence in the joints used |
| Follow-through hold | Seconds after release with the wrist above the nose and the elbow at 130° or more, counted up to 0.5 s. Unknown if the video ends or the arm is lost while still up |
| Release drive ratio | Upward ÷ forward wrist velocity over the 0.1 s up to release, held within ±5. Forward is the way the shoulders and hips face, so it is the same for either hand and any camera. Unknown if the wrist is all but still |

The last two go to the network only: they have no target window and no coaching cue. An unknown value, including in
shots saved before they existed, is treated as typical. Live and on-device analysis report a shot once the arm comes
down or 0.5 s after release, so that the frames sent can measure the hold as the server's own analysis does.

Two choices came from testing under simulated noise. Using the single fastest knee frame was about three times
noisier than the halfway point, and a frame-to-frame wrist velocity swung about ±30°. Drift is measured in the 2D
picture because the 3D points are centred on the hips, so they cannot move sideways. The arm hitch score remains
noisy.

### The motion sequence
From dip to release, six signals (elbow, knee, hip and shoulder angles, wrist height, arm visibility) are resampled
to 24 evenly spaced steps: a 6 × 24 grid describing the shape of the motion. Its duration is kept separately.

## The baseline
`config/baseline_standards.json` holds a target window per metric, separately for Under the Basket, 45° Water Bottle and 90° Side (Preferred).
Shot mechanics have their own windows,
all coaching conventions, which drive coaching cues but not the similarity score.

**These are mostly not scientific optima.** Only the knee window comes from a study: Cabarkapa et al. (2022),
*Sports* 10(1):2, reported mean knee angles of about 104-110° (SD about 11°) in 29 recreational male players, and
found no difference between proficient and non-proficient shooters. It was read from a summarised web copy, so check
the PDF before quoting it. That study's elbow angles are from the loading phase and its release height is measured to
the ball, so neither transfers. The other four windows are coaching conventions chosen for this project.

**Benchmark clips** move the windows. The observed window is the 10th-90th percentile of benchmark reps, and it is
blended with the original: `weight = n / (n + 10)`. One rep moves a window 9% of the way; 30 reps move it 75%.

**Deltas** are the distance to the nearest window edge (0 inside). Each metric scores
`100 · exp(-½ (delta / tolerance)²)`, and the **similarity score** is the average of the five.

## My Baseline
The Quick setup toggle swaps the pro windows for the player's own (`app/personal.py`). The browser keeps the
measurements of shots marked or judged as makes (`static/personal.mjs`) and sends them with each shot to be scored.
An angle needs 8 made shots (the latest 50 count); until then it uses the pro windows. A window is the median of the
made shots plus or minus half their 10th-90th percentile spread, never narrower than about 10° for elbow and knee
(8° for twist), since one camera's readings differ by several degrees between identical shots, and never wider than
twice the metric's tolerance each way. It covers the five form measurements, not the shot mechanics. It changes
coaching and the Form Score only: the make model is not trained on it, and the make estimate is still calibrated
against the pro windows. A private server mirrors the shots to `config/user_baseline.json` (not in git); with
training turned off the server neither reads nor writes it, and they stay in the browser.

## The neural network

```
6 x 24 sequence -> Conv1d(16, width 5) -> GELU -> Conv1d(32, width 3) -> GELU -> pool into thirds (96) --+
18 summary inputs -> Linear(32) -> GELU ---------------------------------------------------------------+-> 128
128 -> Linear(64) -> LayerNorm -> GELU -> Dropout -> residual block (64-64) -> LayerNorm -> Linear(1) -> sigmoid          (make)
                                                               \-> LayerNorm -> Linear(3) -> softmax  (miss type)
```
* **Inputs:** 15 measurements plus three camera-angle flags. Each has its median subtracted and is divided by its
  interquartile range (both from the simulated training shots and saved with the model), and is held within ±8. The
  motion sequence is scaled by mean and spread.
* **1D convolution:** a small filter slid along time, so it responds to a local pattern (a stall, a jerk) wherever
  it happens. Pooling into thirds keeps whether it was early or late.
* **GELU:** a smooth version of "keep positives, drop negatives".
* **LayerNorm** keeps the numbers in a steady range. **Dropout** switches off 20% of units while training so the
  network cannot lean on any one. A **residual block** adds its output to its input, so it only learns a correction.
* **Size:** 19,892 learned numbers per network.
* **Ensemble:** three networks with different random starts. The AI Make Estimate is built on their average; the page says in
  words how far apart they are. It is not a confidence interval about your real shooting.
* **Calibration:** one "temperature" divides the outputs, chosen so that probabilities match simulated outcomes.
* **Speed:** scoring one shot, including attribution, takes about 4 ms on an Apple M3.

* **Fine-tuning on real shots** uses focal loss (gamma 1), which plays down shots already predicted well. Once there
  are both real makes and real misses, shots from real clips are also weighted to even out the two, by at most 3×.
  Focal loss is not a proper scoring rule, so `eval_report.json` records the Brier score and calibration error on
  simulated shots after fine-tuning too.

### Which way a miss would go
A second head gives `short`, `flat` and `off_line` probabilities, conditional on a miss. **No real shot has a miss-type
label.** The targets come from a rule we wrote (`MISS_RULE` in `app/synthetic.py`), applied to the noise-free simulated
shot: each mode scores 0.25 plus the squared distance outside the window (in tolerances, at most 3) of its causes, and
the type of each simulated miss is drawn in proportion.

| Mode | Causes in the rule |
|---|---|
| Short (power) | knees too straight at the dip, leg drive out of time, arm hitch, slow release, short elbow extension |
| Flat (arc) | flat wrist path, low elbow lift, low release height, short elbow extension |
| Off line (direction) | shoulder-hip twist, sideways sway, rushed release |

The app names a miss type only if it has 45% or more and a measured delta on the matching side supports it, so clean form
gets none. It then picks the #1 cue among those measurements. A follow-through under 0.2 s and a mostly forward drive
ratio add a sentence to the cue; neither is part of the rules.

### Training data, and what "make %" means
There is no public dataset of these measurements with outcomes. `app/synthetic.py` simulates whole 3D joint
trajectories with failure modes (arm hitch with late legs, sideways sway, flat release, rushed or slow timing, low
elbow extension, stiff or deep legs, twisted shoulders), adds frame-correlated jitter of roughly 7° (worst in depth),
and runs them through the same detector and feature code as real video.

The corpus is 12,000 shots: 10,000 for training and 2,000 for validation (early stopping and temperature), with the three
camera angles balanced. A further 2,000 are only for testing. When there are real shots, 1,800 of the training shots are
variants of them (`anchored_shots`): most are first brought into every window, half get a slump flaw, and each is labelled
by the two rules, never by the real outcome. With 50+ labelled real shots, only benchmark shots are used this way, so
that scored shots stay unseen.

Outcomes follow a rule we wrote: about 65% makes for clean form, falling toward 8% with flaws, judged on the
noise-free shot. **Until real shots are added, the network has only learned that rule.** Its output is a form score
shaped like a probability, not a measured chance of scoring.

**While real shots are scarce** the make % shown is not the network's output alone (`model.calibrate`). With
`n` real makes and misses learned by the installed model (not benchmarks, simulated or counterfactual shots):

    prior    = 0.08 + 0.57 * form_score / 100        (form score = similarity: 82 -> 55%)
    w        = 0.25 + 0.75 * n / 50
    make %   = w * network + (1 - w) * prior,  held within 15 points of the prior

From 50 real shots it is the network's output unchanged, so the number can step when the fiftieth is learned.
The prior and these constants are choices we made so that the two numbers on screen do not contradict each
other. It is not a measured make rate, and no accuracy is claimed for it. The evaluation below and the
retraining gate score the network itself, not this blend. "Model disagreement" is also the network's own.

### Validation results
From `models/eval_report.json`, on 2,000 simulated shots not used in training:

| Model | Accuracy | ROC-AUC | Brier (lower is better) |
|---|---|---|---|
| Ensemble (installed) | 0.642 | 0.685 | 0.219 |
| Same inputs, no CNN (one network) | 0.646 | 0.683 | 0.219 |
| Previous small model | 0.629 | 0.660 | 0.225 |
| Best possible on this simulator | 0.666 | 0.695 | 0.214 |
| Always guess "miss" | 0.499 | 0.500 | |

Confusion matrix at a 50% threshold: 816 makes called make, 186 makes called miss,
529 misses called make, 469 misses called miss. Scores are modest by design: outcomes are random draws with at most a
65% make chance. The miss type is right for 55% of simulated misses (always the commonest: 36%; best possible:
58%). The same model without the real-shot variants had a slightly lower test Brier (0.218), and it rates the
real shots, which are all makes or benchmarks, somewhat less badly: the variants have not been shown to help.

A paired bootstrap on the earlier 13-input model (not repeated since) found:
* Against the previous model, the Brier improvement is small but real (+0.004, 95% interval 0.002 to 0.007). The
  ROC-AUC improvement (+0.008) is **not** distinguishable from chance (-0.005 to 0.020).
* **The CNN's contribution is not detectable** against a three-network ensemble without it (ROC-AUC +0.004,
  -0.003 to 0.011). The summary features already describe the simulated flaws. Whether the sequence helps on real
  shots is untested.

* None of this is real-world accuracy.

### Real shots and fine-tuning
`scripts/ingest_youtube.py --label make|miss` saves each shot's sequence and measurements to `data/real_shots/`
(one file per clip; ingesting a clip again replaces it). Training pre-trains on simulated shots, then fine-tunes each
network on the real ones at a small learning rate, mixed with simulated shots so it does not forget the basics.
Fine-tuning waits for **5 real misses** beside the makes: makes alone would only push every probability up. Until then
the model has learned no real outcome, and the count shown is 0. The Brier gate judges the final weights.
Poorly visible shots count less.

Each NBA or WNBA make is also paired with a **counterfactual miss**: the same rep with one of a dropped elbow
(20–35° less extension), a shallow dip (knees 25–45° straighter) or a rushed release (35–50% quicker), applied
to both its summary numbers and its motion. That these would miss is our assumption, so they count a third as
much as a real shot. They are built in memory from whatever shots are being fitted, so in cross-validation a
held-out make takes its counterfactual with it; they are never saved, counted or scored.
`scripts/train.py --no-counterfactuals` leaves them out.

With 50+ real shots from at least two clips, including makes and misses, the report adds real results from
cross-validation grouped by clip, so a model is never tested on a clip it trained on. These score the fine-tuning
recipe, since the final model is trained on every clip. Because a label covers a whole clip, clips that are all makes
or all misses can let the model learn the camera setup instead of the shot; mixed clips split into separate time
ranges are safer.

### Elite shooter data
`config/elite_shooters.json` lists 8 NBA and 8 WNBA shooters with their shooting hand and the YouTube searches to run.
`scripts/harvest_training_data.py` searches (titles only), previews and records clips; the `data-curator` agent
(`.claude/agents/data-curator.md`) drives it and asks before downloading anything.

Every stored shot is tagged with `player`, `league` (`NBA`, `WNBA` or `user`) and `outcome` (`make`, `miss` or
`benchmark`). Benchmark shots are elite form with no outcome: they move the target windows and never train the network.

**Quality gates** (`scripts/harvest_training_data.py`): joint visibility of at least 0.75, both ankles visible at 0.70 or more, standing height (estimated from
nose to ankle) of at least 30% of the frame, human proportions (torso and leg against height and each other), and a still camera, judged by following background features around each shot (a plain
background cannot be confirmed and is rejected). Clips with an unsure outcome are discarded. The `/harvest-shots`
skill runs the whole flow in a separate context and stops for approval before any download.

**Retraining gate.** A new model replaces the old only if its Brier score on the simulated test shots is no worse (within
0.005), and, once 50 real shots exist, fine-tuning does not hurt on held-out real clips. Until then real shots are
checked only indirectly.

**Balance.** The harvester alternates leagues and will not let one lead by more than 5 shots. When both leagues have
benchmarks, each gets the same total say in the windows however many reps it has; in fine-tuning the smaller league is
weighted up, by at most 3x.

**Generalising across bodies.** `models/eval_report.json` has a `groups` section: per league, the shot counts,
accuracy, ROC-AUC and Brier on held-out clips (only from 20 labelled shots), and the average, spread and in-window share
of elbow angle, knee bend, release height and timing. Those four do not depend on body size in principle; whether they
match across leagues can only be judged once enough real shots are in.

### Choosing the #1 fix
**Integrated gradients:** walk in small steps from an ideal simulated rep to yours, and add up how much each input
pushed the output along the way, both summary numbers and sequence channels. Among measurements *outside* their
window, the one with the most negative push becomes the fix, so the coach never "fixes" something already in range.
Over a session, or a video with several shots, the most frequent fix is reported as the recurring flaw.

## Live mode
The phone runs pose tracking itself, so no video leaves it. After each shot it sends the pose points for that second
or two to the computer, which computes the measurements with the same Python code used for uploads and replies with
the score. The browser's shot detector is a port of `app/events.py`; `tests/test_live.py` checks that both find the
same shots. A release is confirmed about half a second after it happens.

The result card shows the #1 cue, the **Form Score** out of 100 (the similarity score) and, smaller, the **AI Make
Estimate** (not a tracked result). The colour of its status pill follows form only: green from 85, amber from 65, red below.

**Make tracking (90° Side (Preferred) only).** You tap both edges of the rim once. For 3.5 s after each release the app
looks, in a box around the rim, for orange pixels that are moving. Seen above the rim and then below it within its
width is a make; crossing beside it is a miss; anything else is **unsure**. You can correct any result in the session
summary. Makes and misses are saved to `data/real_shots/` and used the next time the model is trained
(`scripts/train.py`).

## Limits
* Shot detection has been tested on synthetic motion and one real courtside clip (three shots found once the video
  was cropped to the shooter). Check it on your own footage and tune `app/events.py` and `detector.mjs` together.
* Live mode has been tested in a desktop browser with a video standing in for the camera. It has **not** been tried
  on a phone, so frame rate, speech, screen wake lock and the rim tap there are unverified.
* Make tracking has only been unit-tested with made-up ball paths, never on real ball footage. A ball passing in
  front of the net can read as a make, and an orange shirt near the rim can confuse it.
* From the 90° Side (Preferred) spot you stand 6 m or more away and appear small, so form readings there are less trustworthy.
* The object detector misses most balls in some footage (none at all on one highlight clip), and small or blurred
  players in some frames. Choosing the shooter in a crowd then rests on arm raises and size, and stays unreliable.
  Tap-to-lock results can depend on the moment you tap.
* Tapping a player in an uploaded video is sensitive to the moment tapped, and can find fewer shots than no tap.
* Training labels come from whoever uses the app, so wrong labels teach the model wrong things. The Brier gate only
  catches damage it can measure, and checks real shots only once there are 50.
* The subject needs to be large in frame. At about 190 pixels tall, elbow angles were off by around 20°.
* A catch above the head followed by a full arm extension could count as a rep.
* Under the Basket views make elbow and knee angles less reliable, since they bend mostly in depth.
* Jobs live in memory and there is no login: intended for local or single-user use.
