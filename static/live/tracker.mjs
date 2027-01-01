// Which of several people is the shooter, live. The same rules as app/tracking.py:
// follow people by their hips, and lock on to the one who takes the ball up, else whose wrist rises above their head.
const RAISE_LIFT = 0.2; // the wrist this far above the nose (in torso lengths) is a raised arm
const LINK_REACH = 1.0; // torso lengths a hip may move between frames...
const LINK_SPEED = 3.0; // ...plus this many per second in between
const LINK_GAP_S = 1.5; // unseen for longer than this and the person is forgotten
const TAKEOVER_AFTER_S = 8; // the locked player has not shot for this long...
const TAKEOVER_MARGIN = 0.5; // ...and someone else reaches this much higher
const TAP_WAIT_S = 1;
const BALL_BEFORE_S = 1.2; // a ball seen this long before an arm goes up belongs to that shot's dip
const BALL_MOVED = 0.3; // torso lengths a held ball travels on the way up; an orange sign stays put
const WRIST = { left: 15, right: 16 };

export function iou(a, b) {
  const wide = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const high = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (wide <= 0 || high <= 0) return 0;
  const both = wide * high;
  return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both);
}

export function person(pose, hand, aspect) {
  const points = pose.landmarks;
  const visibility = (j) => points[j].visibility ?? 1;
  const mid = (a, b) => [(points[a].x + points[b].x) / 2, (points[a].y + points[b].y) / 2];
  const hip = mid(23, 24), shoulders = mid(11, 12);
  const torso = Math.max(Math.hypot((shoulders[0] - hip[0]) * aspect, shoulders[1] - hip[1]), 1e-3);
  let seen = points.filter((_, j) => visibility(j) > 0.5);
  if (!seen.length) seen = points;
  const xs = seen.map((p) => p.x), ys = seen.map((p) => p.y);
  const wrists = WRIST[hand] ? [WRIST[hand]] : Object.values(WRIST); // an unknown hand: either
  const lifts = wrists.filter((w) => visibility(w) > 0.5).map((w) => (points[0].y - points[w].y) / torso);
  return {
    hip, torso,
    box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)],
    lift: lifts.length ? Math.max(...lifts) : null,
    score: points.reduce((sum, _, j) => sum + visibility(j), 0) / points.length,
    ball: pose.ball ?? null, // {x, y} of a ball at their wrists or chest, see detect.mjs
  };
}

export class ShooterLock {
  // aspect: camera frame width / height.
  constructor(hand = "right", aspect = 9 / 16) {
    this.hand = hand;
    this.aspect = aspect;
    this.reset();
  }

  reset() {
    this.tracks = [];
    this.nextId = 0;
    this.lockedTrack = null;
    this.current = null; // the track whose index was last returned
    this.pending = null; // a tap waiting for the next frame
    this.byTap = false;
  }

  get locked() { return this.lockedTrack !== null; }

  // The box of the locked shooter when last seen, to keep looking there; null while nobody is locked.
  get target() { return this.lockedTrack?.person.box ?? null; }

  // Changes when select() starts following someone else: reset the rep detector then.
  get trackId() { return this.current ? this.current.id : -1; }

  // x, y: normalised 0..1 in the unmirrored camera frame.
  tap(x, y) { this.pending = { x, y, since: null }; }

  distance(a, b) { return Math.hypot((a[0] - b[0]) * this.aspect, a[1] - b[1]); }

  underTap(found, { x, y }) {
    let best = null;
    for (const item of found) {
      const [x0, y0, x1, y1] = item.person.box;
      const inside = x >= x0 - 0.02 && x <= x1 + 0.02 && y >= y0 - 0.02 && y <= y1 + 0.02;
      const away = this.distance([(x0 + x1) / 2, (y0 + y1) / 2], [x, y]);
      const rank = (inside ? 0 : 10) + away;
      if ((inside || away <= 0.15) && (!best || rank < best.rank)) best = { rank, item };
    }
    return best?.item ?? null;
  }

  // Match this frame's people to the tracks. Returns [{index, person, track}].
  link(poses, t) {
    const found = [];
    poses.map((pose, index) => ({ index, person: person(pose, this.hand, this.aspect) }))
      .sort((a, b) => b.person.score - a.person.score)
      .forEach((item) => { // one entry per body
        if (found.every((other) => this.distance(item.person.hip, other.person.hip)
          > 0.5 * Math.max(item.person.torso, other.person.torso))) found.push(item);
      });
    this.tracks = this.tracks.filter((track) => t - track.seen <= LINK_GAP_S);
    const pairs = [];
    for (const track of this.tracks) {
      const reach = track.person.torso * (LINK_REACH + LINK_SPEED * (t - track.seen));
      for (const item of found) {
        const moved = this.distance(track.person.hip, item.person.hip);
        const size = item.person.torso / track.person.torso;
        if (moved <= reach && size >= 0.6 && size <= 1.7) {
          pairs.push({ cost: moved / reach + 0.5 * (1 - iou(track.person.box, item.person.box)), track, item });
        }
      }
    }
    const taken = new Set();
    pairs.sort((a, b) => a.cost - b.cost).forEach(({ track, item }) => {
      if (item.track || taken.has(track)) return;
      item.track = track;
      taken.add(track);
    });
    for (const item of found) {
      if (!item.track) {
        item.track = {
          id: this.nextId++, previous: null, peak: 0, raising: false, raisedAt: -Infinity,
          balls: [], riseStart: 0, heldAt: -Infinity, // ball sightings, and when they last took the ball up
        };
        this.tracks.push(item.track);
      }
      this.update(item.track, item.person, t);
    }
    return found;
  }

  update(track, now, t) {
    const { previous } = track, { lift } = now;
    if (lift === null || lift <= RAISE_LIFT) track.raising = false;
    else if (!track.raising) {
      track.raising = Boolean(previous && t - previous.t <= 1 && lift > previous.lift);
      if (track.raising) track.riseStart = t;
    }
    if (now.ball) track.balls.push({ t, at: [now.ball.x, now.ball.y], low: lift === null || lift <= RAISE_LIFT });
    while (track.balls.length && t - track.balls[0].t > 3 * BALL_BEFORE_S) track.balls.shift();
    if (track.raising) {
      track.peak = Math.max(track.peak, lift);
      track.raisedAt = t;
      // Held below the head just before, and moving with them: someone reaching for a rebound has no
      // ball until their arms are already up.
      const seen = track.balls.filter((ball) => ball.t >= track.riseStart - BALL_BEFORE_S);
      const moved = BALL_MOVED * now.torso;
      if (seen.some((a) => a.low && seen.some((b) => this.distance(a.at, b.at) > moved))) track.heldAt = t;
    }
    track.previous = lift === null ? null : { t, lift };
    track.person = now;
    track.seen = t;
  }

  // poses: [{landmarks, worldLandmarks}], t in seconds. Returns the index of the shooter, or -1.
  // Until someone raises the ball (locked is false) this is the nearest-looking, biggest person,
  // so that the dip before their first shot is not lost.
  select(poses, t) {
    const found = this.link(poses, t);
    if (this.pending) {
      this.pending.since ??= t;
      const hit = this.underTap(found, this.pending);
      if (hit) {
        this.lockedTrack = hit.track;
        this.byTap = true;
        this.pending = null;
      } else if (t - this.pending.since > TAP_WAIT_S) this.pending = null;
    }
    if (this.lockedTrack && !this.tracks.includes(this.lockedTrack)) {
      this.lockedTrack = null; // gone for good
      this.byTap = false;
    }
    const raising = found.filter((item) => item.track.raising)
      .sort((a, b) => b.person.lift - a.person.lift)[0];
    const locked = this.lockedTrack;
    // The one person taking the ball up, if there is exactly one.
    const holders = found.filter((item) => item.track.raising && item.track.heldAt === t);
    const holder = holders.length === 1 ? holders[0] : null;
    if (holder && !this.byTap && holder.track !== locked && !(locked && t - locked.heldAt <= TAKEOVER_AFTER_S)) {
      this.lockedTrack = holder.track;
    } else if (raising && (!locked || (!this.byTap && raising.track !== locked
      && t - locked.raisedAt > TAKEOVER_AFTER_S && raising.person.lift > locked.peak + TAKEOVER_MARGIN))) {
      this.lockedTrack = raising.track;
    }
    this.found = found;
    let chosen;
    if (this.lockedTrack) chosen = found.find((item) => item.track === this.lockedTrack);
    else {
      chosen = found.find((item) => item.track === this.current)
        ?? found.slice().sort((a, b) => b.person.torso - a.person.torso)[0];
    }
    this.current = this.lockedTrack ?? chosen?.track ?? null;
    return chosen ? chosen.index : -1;
  }
}

// As pose.py's one_euro: heavy smoothing for a still joint, light for a fast one.
const EURO_MIN_CUTOFF = 1.5, EURO_BETA = 30, EURO_SPEED_CUTOFF = 1, EURO_MAX_GAP_S = 0.25;
const share = (cutoff, dt) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));

export class OneEuro {
  constructor() { this.value = null; this.speed = null; this.t = 0; }

  // A RepDetector frame in, the same frame with its world joints filtered out. Empty frames pass through.
  push(frame) {
    if (!frame.valid) return frame;
    const dt = frame.t - this.t;
    if (!this.value || !(dt > 0 && dt <= EURO_MAX_GAP_S)) {
      this.value = frame.world.map((p) => [...p]);
      this.speed = frame.world.map(() => [0, 0, 0]);
    } else {
      const slow = share(EURO_SPEED_CUTOFF, dt);
      frame.world.forEach((point, j) => {
        const value = this.value[j], speed = this.speed[j];
        for (let k = 0; k < 3; k++) speed[k] += slow * ((point[k] - value[k]) / dt - speed[k]);
        const fast = share(EURO_MIN_CUTOFF + EURO_BETA * Math.hypot(...speed), dt);
        for (let k = 0; k < 3; k++) value[k] += fast * (point[k] - value[k]);
      });
    }
    this.t = frame.t;
    return { ...frame, world: this.value.map((p) => [...p]) };
  }
}

const filters = new WeakMap(); // each rep detector's own filter: two people are never mixed

const zeros = (n) => Array.from({ length: 33 }, () => Array(n).fill(0));

// One RepDetector frame for a person, or an empty frame if they were not seen.
export function toFrame(pose, t) {
  const world = pose?.worldLandmarks, image = pose?.landmarks;
  return {
    t,
    valid: Boolean(world),
    world: world ? world.map((p) => [p.x, p.y, p.z]) : zeros(3),
    image: image ? image.map((p) => [p.x, p.y]) : zeros(2),
    vis: world ? world.map((p) => p.visibility ?? 0) : Array(33).fill(0),
  };
}

// Everyone in view gets a rep detector of their own, so two people's motion is never mixed and nobody's dip
// is lost before they are chosen. Returns the finished shot of the chosen shooter, or null.
export function feedReps(detectors, lock, poses, t, newDetector) {
  lock.select(poses, t);
  const seen = new Map(lock.found.map(({ index, track }) => [track.id, poses[index]]));
  for (const id of seen.keys()) if (!detectors.has(id)) detectors.set(id, newDetector());
  let shot = null;
  for (const [id, detector] of detectors) {
    if (!lock.tracks.some((track) => track.id === id)) { detectors.delete(id); continue; }
    if (!filters.has(detector)) filters.set(detector, new OneEuro());
    const event = detector.push(filters.get(detector).push(toFrame(seen.get(id), t)));
    if (event && id === lock.trackId) shot = event;
  }
  return shot;
}
