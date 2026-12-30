// Which of several people is the shooter, live. The same rules as app/tracking.py:
// follow people by their hips, and lock on to the one whose wrist rises above their head.
const RAISE_LIFT = 0.2; // the wrist this far above the nose (in torso lengths) is a raised arm
const LINK_REACH = 1.0; // torso lengths a hip may move between frames...
const LINK_SPEED = 3.0; // ...plus this many per second in between
const LINK_GAP_S = 1.5; // unseen for longer than this and the person is forgotten
const TAKEOVER_AFTER_S = 8; // the locked player has not shot for this long...
const TAKEOVER_MARGIN = 0.5; // ...and someone else reaches this much higher
const TAP_WAIT_S = 1;
const WRIST = { left: 15, right: 16 };

export function person(pose, hand, aspect) {
  const points = pose.landmarks;
  const visibility = (j) => points[j].visibility ?? 1;
  const mid = (a, b) => [(points[a].x + points[b].x) / 2, (points[a].y + points[b].y) / 2];
  const hip = mid(23, 24), shoulders = mid(11, 12);
  const torso = Math.max(Math.hypot((shoulders[0] - hip[0]) * aspect, shoulders[1] - hip[1]), 1e-3);
  let seen = points.filter((_, j) => visibility(j) > 0.5);
  if (!seen.length) seen = points;
  const xs = seen.map((p) => p.x), ys = seen.map((p) => p.y);
  const wrist = WRIST[hand];
  return {
    hip, torso,
    box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)],
    lift: visibility(wrist) > 0.5 ? (points[0].y - points[wrist].y) / torso : null,
    score: points.reduce((sum, _, j) => sum + visibility(j), 0) / points.length,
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
        if (moved <= reach && size >= 0.6 && size <= 1.7) pairs.push({ cost: moved / reach, track, item });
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
        item.track = { id: this.nextId++, previous: null, peak: 0, raising: false, raisedAt: -Infinity };
        this.tracks.push(item.track);
      }
      this.update(item.track, item.person, t);
    }
    return found;
  }

  update(track, now, t) {
    const { previous } = track, { lift } = now;
    if (lift === null || lift <= RAISE_LIFT) track.raising = false;
    else if (!track.raising) track.raising = Boolean(previous && t - previous.t <= 1 && lift > previous.lift);
    if (track.raising) {
      track.peak = Math.max(track.peak, lift);
      track.raisedAt = t;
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
    if (raising && (!locked || (!this.byTap && raising.track !== locked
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
    const event = detector.push(toFrame(seen.get(id), t));
    if (event && id === lock.trackId) shot = event;
  }
  return shot;
}
