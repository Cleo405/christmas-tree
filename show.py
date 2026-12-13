"""
The build show: the tree is made step by step, one hand gesture per part.

  1 fist, then open it        a seed of light falls and a magic circle spreads
  2 circle a finger           a ring of light climbs and the tree grows beneath it
  3 snap your fingers         the star lights up
  4 circle a finger again     the garland winds down the tree
  5 open both hands           gifts drop in
  6 heart with both hands     a reindeer appears and gallops around the tree
  7 wave                      snow pours from the star

`Show` only holds state and shapes. Each style reads the same numbers and draws
them its own way. When the show is over every part reads as complete, so the
styles need no special case for it.
"""
from __future__ import annotations

import math

import numpy as np

TAU = 2 * math.pi
rng = np.random.default_rng(31)

STEPS = [
    ("seed", "Make a fist, then open your hand"),
    ("grow", "Point and draw circles to grow the tree"),
    ("star", "Snap your fingers to light the star"),
    ("garland", "Draw circles again to wind the garland"),
    ("gifts", "Open both hands for the gifts"),
    ("deer", "Make a heart with both hands"),
    ("snow", "Wave for snow"),
]
NAMES = [name for name, _ in STEPS]

RING_TURNS = 0.8        # finger circles that draw the ring of light
GROW_TURNS = 2.6        # further circles that lift it to the top
GARLAND_TURNS = 2.8
FINALE = 4.0            # seconds of snow before the hands take over

RAINBOW = np.array([(255, 96, 190), (190, 90, 255), (84, 120, 255), (60, 215, 245), (110, 240, 150),
                    (255, 214, 90), (255, 150, 80)], float) / 255


def rainbow(u):
    """Smooth colour loop; u in turns."""
    u = np.asarray(u, float) % 1.0 * len(RAINBOW)
    i = np.floor(u).astype(int) % len(RAINBOW)
    f = (u - np.floor(u))[..., None]
    return RAINBOW[i] * (1 - f) + RAINBOW[(i + 1) % len(RAINBOW)] * f


# --------------------------------------------------------------------------- shapes
def magic_circle(spacing):
    """Points (x, z) of the pattern on the ground: rings, a snowflake and petals."""
    pts = []

    def line(x0, z0, x1, z1):
        n = max(2, int(math.hypot(x1 - x0, z1 - z0) / spacing))
        u = np.linspace(0, 1, n, endpoint=False)
        pts.append(np.stack([x0 + (x1 - x0) * u, z0 + (z1 - z0) * u], 1))

    def arc(cx, cz, r, a0=0.0, a1=TAU):
        a = np.linspace(a0, a1, max(3, int(r * abs(a1 - a0) / spacing)), endpoint=False)
        pts.append(np.stack([cx + r * np.cos(a), cz + r * np.sin(a)], 1))

    for r in (0.95, 1.95, 2.08, 3.35):
        arc(0, 0, r)
    for k in range(6):                          # snowflake
        a = k * TAU / 6
        at = lambda r, d=0.0: (r * math.cos(a + d), r * math.sin(a + d))
        line(*at(0.95), *at(1.95))
        for d in (-.22, .22):
            line(*at(1.30), *at(1.68, d))
    for k in range(12):                         # petals between the outer rings
        a = k * TAU / 12
        arc(2.70 * math.cos(a), 2.70 * math.sin(a), 0.62, a - 2.2, a + 2.2)
    return np.concatenate(pts)


class Deer:
    """A galloping reindeer as points in its own plane: x forward, y up, about 1.4 tall."""

    BODY = [((-.34, .61), (.26, .65), .085), ((-.32, .58), (-.14, .60), .095), ((.24, .68), (.43, .95), .05),
            ((.42, .97), (.62, .90), .042), ((.40, .98), (.31, 1.04), .02), ((-.42, .66), (-.54, .76), .03),
            ((.43, .99), (.34, 1.18), .016), ((.34, 1.18), (.38, 1.42), .016), ((.34, 1.18), (.20, 1.26), .014),
            ((.36, 1.30), (.49, 1.38), .014),
            ((.48, .99), (.55, 1.16), .016), ((.55, 1.16), (.68, 1.34), .016), ((.55, 1.16), (.70, 1.18), .014)]
    LEGS = [((.24, .56), 0.0, 1, .05), ((.20, .56), .7, 1, -.05), ((-.32, .54), 3.4, -1, .05), ((-.36, .54), 4.1, -1, -.05)]

    def __init__(self, density):
        self.seg, self.u, self.v = [], [], []
        shapes = [(math.dist(a, b), w) for a, b, w in self.BODY] + [(.25, .036), (.27, .024)] * len(self.LEGS)
        for i, (length, w) in enumerate(shapes):
            n = max(6, int((length + w) * (w * 2 + .02) * density))
            self.seg.append(np.full(n, i))
            self.u.append(rng.random(n))
            self.v.append(rng.uniform(-1, 1, n))
        self.seg, self.u, self.v = map(np.concatenate, (self.seg, self.u, self.v))
        self.n = len(self.seg)
        self.side = rng.uniform(-.05, .05, self.n)
        d = rng.normal(size=(self.n, 3))
        self.scatter = d / np.linalg.norm(d, axis=1, keepdims=True) * rng.uniform(.4, 1.8, (self.n, 1))

    def pose(self, phase):
        A, B, W, Z = [], [], [], []
        for a, b, w in self.BODY:
            A.append(a); B.append(b); W.append(w); Z.append(0.0)
        for (hx, hy), off, sign, z in self.LEGS:
            swing = .75 * math.sin(phase + off) + .12 * sign
            bend = .55 + .55 * math.cos(phase + off)
            knee = (hx + .25 * math.sin(swing), hy - .25 * math.cos(swing))
            low = swing - bend if sign > 0 else swing - bend * .8
            foot = (knee[0] + .27 * math.sin(low), knee[1] - .27 * math.cos(low))
            A += [(hx, hy), knee]; B += [knee, foot]; W += [.036, .024]; Z += [z, z]
        A, B, W, Z = np.array(A), np.array(B), np.array(W), np.array(Z)
        D = B - A
        N = np.stack([-D[:, 1], D[:, 0]], 1) / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
        s = self.seg
        xy = A[s] + D[s] * self.u[:, None] + N[s] * (self.v * W[s])[:, None]
        return xy, self.side * (W[s] > .03) + Z[s]

    def place(self, show, t, radius=2.3, lift=.72, scale=1.15):
        """World positions on its orbit around the tree."""
        xy, side = self.pose(t * 7.0)
        b = show.deer_angle
        out = np.array([math.cos(b), 0, math.sin(b)])
        ahead = np.array([-math.sin(b), 0, math.cos(b)])
        P = out * radius + ahead * (xy[:, :1] * scale) + out * (side[:, None] * scale)
        P[:, 1] = lift + xy[:, 1] * scale + .07 * math.sin(t * 7.0)
        away = (1 - show.deer) ** 2
        return P + self.scatter * away * 1.6 if away > 1e-4 else P


# --------------------------------------------------------------------------- gestures
class Wave:
    """A hand swinging from side to side."""

    def __init__(self):
        self.turn = None
        self.way = 0
        self.swings = []

    def __call__(self, x, size, now):
        if self.turn is None:
            self.turn = x
        d = x - self.turn
        if self.way == 0:
            if abs(d) > .5 * size:
                self.way, self.turn = (1 if d > 0 else -1), x
        elif d * self.way > 0:
            self.turn = x                       # still going the same way
        elif abs(d) > .5 * size:
            self.way, self.turn = -self.way, x
            self.swings.append(now)
        self.swings = [s for s in self.swings if now - s < 2.0]
        return len(self.swings) >= 2


class Held:
    """True once a condition has lasted for a while; short dropouts are forgiven."""

    def __init__(self, seconds, grace=.15):
        self.seconds, self.grace = seconds, grace
        self.since, self.seen = None, -10.0

    def __call__(self, yes, now):
        if yes:
            if self.since is None:
                self.since = now
            self.seen = now
        elif now - self.seen > self.grace:
            self.since = None
        return self.since is not None and self.seen - self.since >= self.seconds


def is_heart(a, b):
    """Index tips touching above, thumb tips touching below."""
    size = (a["size"] + b["size"]) / 2
    near = lambda k: np.linalg.norm(a[k] - b[k]) < .6 * size
    below = min(a["thumb"][1], b["thumb"][1]) - max(a["tip"][1], b["tip"][1])
    return bool(near("tip") and near("thumb") and below > .2 * size)


class Show:
    def __init__(self, new_circle, active=True):
        self.new_circle = new_circle            # makes a circle tracker for one hand
        self.restart() if active else self.finish()

    # --- state ---------------------------------------------------------------
    def restart(self):
        self.active = True
        self.step = 0
        self._set(0.0)

    def finish(self):
        self.active = False
        self.step = len(STEPS)
        self._set(1.0)

    def _set(self, v):
        self.seed = v                           # falling seed, 0 = in the sky, 1 = landed
        self.planted = v > 0
        self.floor = v                          # how far the magic circle has spread
        self.sprout = v                         # trunk
        self.turns = 0.0                        # finger circles drawn in this step
        self.grown, self.grown_t = v, v         # height of the tree that exists
        self.ring = 0.0                         # brightness of the climbing ring
        self.ring_arc = 0.0                     # how much of the ring has been drawn
        self.ring_spin = 0.0
        self.star = v > 0
        self.garland, self.garland_t = v, v     # wound from the top down
        self.gifts = 99.0 * v                   # seconds since they were called
        self.deer_on, self.deer = v > 0, v
        self.deer_angle = -1.9
        self.age, self.over = 0.0, 0.0
        self.auto = False                       # N pressed: the step plays by itself
        self.bursts = []
        self.clock = 0.0
        self._fresh()

    def _fresh(self):
        self.circles = {}
        self.wave = Wave()
        self.fists = {}
        self.pointed = {}
        self.ready = {}
        self.snap_hold = {}
        self.both = Held(.15)
        self.heart = Held(.25)
        self.palm = Held(1.0, .2)
        self.apart = False
        self.stamp = None

    @property
    def name(self):
        return NAMES[self.step] if self.active and self.step < len(STEPS) else ""

    @property
    def hint(self):
        return STEPS[self.step][1] if self.active and self.step < len(STEPS) else ""

    @property
    def progress(self):
        """0..1 for the steps that are drawn with circles, else None."""
        if self.name == "grow":
            return min(1.0, self.turns / (RING_TURNS + GROW_TURNS))
        if self.name == "garland":
            return min(1.0, self.turns / GARLAND_TURNS)
        return None

    def _next(self):
        self.step += 1
        self.age, self.turns, self.auto = 0.0, 0.0, False
        self._fresh()

    def _burst(self, kind, n, speed, life, up=.6, spread=0.0):
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d[:, 1] = np.abs(d[:, 1]) * up + .15
        self.bursts.append({"kind": kind, "t": 0.0, "life": life, "v": d * speed * rng.uniform(.3, 1, (n, 1)),
                            "end": rng.uniform(.55, 1, n), "c": rng.random(n),
                            "wait": rng.random(n) * spread})

    # --- driven by the gestures or the N key ------------------------------------
    def trigger(self, yaw=0.0):
        """The current step's gesture was made."""
        name = self.name
        if name == "seed":
            self.planted = True
        elif name == "star":
            self.star = True
            self._burst("star", 110, 2.2, 1.1)
        elif name == "gifts":
            self.gifts = 1e-3
        elif name == "deer":
            self.deer_on = True
            self.deer_angle = yaw - math.pi / 2 - .75       # enters in front, left of the tree
        elif name == "snow":
            if self.over == 0:
                self.over = 1e-3
                self._burst("star", 1000, 3.1, 4.6, up=1.0, spread=2.2)
            return
        else:
            return
        self._next()

    def skip_step(self, yaw=0.0):
        """Play the current step without a gesture."""
        if self.name in ("grow", "garland"):
            self.auto = True
        else:
            self.trigger(yaw)

    def _circled(self, angle):
        self.turns += abs(angle) / TAU
        self.ring_spin += angle
        if self.name == "grow":
            self.ring_arc = min(1.0, self.turns / RING_TURNS)
            self.grown_t = float(np.clip((self.turns - RING_TURNS) / GROW_TURNS, 0, 1))
            if self.grown_t >= 1:
                self._next()
        elif self.name == "garland":
            self.garland_t = float(np.clip(self.turns / GARLAND_TURNS, 0, 1))
            if self.garland_t >= 1:
                self._next()

    def apply_hands(self, hands, now, stamp, yaw=0.0):
        """hands: {"left": hand, "right": hand}; either hand can do every one-hand gesture."""
        if not self.active or stamp == self.stamp:
            return
        self.stamp = stamp
        name = self.name
        if name == "seed":
            for side, h in hands.items():
                if h["gesture"] == "fist":
                    self.fists[side] = now
                elif h["gesture"] == "open" and now - self.fists.get(side, -10) < 1.0:
                    return self.trigger(yaw)
            # opening blurs the hand and can hide the fist: a palm held open counts too
            if self.palm(any(h["gesture"] == "open" for h in hands.values()), stamp):
                return self.trigger(yaw)
        elif name in ("grow", "garland"):
            for side, h in hands.items():
                c = self.circles.setdefault(side, self.new_circle())
                if h["gesture"] in ("point", "pinch"):
                    self.pointed[side] = stamp
                if stamp - self.pointed.get(side, -10) < .3:        # a fast finger blurs: forgive brief misreads
                    self._circled(c(h["tip"], h["size"], stamp, .9))
                    if self.name != name:
                        return
                elif stamp - c.moved_at > c.PAUSE:
                    c.reset()
        elif name == "star":
            for side, h in hands.items():
                # thumb pressed against a middle finger that is not curled into a fist...
                held = self.snap_hold.setdefault(side, Held(.08, .07))
                if held(h["snap"] < .38 and h["reach"] > .5 and h["gesture"] != "point", stamp):
                    self.ready[side] = held.seen
                # ...that then slides off it quickly
                if h["snap"] > .55 and stamp - self.ready.get(side, -10) < .45:
                    return self.trigger(yaw)
        elif name == "gifts":
            opened = len(hands) == 2 and all(h["gesture"] == "open" for h in hands.values())
            self.apart |= not opened            # they have to open, not just already be open
            if self.both(opened and self.apart, stamp):
                return self.trigger(yaw)
        elif name == "deer":
            if self.heart(len(hands) == 2 and is_heart(*hands.values()), stamp):
                return self.trigger(yaw)
        elif name == "snow":
            # any loose hand will do; which one hardly matters and the tracker often loses it
            h = next(iter(hands.values())) if len(hands) == 1 else None
            if h and h["gesture"] != "point" and self.age > .5 and self.wave(float(h["center_a"][0]), h["size"], stamp):
                return self.trigger(yaw)

    # --- animation -------------------------------------------------------------
    def update(self, dt):
        """Returns True in the frame where the show ends."""
        self.clock += dt
        self.deer_angle += .5 * dt
        for b in self.bursts:
            b["t"] += dt
        self.bursts = [b for b in self.bursts if b["t"] < b["life"]]
        if not self.active:
            return False
        self.age += dt
        if self.planted and self.seed < 1:
            self.seed = min(1.0, self.seed + dt / .55)
            if self.seed >= 1:
                self._burst("floor", 130, 1.9, .9)
        if self.seed >= 1:
            self.floor = min(1.0, self.floor + dt / 1.3)
        if self.floor > .35:
            self.sprout = min(1.0, self.sprout + dt / .8)
        if self.auto:
            self._circled(dt * 1.7 * TAU)
        self.ring_spin += .8 * dt
        # follow the finger smoothly, and never faster than is nice to watch
        ease = 1 - math.exp(-6 * dt)
        if self.floor > .5:
            self.grown += min((self.grown_t - self.grown) * ease, .55 * dt)
            if self.grown_t >= 1 and self.grown > .99:
                self.grown = 1.0
        if self.grown >= 1:
            self.garland += min((self.garland_t - self.garland) * ease, .55 * dt)
            if self.garland_t >= 1 and self.garland > .99:
                self.garland = 1.0
        ring_on = self.ring_arc > 0 and self.grown < 1
        self.ring += ((1.0 if ring_on else 0.0) - self.ring) * (1 - math.exp(-(8 if ring_on else 3) * dt))
        if self.gifts > 0:
            self.gifts += dt
        if self.deer_on:
            self.deer = min(1.0, self.deer + dt / 1.2)
        if self.over > 0:
            self.over += dt
            if self.over > FINALE:
                self.active = False
                self.step = len(STEPS)
                return True
        return False

    def gift_out(self, i):
        return self.gifts > .12 + .28 * i

    def sparks(self, star_y):
        """Flying sparks: positions, colour position 0..1, brightness 0..1; None if there are none."""
        out = []
        for b in self.bursts:
            t = b["t"] - b["wait"]
            u = t / (b["life"] - b["wait"]) / b["end"]
            P = b["v"] * ((1 - np.exp(-1.6 * np.maximum(t, 0))) / 1.6)[:, None]
            P[:, 1] += (star_y if b["kind"] == "star" else .1) - .45 * t * t
            m = (t > 0) & (u < 1) & (P[:, 1] > 0)
            out.append((P[m], b["c"][m], (1 - u[m]) ** .7))
        return tuple(np.concatenate(x) for x in zip(*out)) if out else None
