"""
"Neon" look for the Christmas tree: a tree of coloured pixel blocks with glitch
lines and scraps of code, crystal ornaments, a crystal star, orbiting light
rings and glass gift boxes on a vivid blue background.

It reads the same control state as the ASCII look (growth, yaw, pitch, zoom,
explode, snow), so every gesture works in both styles.
"""
from __future__ import annotations

import math

import numpy as np
import pygame

TAU = 2 * math.pi
CAM_DIST = 9.0
TARGET_Y = 1.95

TREE_Y0, TREE_Y1 = 1.15, 4.05       # bottom / top of the foliage
VOXEL = 0.112
STAR_Y = TREE_Y1 + 0.46

BLACK, INK, NAVY = (4, 6, 18), (8, 22, 48), (10, 34, 78)
TEALS = [(14, 62, 74), (18, 86, 92), (28, 124, 112), (36, 158, 136), INK, BLACK]
BLUES = [(12, 30, 92), (20, 48, 168), (24, 84, 240), (44, 60, 120), NAVY, INK, BLACK]
YELLOW, AMBER, TANGERINE = (255, 214, 30), (255, 168, 16), (255, 106, 24)
SCARLET, MAGENTA, ROSE = (238, 34, 20), (255, 48, 214), (206, 44, 92)
CYAN, SKY, ICE, LIME = (44, 236, 255), (92, 176, 250), (178, 206, 255), (40, 250, 60)
VIOLET = (150, 70, 235)

# ornaments shimmer through these
IRIDESCENT = np.array([(245, 248, 255), (70, 226, 255), (60, 140, 255), (168, 96, 255), (255, 84, 214),
                       (255, 160, 110), (255, 232, 140), (176, 226, 255)], float)

# angle(deg), distance from trunk, size, yaw(deg)
GIFTS = [(238, 2.15, 0.66, 18), (302, 2.15, 0.66, -14), (20, 2.2, 0.56, 30), (95, 2.15, 0.62, 5), (165, 2.2, 0.56, -25)]


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ease_out_back(t):
    t = np.clip(t, 0, 1)
    return 1 + 2.70158 * (t - 1) ** 3 + 1.70158 * (t - 1) ** 2


def bounce(t):
    """Height (1 -> 0) of something dropped that bounces twice."""
    if t < 0.5:
        return 1 - (t / 0.5) ** 2
    if t < 0.8:
        return 0.16 * (1 - ((t - 0.65) / 0.15) ** 2)
    return 0.04 * max(0.0, 1 - ((t - 0.9) / 0.1) ** 2)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def rot_y(P, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([P[..., 0] * c - P[..., 2] * s, P[..., 1], P[..., 0] * s + P[..., 2] * c], -1)


def tree_radius(y):
    """Outline of the foliage: a cone cut into four stepped tiers."""
    v = np.clip((y - TREE_Y0) / (TREE_Y1 - TREE_Y0), 0, 1)
    return (1.55 * (1 - v) ** 0.92 + 0.10) * (1.06 - 0.24 * ((v * 4) % 1.0))


class NeonStyle:
    def __init__(self, width, height, seed=5):
        self.W, self.H = width, height
        self.rng = np.random.default_rng(seed)
        self.surface = pygame.Surface((width, height), 0, 32)
        self.tiles = []                 # (kind, colour)
        self.tile_index = {}
        self.cache = {}                 # sprite key -> Surface
        self.orbs = {}
        self._build_blocks()
        self._build_rings()
        self._build_bars()
        self._build_gems(26)
        self._build_star()
        self._build_gifts()
        self._build_ground()
        self._build_snow(1100)
        self._build_background()

    # ------------------------------------------------------------------ building
    def _tile(self, kind, color):
        key = (kind, tuple(color))
        if key not in self.tile_index:
            self.tile_index[key] = len(self.tiles)
            self.tiles.append(key)
        return self.tile_index[key]

    def _build_blocks(self):
        rng = self.rng
        # foliage: the outer shell of a voxelised cone, plus a floor under it
        P = []
        n = int(2.0 / VOXEL)
        gx, gz = np.meshgrid(np.arange(-n, n + 1) * VOXEL, np.arange(-n, n + 1) * VOXEL)
        gr = np.hypot(gx, gz)
        for i, y in enumerate(np.arange(TREE_Y0, TREE_Y1, VOXEL)):
            R = float(tree_radius(y))
            m = (gr <= R) if i == 0 else (gr <= R) & (gr > R - 2.1 * VOXEL)
            P.append(np.stack([gx[m], np.full(m.sum(), y), gz[m]], 1))
        P = np.concatenate(P)
        r = np.hypot(P[:, 0], P[:, 2])
        th = np.arctan2(P[:, 2], P[:, 0])

        # rectangular patches of "source code" wrapped onto the surface
        code_colors = [(235, 240, 255), CYAN, YELLOW, MAGENTA, (90, 220, 235), SCARLET]
        patches = [(rng.uniform(-math.pi, math.pi), rng.uniform(TREE_Y0 + .25, TREE_Y1 - .6),
                    rng.uniform(.30, .60), rng.uniform(.12, .26), code_colors[i % len(code_colors)]) for i in range(20)]
        pick = lambda options: options[rng.integers(len(options))]
        tile = np.empty(len(P), int)
        for i in range(len(P)):
            y, a = P[i, 1], th[i]
            warm = math.cos(a) < 0.1                 # one half teal/yellow, the other blue/magenta
            color, kind = pick(TEALS if warm else BLUES), "flat"
            swirl = (a / TAU * 2 + y * 0.8) % 1.0    # diagonal ribbons
            q = rng.random()
            if swirl < .15 and q < .74:
                color = pick([YELLOW, YELLOW, AMBER, TANGERINE] if warm else [MAGENTA, VIOLET, ROSE, MAGENTA])
            elif .15 <= swirl < .23 and q < .65:
                color = BLACK
            elif .48 <= swirl < .56 and q < .70:
                color = pick([CYAN, SKY, ICE, SKY])
            elif .56 <= swirl < .63 and q < .60:
                color = pick([SCARLET, SCARLET, TANGERINE, ROSE])
            elif q > .965:
                color = pick([LIME, CYAN, SCARLET, MAGENTA, AMBER])
            else:
                for pa, py, dw, dh, ink in patches:
                    da = (a - pa + math.pi) % TAU - math.pi
                    if abs(da) < dw and abs(y - py) < dh:
                        kind, color = "code", ink
                        break
            tile[i] = self._tile(kind, color)

        # trunk and its dark, uneven foot
        T, TT = [], []
        for y in np.arange(0.0, TREE_Y0 + VOXEL, VOXEL):
            w = 0.56 if y < VOXEL else 0.30
            for x in np.arange(-w, w + .01, VOXEL):
                for z in np.arange(-w, w + .01, VOXEL):
                    if max(abs(x), abs(z)) < w - 1.5 * VOXEL or (w > .5 and rng.random() < .35):
                        continue
                    T.append((x, y, z))
                    TT.append(self._tile("flat", pick([(44, 12, 92), (60, 14, 70), (24, 16, 96), (92, 16, 66), INK, BLACK])))
        self.n_trunk = len(T)
        self.bP = np.concatenate([np.array(T), P])
        self.bT = np.concatenate([np.array(TT), tile])
        N = np.stack([self.bP[:, 0], np.zeros(len(self.bP)), self.bP[:, 2]], 1)
        self.bN = unit(N)
        self.bP += self.bN * rng.uniform(0, .05, (len(self.bP), 1))      # ragged outline
        self.bS = VOXEL * rng.uniform(1.12, 1.45, len(self.bP))
        self.bX = self._offsets(len(self.bP), .8, 3.2)

    def _offsets(self, n, lo, hi):
        d = unit(self.rng.normal(size=(n, 3)))
        d[:, 1] = d[:, 1] * .6 + .45
        return d * self.rng.uniform(lo, hi, (n, 1))

    def _build_rings(self):
        ang, kind, ring = [], [], []
        for k, n in enumerate((210, 260)):
            a = np.arange(n) / n
            col = np.select([(a * 5 % 1) < .45, (a * 5 % 1) < .72], [0, 1], 2)        # white / pink / cyan runs
            keep = (a * 7 + k * .3) % 1 > .07
            ang.append(a[keep]); kind.append(col[keep]); ring.append(np.full(keep.sum(), k))
        self.rA, self.rC, self.rK = map(np.concatenate, (ang, kind, ring))
        self.ring_y, self.ring_r = np.array([2.80, 1.70]), np.array([1.45, 1.95])
        self.ring_colors = [(255, 255, 255), (255, 130, 240), (90, 235, 255)]

    def _build_bars(self):
        """Stacks of thin horizontal glitch lines that hug the tree."""
        rng = self.rng
        P, C, W = [], [], []
        for _ in range(34):
            y, a = rng.uniform(TREE_Y0 + .1, TREE_Y1 - .5), rng.uniform(0, TAU)
            color = [MAGENTA, CYAN, YELLOW, SCARLET, CYAN, MAGENTA][rng.integers(6)]
            r, w = float(tree_radius(y)) + .12, rng.uniform(.35, .95)
            for j in range(rng.integers(3, 7)):
                P.append((r * math.cos(a), y - j * .052, r * math.sin(a)))
                C.append(color)
                W.append(w * rng.uniform(.6, 1.1))
        self.lP, self.lC, self.lW = np.array(P), C, np.array(W)
        self.lPh = rng.uniform(0, 10, len(P))
        self.lX = self._offsets(len(P), .8, 3.0)

    def _build_gems(self, count):
        rng = self.rng
        k = np.arange(6) * TAU / 6
        V = [(0, 1.0, 0)]
        V += [(.40 * math.cos(a), .52, .40 * math.sin(a)) for a in k + TAU / 12]
        V += [(.66 * math.cos(a), .06, .66 * math.sin(a)) for a in k]
        V += [(0, -1.0, 0)]
        self.gV = np.array(V)
        F = []
        for i in range(6):
            j = (i + 1) % 6
            u0, u1, b0, b1 = 1 + i, 1 + j, 7 + i, 7 + j
            F += [(0, u0, u1), (u0, b1, u1), (u0, b0, b1), (13, b1, b0)]
        F = np.array(F)
        # wind every facet outwards, so its screen area tells front from back
        A, B, C = self.gV[F[:, 0]], self.gV[F[:, 1]], self.gV[F[:, 2]]
        inward = (np.cross(B - A, C - A) * (A + B + C)).sum(1) < 0
        F[inward] = F[inward][:, [0, 2, 1]]
        self.gF = F
        v = (np.arange(count) + rng.uniform(.2, .8, count)) / count
        y = TREE_Y0 - .05 + (TREE_Y1 - TREE_Y0 - .25) * v ** 1.25
        a = np.arange(count) * 2.39996
        r = tree_radius(y) + .13
        self.gC = np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
        self.gS = rng.uniform(.18, .29, count) * (1.1 - .35 * v)
        self.gPh = rng.uniform(0, TAU, count)
        self.gT = rng.uniform(.62, .84, count)
        self.gp = np.zeros(count)
        self.gX = self._offsets(count, 1.0, 2.8)

    def _build_star(self, Ro=.40, Ri=.17):
        a = math.pi / 2 + np.arange(10) * TAU / 10
        r = np.where(np.arange(10) % 2 == 0, Ro, Ri)
        self.sV = np.concatenate([np.stack([r * np.cos(a), r * np.sin(a), np.zeros(10)], 1), [(0, 0, -.14), (0, 0, .14)]])
        self.sp = 0.0

    def _build_gifts(self):
        n = len(GIFTS)
        self.fT = np.linspace(.88, .97, n)
        self.fp = np.zeros(n)
        self.fX = self._offsets(n, 1.2, 2.4)

    def _build_ground(self):
        rng, n = self.rng, 420
        r, a = 3.4 * np.sqrt(rng.random(n)), rng.random(n) * TAU
        self.dP = np.stack([r * np.cos(a), np.zeros(n), r * np.sin(a)], 1)
        colors = [(4, 22, 150), (2, 40, 190), (0, 30, 120), (0, 96, 235), (30, 160, 255), MAGENTA, (255, 214, 190), CYAN]
        self.dC = [colors[i] for i in rng.choice(len(colors), n, p=[.28, .24, .16, .12, .08, .06, .03, .03])]
        self.dW = rng.uniform(.25, 1.25, n)
        self.dH = rng.uniform(.018, .05, n)

    def _build_snow(self, n):
        rng = self.rng
        r, a = 4.4 * np.sqrt(rng.random(n)), rng.random(n) * TAU
        self.nP = np.stack([r * np.cos(a), rng.uniform(0, 7, n), r * np.sin(a)], 1)
        self.nV = rng.uniform(.35, .85, n)
        self.nK = rng.integers(0, 3, n)

    def _build_background(self):
        W, H, rng = self.W, self.H, self.rng
        v = np.linspace(0, 1, H)[:, None]
        top, mid, low = np.array([0, 66, 255]), np.array([0, 84, 250]), np.array([14, 158, 255])
        col = np.where(v < .55, top + (mid - top) * v / .55, mid + (low - mid) * (v - .55) / .45)
        bg = np.broadcast_to(col[None], (W, H, 3)).astype(np.uint8)
        self.bg = pygame.Surface((W, H), 0, 32)
        pygame.surfarray.blit_array(self.bg, bg)
        self.streaks = [(rng.uniform(0, W), int(rng.uniform(.12, .82) * H), int(rng.uniform(40, 220)), rng.uniform(-14, 14),
                         [(60, 190, 255), (60, 190, 255), (40, 130, 255), (215, 90, 240)][rng.integers(4)]) for _ in range(30)]

    # ------------------------------------------------------------------ sprites
    # A sprite key packs (group, id, width, height) into one int, so thousands of
    # them can be depth-sorted in numpy and drawn with a single blits() call.
    @staticmethod
    def _key(group, ident, w, h):
        return (((group * 4096 + ident) * 1024 + w) * 1024) + h

    def _sprite(self, key):
        s = self.cache.get(key)
        if s is None:
            if len(self.cache) > 6000:
                self.cache.clear()
            h, w, rest = key % 1024, (key // 1024) % 1024, key // (1024 * 1024)
            group, ident = rest // 4096, rest % 4096
            s = pygame.Surface((max(w, 1), max(h, 1)), 0, 32)
            if group == 0:
                self._paint_block(s, ident // 4, ident % 4)
            elif group == 1:
                s.fill(self.ring_colors[ident])
            elif group == 2:
                s.fill([MAGENTA, CYAN, YELLOW, SCARLET][ident])
            else:
                s.fill([(255, 255, 255), (170, 225, 255), (110, 240, 255)][ident])
            self.cache[key] = s
        return s

    def _paint_block(self, s, tile, shade):
        kind, color = self.tiles[tile]
        k = (1.0, .84, .66, .48)[shade]
        w, h = s.get_size()
        dim = lambda c, f=1.0: tuple(int(min(255, v * k * f)) for v in c)
        if kind == "code" and h >= 6:
            s.fill(dim((8, 24, 56)))
            row, r = max(3, h // 4), np.random.default_rng(tile * 97 + w)
            for y in range(1, h - 1, row):
                x = 0
                while x < w:
                    run = int(r.integers(1, max(3, w // 4)))
                    if r.random() < .75:
                        s.fill(dim(color), (x, y, run, max(1, row - 2)))
                    x += run + 1
        else:
            s.fill(dim(color))
            s.fill(dim(color, 1.18), (0, 0, w, 1))          # bevel keeps neighbouring blocks readable
            s.fill(dim(color, .72), (0, h - 1, w, 1))
            s.fill(dim(color, .78), (w - 1, 0, 1, h))

    def _orb(self, color, radius):
        """Soft shaded ball."""
        radius = int(np.clip(radius // 2 * 2, 4, 160))
        key = (color, radius)
        if key not in self.orbs:
            if len(self.orbs) > 400:
                self.orbs.clear()
            d = radius * 2
            s = pygame.Surface((d, d), pygame.SRCALPHA)
            ax = (np.arange(d) + .5 - radius) / radius
            x, y = np.meshgrid(ax, ax, indexing="ij")
            rr = np.hypot(x, y)
            light = np.clip(1.15 - .75 * np.hypot(x + .3, y + .35), .25, 1.15)
            pygame.surfarray.pixels3d(s)[:] = np.clip(np.array(color) * light[..., None], 0, 255).astype(np.uint8)
            pygame.surfarray.pixels_alpha(s)[:] = (np.clip((1 - rr) * 5, 0, 1) * 255).astype(np.uint8)
            self.orbs[key] = s
        return self.orbs[key]

    # ------------------------------------------------------------------ per frame
    def _project(self, P):
        """World -> (screen xy, depth, pixels per unit)."""
        P = np.asarray(P, float)
        x = P[..., 0] * self.cy + P[..., 2] * self.sy
        z = -P[..., 0] * self.sy + P[..., 2] * self.cy
        y = P[..., 1] - TARGET_Y
        z2 = np.maximum(-y * self.sp_ + z * self.cp + CAM_DIST, .4)
        k = self.f / z2
        return self.W * .5 + x * k, self.H * .51 - (y * self.cp + z * self.sp_) * k, z2, k

    def _burst(self, P, X, a, t):
        if a < 1e-3:
            return P
        Q = P + X * a
        Q = rot_y(Q, a * 1.4 * np.linalg.norm(X, axis=-1) / 3)
        Q[..., 1] += .18 * a * np.sin(t * 1.3 + X[..., 0] * 3)
        return Q

    @staticmethod
    def _step(p, show, dt, speed):
        return np.clip(p + np.where(show, 1, -1) * dt * speed, 0, 1)

    def render(self, ctl, t, dt, glow=True):
        S, W, H = self.surface, self.W, self.H
        g, a = ctl.growth, ctl.explode
        self.cy, self.sy = math.cos(ctl.yaw), math.sin(ctl.yaw)
        self.cp, self.sp_ = math.cos(ctl.pitch), math.sin(ctl.pitch)
        self.f = H * 1.36 * ctl.zoom
        e = float(smoothstep(0, .6, g))
        s = .13 + .87 * e

        S.blit(self.bg, (0, 0))
        for x, y, w, v, c in self.streaks:
            S.fill(c, (int((x + v * t) % (W + w)) - w, y, w, 2))
        self._draw_ground(S)

        keys, xs, ys, zs = [], [], [], []

        def add(key, x, y, z):
            keys.append(key); xs.append(x); ys.append(y); zs.append(z)

        # --- pixel blocks
        shown = np.ones(len(self.bP), bool)
        if a < .05:     # intact tree: skip blocks on the far side
            shown &= (-self.bN[:, 0] * self.sy + self.bN[:, 2] * self.cy) * self.cp < .35
        i = np.nonzero(shown)[0]
        P = self._burst(self.bP[i] * s, self.bX[i], a, t)
        x, y, z, k = self._project(P)
        size = np.clip(np.round(self.bS[i] * s * k).astype(np.int64), 2, 90)
        n = self.bN[i]
        facing = n[:, 0] * self.cy + n[:, 2] * self.sy       # light comes from the left
        shade = np.digitize(facing + (z - CAM_DIST) * .12, [.35, .75, 1.05])
        add(self._key(0, self.bT[i] * 4 + shade, size, size), x - size / 2, y - size / 2, z)

        # --- light rings
        reveal = float(smoothstep(.50, .74, g))
        i = np.nonzero(self.rA <= reveal)[0] if reveal > 0 else np.zeros(0, int)
        glow_pts = []
        if len(i):
            kk = self.rK[i]
            ang = (self.rA[i] + t * np.where(kk == 0, .05, -.04)) * TAU
            R = self.ring_r[kk] * (1 + .9 * a) * s
            Pr = np.stack([R * np.cos(ang), self.ring_y[kk] * s + .10 * np.sin(ang + kk * 2 + t * .4), R * np.sin(ang)], 1)
            x, y, z, k = self._project(Pr)
            w = np.clip((.085 * k).astype(np.int64), 3, 60)
            h = np.clip((.034 * k).astype(np.int64), 2, 24)
            x, y = np.round(x / 4) * 4, np.round(y / 4) * 4     # stair-stepped, like pixel art
            add(self._key(1, self.rC[i], w, h), x - w / 2, y, z)
            front = z < CAM_DIST - .2
            glow_pts = list(zip(x[front].tolist(), y[front].tolist(), self.rC[i][front].tolist()))

        # --- glitch lines: jump sideways a few times a second
        if e > .5:
            beat = np.floor(t * 2.5 + self.lPh)
            on = np.sin(beat * 12.9898 + self.lPh * 78.233) > -.45
            x, y, z, k = self._project(self._burst(self.lP * s, self.lX, a, t))
            on &= z < CAM_DIST + .3
            i = np.nonzero(on)[0]
            w = np.clip((self.lW[i] * k[i]).astype(np.int64) // 4 * 4, 4, 400)
            cid = np.array([[MAGENTA, CYAN, YELLOW, SCARLET].index(c) for c in self.lC])[i]
            jump = np.sin(beat[i] * 4.1 + self.lPh[i]) * 9
            h = np.clip((.02 * k[i]).astype(np.int64), 1, 8)
            add(self._key(2, cid, w, h), x[i] - w / 2 + jump, y[i], z[i])

        # --- square snow
        self.nP[:, 1] = (self.nP[:, 1] - self.nV * dt * (.5 + 1.3 * ctl.snow)) % 7.0
        m = int(len(self.nP) * ctl.snow * .8)
        if m:
            Q = self.nP[:m].copy()
            Q[:, 0] += .18 * np.sin(t * .7 + np.arange(m))
            x, y, z, k = self._project(Q)
            w = np.clip((.034 * k).astype(np.int64), 2, 14)
            add(self._key(3, self.nK[:m], w, w), x, y, z)

        keys, xs, ys, zs = map(np.concatenate, (keys, xs, ys, zs))
        ok = (xs > -400) & (xs < W) & (ys > -90) & (ys < H)
        keys, xs, ys, zs = keys[ok], xs[ok], ys[ok], zs[ok]
        order = np.argsort(-zs, kind="stable")
        zsorted = -zs[order]
        sprites = list(zip(keys[order].tolist(), zip(xs[order].astype(int).tolist(), ys[order].astype(int).tolist())))

        # solid objects are drawn in between the sprites, back to front
        solids = self._gems(g, a, s, t, dt) + self._gifts(g, a, t, dt) + self._star(g, a, s, t, dt, ctl.yaw)
        solids.sort(key=lambda o: -o[0])
        done = 0
        sprite = self._sprite
        for depth, draw in solids:
            upto = int(np.searchsorted(zsorted, -depth))
            if upto > done:
                S.blits([(sprite(q), xy) for q, xy in sprites[done:upto]], False)
                done = upto
            draw(S)
        S.blits([(sprite(q), xy) for q, xy in sprites[done:]], False)

        if glow and glow_pts:
            q = 10
            low = pygame.Surface((W // q, H // q), 0, 32)
            for x, y, c in glow_pts:
                low.fill([(84, 84, 104), (104, 36, 92), (26, 92, 108)][c], (x / q - 1, y / q - 1, 3, 3))
            low = pygame.transform.smoothscale(pygame.transform.smoothscale(low, (W // 24, H // 24)), (W // 4, H // 4))
            S.blit(pygame.transform.smoothscale(low, (W, H)), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self._tear(S, t, a)
        return S

    def _draw_ground(self, S):
        x, y, z, k = self._project(self.dP)
        w, h = (self.dW * k).astype(int), np.maximum(2, self.dH * k).astype(int)
        for i in np.argsort(-z):
            S.fill(self.dC[i], (int(x[i] - w[i] / 2), int(y[i]), int(w[i]), int(h[i])))

    def _tear(self, S, t, a):
        """Every few seconds a handful of rows slip sideways for a moment."""
        phase = t % 3.6
        if phase > .16 and not .5 < phase < .58:
            return
        r = np.random.default_rng(int(t * 14))
        for _ in range(4 + int(6 * a)):
            y, h = int(r.integers(0, self.H - 30)), int(r.integers(4, 26))
            S.blit(S.subsurface((0, y, self.W, h)).copy(), (int(r.integers(-16, 17)), y))

    @staticmethod
    def _shimmer(u, white):
        """Iridescent colour for a position u on the colour loop."""
        u = np.asarray(u, float) % 1.0 * len(IRIDESCENT)
        i = np.floor(u).astype(int) % len(IRIDESCENT)
        f = (u - np.floor(u))[..., None]
        c = IRIDESCENT[i] * (1 - f) + IRIDESCENT[(i + 1) % len(IRIDESCENT)] * f
        w = np.asarray(white, float)[..., None]
        return np.clip(c * (1 - w) + 255 * w, 0, 255).astype(int)

    def _gems(self, g, a, s, t, dt):
        self.gp = self._step(self.gp, g >= self.gT, dt, 2.2)
        C = self._burst(self.gC * s, self.gX, a, t)
        out = []
        for i in np.nonzero(self.gp > .01)[0]:
            scale = self.gS[i] * float(ease_out_back(self.gp[i])) * s
            V = rot_y(self.gV * scale, t * .7 + self.gPh[i]) + C[i]
            x, y, z, _ = self._project(V)
            out.append((float(z.mean()) - .12, self._facets(x, y, z, self.gF, i * .13 + t * .10)))
        return out

    def _facets(self, x, y, z, F, phase, spread=.37):
        fx, fy = x[F], y[F]
        area = (fx[:, 1] - fx[:, 0]) * (fy[:, 2] - fy[:, 0]) - (fx[:, 2] - fx[:, 0]) * (fy[:, 1] - fy[:, 0])
        order = np.nonzero(area < 0)[0]
        tone = area / (np.abs(area).max() + 1e-6)
        col = self._shimmer(np.arange(len(F)) * spread + phase + tone * .25, np.clip(np.abs(tone) - .7, 0, .3) * 1.2)
        polys = [(tuple(col[j].tolist()), list(zip(fx[j].tolist(), fy[j].tolist()))) for j in order]

        def draw(S):
            for c, pts in polys:
                pygame.draw.polygon(S, c, pts)
            for _, pts in polys:
                pygame.draw.aalines(S, (226, 238, 255), True, pts)
        return draw

    def _star(self, g, a, s, t, dt, yaw):
        self.sp = float(self._step(self.sp, g >= .86, dt, 1.8))
        if self.sp < .01:
            return []
        k = float(ease_out_back(self.sp)) * s
        # sways towards the viewer instead of spinning edge-on
        V = rot_y(self.sV * k, yaw + .55 * math.sin(t * .8))
        V = V + np.array([0, STAR_Y * s + .25 * a, 0])
        x, y, z, pk = self._project(V)
        near = 10 if z[10] < z[11] else 11
        F = [(near, i, (i + 1) % 10) for i in range(10)]
        col = self._shimmer(np.arange(10) * .29 + t * .12, np.where(np.arange(10) % 3 == 0, .55, .1))
        px = max(3, int(.035 * pk[0]))
        stem = self._project(np.array([[0, (TREE_Y1 - .05) * s + .25 * a, 0]]))

        def draw(S):
            h = int(stem[1][0] - y[10])
            S.fill((215, 205, 250), (int(x[10]) - px, int(y[10]), px * 2, max(h, 1)))
            for c, f in zip(col, F):
                pygame.draw.polygon(S, tuple(c.tolist()), [(x[j], y[j]) for j in f])
            for i in range(10):          # chunky pixel outline
                j = (i + 1) % 10
                m = max(2, int(math.hypot(x[j] - x[i], y[j] - y[i]) / px))
                for u in range(m):
                    qx, qy = x[i] + (x[j] - x[i]) * u / m, y[i] + (y[j] - y[i]) * u / m
                    S.fill((250, 248, 255), (int(qx // px * px), int(qy // px * px), px, px))
        return [(float(z[10]) - .1, draw)]

    def _gifts(self, g, a, t, dt):
        self.fp = self._step(self.fp, g >= self.fT, dt, 1.1)
        out = []
        for i, (ang, dist, size, yaw) in enumerate(GIFTS):
            if self.fp[i] <= 0:
                continue
            th = math.radians(ang)
            c = np.array([[dist * math.cos(th), bounce(self.fp[i]) * 3.5, dist * math.sin(th)]])
            c = self._burst(c, self.fX[i:i + 1], a, t)[0]
            out.append(self._gift(c, size, math.radians(yaw) + a * 2.5))
        return out

    def _gift(self, c, size, yaw):
        h = size / 2
        place = lambda L: self._project(rot_y(np.asarray(L, float) * size, yaw) + c)
        ORANGE, GREEN, PEARL = (250, 120, 40), (40, 140, 70), (190, 205, 240)
        # coloured balls tucked around the box
        balls = [((-.62, .30, .10), .27, ORANGE), ((.60, .24, -.12), .25, GREEN), ((-.20, .28, .62), .27, PEARL),
                 ((.22, .62, .58), .25, GREEN), ((-.52, .78, -.18), .22, ORANGE), ((.18, .26, -.62), .24, ORANGE)]
        bx, by, bz, bk = place([b[0] for b in balls])
        cz = float(self._project(c + [0, h, 0])[2])
        # box faces: corners, outward direction, and the ribbon strip down the middle
        q = .5
        r = .10
        faces = []
        for n, u in (((1, 0), (0, 1)), ((-1, 0), (0, -1)), ((0, 1), (-1, 0)), ((0, -1), (1, 0))):
            pt = lambda a_, y_: (n[0] * q + u[0] * a_, y_, n[1] * q + u[1] * a_)
            faces.append((n, [pt(-q, 0), pt(q, 0), pt(q, 1), pt(-q, 1)], [pt(-r, 0), pt(r, 0), pt(r, 1), pt(-r, 1)],
                          [pt(-.28, .62), pt(.29, .34), pt(-.27, .24), pt(.30, .74)]))
        visible = []
        for n, quad, strip, dots in faces:
            d = rot_y(np.array([[n[0], 0, n[1]]], float), yaw)[0]
            if np.dot(d, self._eye() - (c + d * h)) > 0:
                side = d[0] * self.cy + d[2] * self.sy
                visible.append((side, place(quad), place(strip), place(dots)))
        top, band1, band2 = (place([(-q, 1, -q), (q, 1, -q), (q, 1, q), (-q, 1, q)]),
                             place([(-r, 1, -q), (r, 1, -q), (r, 1, q), (-r, 1, q)]),
                             place([(-q, 1, -r), (q, 1, -r), (q, 1, r), (-q, 1, r)]))
        kx, ky, _, kk = place([(0, 1.02, 0)])
        u = float(kk[0]) * size
        pts = lambda p: list(zip(p[0].tolist(), p[1].tolist()))

        def ball(S, color, x, y, rad):
            o = self._orb(color, rad)
            S.blit(o, (int(x) - o.get_width() // 2, int(y) - o.get_height() // 2))

        def draw(S):
            back = np.argsort(-bz)
            for j in back:
                if bz[j] >= cz:
                    ball(S, balls[j][2], bx[j], by[j], balls[j][1] * size * bk[j])
            for side, quad, strip, dots in visible:
                k = .82 - .22 * side
                pygame.draw.polygon(S, tuple(int(v * k) for v in (66, 98, 176)), pts(quad))
                for j, color in enumerate((ORANGE, GREEN, PEARL, ORANGE)):
                    ball(S, color, dots[0][j], dots[1][j], .15 * size * dots[3][j])
                pygame.draw.polygon(S, tuple(int(v * k) for v in (128, 164, 236)), pts(strip))
                pygame.draw.aalines(S, (170, 200, 255), True, pts(quad))
            if self.sp_ > 0:
                pygame.draw.polygon(S, (92, 128, 208), pts(top))
                pygame.draw.polygon(S, (150, 184, 246), pts(band1))
                pygame.draw.polygon(S, (150, 184, 246), pts(band2))
                pygame.draw.aalines(S, (190, 214, 255), True, pts(top))
            for j in back:
                if bz[j] < cz:
                    ball(S, balls[j][2], bx[j], by[j], balls[j][1] * size * bk[j])
            X, Y = float(kx[0]), float(ky[0])       # bow
            for sgn in (-1, 1):
                loop = [(X, Y), (X + sgn * .16 * u, Y - .34 * u), (X + sgn * .40 * u, Y - .36 * u),
                        (X + sgn * .46 * u, Y - .16 * u), (X + sgn * .28 * u, Y - .02 * u)]
                pygame.draw.polygon(S, (104, 142, 222), loop)
                hole = [(X + sgn * .12 * u, Y - .08 * u), (X + sgn * .20 * u, Y - .26 * u), (X + sgn * .35 * u, Y - .27 * u),
                        (X + sgn * .37 * u, Y - .15 * u)]
                pygame.draw.polygon(S, (44, 66, 136), hole)
                pygame.draw.aalines(S, (190, 214, 255), True, loop)
            S.fill((166, 196, 250), (int(X - .09 * u), int(Y - .14 * u), max(2, int(.18 * u)), max(2, int(.18 * u))))
        return (cz - .3, draw)

    def _eye(self):
        """Camera position in world space."""
        y, z = CAM_DIST * self.sp_, -CAM_DIST * self.cp
        return np.array([-z * self.sy * 1.0, TARGET_Y + y, z * self.cy])
