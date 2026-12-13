#!/usr/bin/env python3
"""
Hand-controlled ASCII Christmas tree.

A 3D scene (tree, garland, baubles, lights, star, gifts, snow) is sampled as a
point cloud, rotated and projected with numpy, z-buffered onto a grid of
character cells and drawn as coloured glyphs with pygame. A webcam + MediaPipe
hand tracker (running in a background thread) drives the scene:

  index + thumb out, other fingers curled ("pinch pose")   gap = growth
  move one hand left / right                                spin the tree
  move one hand up / down                                   tilt the camera
  open palm                                                 burst into particles + blizzard
  fist                                                      pull it back together
  two hands apart / together                                zoom in / out

Keyboard: arrows (grow / spin), W/S tilt, +/- zoom, SPACE burst, A auto-spin,
P camera preview, G glow, H help, R reset, ESC quit. Mouse drag rotates,
wheel zooms.
"""
from __future__ import annotations

import argparse
import math
import threading
import time

import numpy as np
import pygame

TAU = 2 * math.pi
rng = np.random.default_rng(12)

# --------------------------------------------------------------------------- palette
RED = (215, 35, 45)
GOLD = (245, 195, 70)
BLUE = (60, 110, 230)
PINK = (240, 120, 190)
PURPLE = (150, 90, 220)
SILVER = (205, 215, 230)
ORANGE = (235, 145, 40)
GREEN = (40, 150, 75)
WHITE = (238, 240, 245)
TEAL = (60, 175, 215)

BAUBLE_COLORS = [RED, GOLD, BLUE, PINK, PURPLE, SILVER]
LIGHT_COLORS = [(255, 222, 150), (255, 90, 80), (90, 200, 255), (255, 215, 70), (130, 255, 140)]

# angle(deg), distance from trunk, (sx, sy, sz), yaw(deg), box colour, ribbon colour
GIFTS = [
    (212, 2.55, (.78, .62, .72), 20, ORANGE, GOLD),
    (268, 2.45, (.86, .66, .74), -10, BLUE, RED),
    (322, 2.55, (.76, .58, .68), 35, RED, GOLD),
    (30, 2.55, (.62, .80, .62), 10, GREEN, WHITE),
    (100, 2.60, (.72, .50, .80), -25, PURPLE, PINK),
    (160, 2.75, (.56, .46, .56), 15, WHITE, TEAL),
]

# tree tiers: (y bottom, y top, radius at bottom); each narrows to a tip
TIERS = [(0.45, 1.65, 1.95), (1.05, 2.25, 1.62), (1.65, 2.85, 1.30), (2.20, 3.35, 0.98), (2.70, 3.80, 0.66)]
TIP_FRAC = 0.12
TOP = 3.80

RAMP = " .,:;i1tfLCG08@"           # dark -> bright
GLYPHS = RAMP + "*+o"               # extra glyphs used by snow / sky
G_STAR, G_PLUS, G_DOT = GLYPHS.index("*"), GLYPHS.index("+"), GLYPHS.index(".")

CAM_DIST = 9.0
TARGET_Y = 1.6
LIGHT_DIR = np.array([-0.55, 0.75, -0.65]) / np.linalg.norm([-0.55, 0.75, -0.65])
HALF_VEC = (LIGHT_DIR + [0, 0, -1]) / np.linalg.norm(LIGHT_DIR + [0, 0, -1])


# --------------------------------------------------------------------------- helpers
def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def rand_unit(n):
    return unit(rng.normal(size=(n, 3)))


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ease_out_back(t):
    t = np.clip(t, 0, 1)
    c1 = 1.70158
    return 1 + (c1 + 1) * (t - 1) ** 3 + c1 * (t - 1) ** 2


def ease_out_bounce(t):
    t = np.clip(np.asarray(t, float), 0, 1)
    n1, d1 = 7.5625, 2.75
    return np.where(t < 1 / d1, n1 * t * t,
           np.where(t < 2 / d1, n1 * (t - 1.5 / d1) ** 2 + 0.75,
           np.where(t < 2.5 / d1, n1 * (t - 2.25 / d1) ** 2 + 0.9375,
                    n1 * (t - 2.625 / d1) ** 2 + 0.984375)))


def colors(base, n, var=0.10):
    c = np.asarray(base, np.float32) / 255
    c = np.broadcast_to(c, (n, 3))
    out = c * (1 + rng.normal(0, var, (n, 1))) + rng.normal(0, var * 0.25, (n, 3))
    return np.clip(out, 0, 1).astype(np.float32)


def rot_y(P, ang):
    c, s = np.cos(ang), np.sin(ang)
    out = P.copy()
    out[:, 0] = P[:, 0] * c - P[:, 2] * s
    out[:, 2] = P[:, 0] * s + P[:, 2] * c
    return out


def approach(v, target, rate, dt):
    return v + (target - v) * (1 - math.exp(-rate * dt))


def profile(v):
    """Radius fraction along a tier (0 = bottom edge, 1 = tip): concave, so tiers flare like skirts."""
    v = np.clip(v, 0, 1)
    return TIP_FRAC + (1 - TIP_FRAC) * (1 - v) ** 1.8


def tier_r(y, k):
    yb, yt, rb = TIERS[k]
    v = (y - yb) / (yt - yb)
    return np.where((v >= 0) & (v <= 1), rb * profile(v), 0.0)


def tree_radius(y):
    return np.max([tier_r(y, k) for k in range(len(TIERS))], axis=0)


class Cloud:
    """Points with normal, colour, shine (specular), emission and optional fixed glyph."""

    def __init__(self, P, N, C, shine=0.0, emit=0.0, glyph=-1, jitter=True):
        n = len(P)
        self.P = np.asarray(P, np.float32)
        self.N = unit(np.asarray(N, np.float32)).astype(np.float32)
        self.C = np.asarray(C, np.float32)
        self.S = np.broadcast_to(np.asarray(shine, np.float32), (n,)).copy()
        self.E = np.broadcast_to(np.asarray(emit, np.float32), (n,)).copy()
        self.G = np.broadcast_to(np.asarray(glyph, np.int16), (n,)).copy()
        self.J = (rng.choice([-1, 0, 0, 0, 1], n) if jitter else np.zeros(n)).astype(np.int16)

    def subset(self, m, P=None, E=None):
        c = Cloud.__new__(Cloud)
        c.P = (self.P if P is None else P)[m]
        c.N, c.C, c.S, c.G, c.J = self.N[m], self.C[m], self.S[m], self.G[m], self.J[m]
        c.E = (self.E if E is None else E)[m]
        return c

    @staticmethod
    def cat(clouds):
        c = Cloud.__new__(Cloud)
        for a in "PNCSEGJ":
            setattr(c, a, np.concatenate([getattr(x, a) for x in clouds]))
        return c


# --------------------------------------------------------------------------- scene
class Scene:
    def __init__(self, density=1.0):
        d = density
        self._build_tree(int(60000 * d))
        self._build_trunk(int(2500 * d))
        self._build_garland(int(6000 * d))
        self._build_baubles(22, int(420 * d))
        self._build_lights(150)
        self._build_star(int(2600 * d))
        self._build_gifts(int(2600 * d))
        self._build_ground(int(18000 * d))
        self._build_snow(1600)
        # explosion offsets for everything that bursts
        self.explode_offsets = {}
        for name in ("tree", "trunk", "garland", "baubles", "lights", "star", "gifts"):
            cl = getattr(self, name)
            dirs = rand_unit(len(cl.P))
            dirs[:, 1] = dirs[:, 1] * 0.6 + 0.45
            self.explode_offsets[name] = (dirs * rng.uniform(0.8, 3.2, (len(cl.P), 1))).astype(np.float32)

    # --- builders -----------------------------------------------------------
    def _build_tree(self, total):
        areas = []
        for yb, yt, rb in TIERS:
            rt = rb * TIP_FRAC
            areas.append(math.pi * (rb + rt) * math.hypot(rb - rt, yt - yb))
        areas = np.array(areas) / sum(areas)
        P, N, C, T = [], [], [], []
        for k, (yb, yt, rb) in enumerate(TIERS):
            n = int(total * areas[k])
            rt = rb * TIP_FRAC
            v = rng.random(n * 3)
            v = v[rng.random(n * 3) < profile(v)][:n]                   # area-weighted
            n = len(v)
            th = rng.random(n) * TAU
            scal = 1 + 0.10 * (1 - v) ** 1.5 * np.sin(7 * th + k * 1.7)  # scalloped edge
            r = rb * profile(v) * scal * (1 + rng.normal(0, 0.035, n))
            y = yb + (yt - yb) * v - 0.14 * (1 - v) ** 4 * scal          # droopy branch tips
            slope = rb * (1 - TIP_FRAC) * 1.8 * (1 - v) ** 0.8 / (yt - yb) + 0.15
            nrm = np.stack([np.cos(th), slope, np.sin(th)], 1) + rng.normal(0, 0.35, (n, 3))
            P.append(np.stack([r * np.cos(th), y, r * np.sin(th)], 1))
            N.append(nrm)
            shade = rng.choice(3, n, p=[.5, .3, .2])
            base = np.array([(35, 135, 55), (50, 160, 70), (25, 105, 45)])[shade]
            # shadow band under the tier above makes each layer read as a separate skirt
            shadow = 1.0 - (0.55 * smoothstep(0.25, 0.75, v) if k < len(TIERS) - 1 else 0 * v)
            C.append(colors(base, n, 0.12) * shadow[:, None].astype(np.float32))
            T.append(np.full(n, k))
            # underside (seen when the camera tilts low)
            m = n // 7
            rr = rb * np.sqrt(rng.random(m))
            th2 = rng.random(m) * TAU
            P.append(np.stack([rr * np.cos(th2), yb + 0.22 * (1 - rr / rb) - 0.1, rr * np.sin(th2)], 1))
            N.append(np.stack([np.cos(th2) * 0.3, -np.ones(m), np.sin(th2) * 0.3], 1))
            C.append(colors((18, 70, 30), m, 0.12))
            T.append(np.full(m, k))
        self.tree = Cloud(np.concatenate(P), np.concatenate(N), np.concatenate(C), shine=0.05)
        self.tree_tier = np.concatenate(T)

    def _build_trunk(self, n):
        th = rng.random(n) * TAU
        y = rng.random(n) * 0.75
        r = 0.22 * (1 + rng.normal(0, 0.03, n))
        P = np.stack([r * np.cos(th), y, r * np.sin(th)], 1)
        N = np.stack([np.cos(th), np.zeros(n), np.sin(th)], 1)
        self.trunk = Cloud(P, N, colors((115, 72, 40), n, 0.15))

    def _build_garland(self, n, turns=4.5, tube=0.055):
        ygrid = np.linspace(0, TOP, 500)
        rg = tree_radius(ygrid)
        k = np.ones(31) / 31
        rs = np.convolve(np.pad(rg, 15, mode="edge"), k, mode="valid")   # smoothed envelope
        u = np.sort(rng.random(n))
        y = 0.6 + u * (TOP - 0.85)
        th = u * turns * TAU
        r = np.interp(y, ygrid, rs) * 0.98 + 0.03
        off = rand_unit(n)
        P = np.stack([r * np.cos(th), y, r * np.sin(th)], 1) + off * tube
        stripe = (np.floor(u * turns * 18) % 2).astype(bool)
        C = np.where(stripe[:, None], colors(RED, n, 0.08), colors((185, 20, 30), n, 0.08))
        self.garland = Cloud(P, off, C, shine=0.6)
        self.garland_u = u

    def _surface_spot(self, k, v, th, out=0.0):
        yb, yt, rb = np.asarray(TIERS)[k].T
        y = yb + (yt - yb) * v
        r = rb * profile(v) * (1 + out)
        return np.stack([r * np.cos(th), y - 0.06 * (1 - v) ** 4, r * np.sin(th)], -1)

    def _build_baubles(self, count, per):
        P, N, C, ids, centers = [], [], [], [], []
        ks = rng.choice(len(TIERS), count, p=[.28, .24, .2, .16, .12])
        for i in range(count):
            k = ks[i]
            th = i * 2.39996 + rng.normal(0, 0.2)
            v = rng.uniform(0.08, 0.45)
            rad = 0.15 - 0.012 * k
            c = self._surface_spot(k, v, th, out=0.02)
            u = rand_unit(per)
            P.append(c + u * rad)
            N.append(u)
            C.append(colors(BAUBLE_COLORS[i % len(BAUBLE_COLORS)], per, 0.05))
            ids.append(np.full(per, i))
            centers.append(np.broadcast_to(c, (per, 3)))
        self.baubles = Cloud(np.concatenate(P), np.concatenate(N), np.concatenate(C), shine=1.0)
        self.bauble_id = np.concatenate(ids)
        self.bauble_center = np.concatenate(centers).astype(np.float32)
        self.bauble_T = rng.uniform(0.64, 0.84, count)
        self.bauble_p = np.zeros(count)

    def _build_lights(self, count, per=6):
        ks = rng.choice(len(TIERS), count, p=[.3, .24, .2, .15, .11])
        centers = self._surface_spot(ks, rng.uniform(0.05, 0.9, count), rng.random(count) * TAU, out=0.03)
        cidx = rng.integers(0, len(LIGHT_COLORS), count)
        P = np.repeat(centers, per, 0) + rand_unit(count * per) * 0.03
        C = np.repeat(np.array(LIGHT_COLORS, np.float32)[cidx] / 255, per, 0)
        self.lights = Cloud(P, rand_unit(count * per), C, emit=1.0, jitter=False)
        self.light_id = np.repeat(np.arange(count), per)
        self.light_T = rng.uniform(0.58, 0.80, count)
        self.light_p = np.zeros(count)
        self.light_w = rng.uniform(1.5, 4.5, count)
        self.light_ph = rng.random(count) * TAU

    def _build_star(self, n, Ro=0.36, Ri=0.15, thick=0.05):
        ang = np.pi / 2 + np.arange(10) * TAU / 10
        rad = np.where(np.arange(10) % 2 == 0, Ro, Ri)
        V = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
        pts = rng.uniform(-Ro, Ro, (n * 4, 2))
        cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        inside = np.zeros(len(pts), bool)
        for i in range(10):
            A, B = V[i], V[(i + 1) % 10]
            inside |= (cross(A, pts) >= 0) & (cross(B - A, pts - A) >= 0) & (cross(-B, pts - B) >= 0)
        face = pts[inside][: int(n * 0.75)]
        side = rng.choice([-1.0, 1.0], len(face))
        Pf = np.stack([face[:, 0], face[:, 1], side * thick], 1)
        Nf = np.stack([np.zeros(len(face)), np.zeros(len(face)), side], 1)
        # edges
        m = n - len(face)
        e = rng.integers(0, 10, m)
        t = rng.random(m)[:, None]
        A, B = V[e], V[(e + 1) % 10]
        xy = A + (B - A) * t
        en = np.stack([(B - A)[:, 1], -(B - A)[:, 0]], 1)
        Pe = np.stack([xy[:, 0], xy[:, 1], rng.uniform(-thick, thick, m)], 1)
        Ne = np.stack([en[:, 0], en[:, 1], np.zeros(m)], 1)
        P = np.concatenate([Pf, Pe])
        P[:, 1] += TOP + 0.24
        C = np.concatenate([colors(GOLD, len(Pf), 0.06), colors((255, 235, 140), m, 0.05)])
        self.star = Cloud(P, np.concatenate([Nf, Ne]), C, emit=1.0)
        self.star_center = np.array([0, TOP + 0.24, 0], np.float32)
        self.star_p = 0.0

    def _build_gifts(self, density):
        F = [(0, 1), (0, -1), (1, 1), (2, 1), (2, -1)]   # +x, -x, top, +z, -z
        P, N, C, S, ids = [], [], [], [], []
        for gi, (ang, dist, size, yaw, box, ribbon) in enumerate(GIFTS):
            size = np.array(size)
            sx, sy, sz = size
            areas = np.array([sy * sz, sy * sz, sx * sz, sx * sy, sx * sy])
            n = int(density * areas.sum())
            face = rng.choice(5, n, p=areas / areas.sum())
            loc = rng.uniform(-.5, .5, (n, 3)) * size
            nrm = np.zeros((n, 3))
            for fi, (ax, sg) in enumerate(F):
                m = face == fi
                loc[m, ax] = sg * size[ax] / 2
                nrm[m, ax] = sg
            rw = 0.085
            on_x_band = np.isin(face, [0, 1, 2]) & (np.abs(loc[:, 2]) < rw)
            on_z_band = np.isin(face, [2, 3, 4]) & (np.abs(loc[:, 0]) < rw)
            rib = on_x_band | on_z_band
            col = np.where(rib[:, None], colors(ribbon, n, 0.06), colors(box, n, 0.08))
            shine = np.where(rib, 0.5, 0.12)
            # bow: two loops on top
            mb = 420
            u = rand_unit(mb)
            radii = np.array([0.12, 0.08, 0.06]) * min(1.0, sx / 0.55 + 0.2)
            sgn = rng.choice([-1, 1], mb)
            bow = u * radii + np.stack([sgn * radii[0] * 0.95, np.full(mb, sy / 2 + radii[1] * 0.7), np.zeros(mb)], 1)
            loc = np.concatenate([loc, bow])
            nrm = np.concatenate([nrm, unit(u / radii)])
            col = np.concatenate([col, colors(ribbon, mb, 0.06)])
            shine = np.concatenate([shine, np.full(mb, 0.5)])
            loc[:, 1] += sy / 2
            a = math.radians(yaw)
            loc, nrm = rot_y(loc, a), rot_y(nrm, a)
            th = math.radians(ang)
            loc += [dist * math.cos(th), 0, dist * math.sin(th)]
            P.append(loc); N.append(nrm); C.append(col); S.append(shine)
            ids.append(np.full(len(loc), gi))
        self.gifts = Cloud(np.concatenate(P), np.concatenate(N), np.concatenate(C), shine=np.concatenate(S))
        self.gift_id = np.concatenate(ids)
        self.gift_T = np.linspace(0.88, 0.97, len(GIFTS))[rng.permutation(len(GIFTS))]
        self.gift_p = np.zeros(len(GIFTS))

    def _build_ground(self, n, R=3.5):
        r = R * np.sqrt(rng.random(n))
        th = rng.random(n) * TAU
        keep = r < R * (0.9 + 0.1 * rng.random(n))
        r, th = r[keep], th[keep]
        m = len(r)
        y = 0.025 * np.sin(r * 5 + th * 3) * rng.random(m)
        P = np.stack([r * np.cos(th), y, r * np.sin(th)], 1)
        N = np.array([0, 1, 0]) + rng.normal(0, 0.3, (m, 3))
        self.ground = Cloud(P, N, colors((215, 222, 238), m, 0.06), shine=0.15)

    def _build_snow(self, n):
        r = 4.6 * np.sqrt(rng.random(n))
        th = rng.random(n) * TAU
        self.snow_base = np.stack([r * np.cos(th), rng.uniform(0, 7, n), r * np.sin(th)], 1).astype(np.float32)
        self.snow_speed = rng.uniform(0.35, 0.85, n)
        self.snow_ph = rng.random(n) * TAU
        glyph = rng.choice([G_STAR, G_PLUS, G_DOT], n, p=[.55, .25, .2])
        self.snow = Cloud(self.snow_base, np.tile([0, 0, -1], (n, 1)), colors((235, 242, 255), n, 0.05),
                          emit=0.8, glyph=glyph, jitter=False)

    # --- per frame ------------------------------------------------------------
    @staticmethod
    def _step(p, show, dt, speed):
        return np.clip(p + np.where(show, 1, -1) * dt * speed, 0, 1)

    def _burst(self, name, P, a, t):
        if a < 1e-3:
            return P
        X = self.explode_offsets[name]
        Q = P + X * a
        spin = a * 1.4 * np.linalg.norm(X, axis=1) / 3
        c, s = np.cos(spin), np.sin(spin)
        x = Q[:, 0] * c - Q[:, 2] * s
        z = Q[:, 0] * s + Q[:, 2] * c
        y = Q[:, 1] + 0.18 * a * np.sin(t * 1.3 + X[:, 0] * 3)
        return np.stack([x, y, z], 1)

    def frame(self, ctl, t, dt):
        g, a = ctl.growth, ctl.explode
        e = smoothstep(0.0, 0.6, g)
        s = 0.08 + 0.92 * float(e)
        out = []

        def add(name, cl, P, mask=None, E=None):
            P = self._burst(name, P, a, t) if name else P
            if a > 1e-3 and name:
                E = np.maximum(cl.E if E is None else E, a * 0.35)
            m = np.ones(len(P), bool) if mask is None else mask
            out.append(cl.subset(m, P=P, E=E))

        # tree: tiers unfurl one after another while the whole thing scales up
        k = self.tree_tier
        f = smoothstep(-0.15 + 0.1 * k, 0.35 + 0.1 * k, e)
        P = self.tree.P.copy()
        P[:, 0] *= f * s
        P[:, 2] *= f * s
        P[:, 1] *= s
        add("tree", self.tree, P, f > 0.02)

        P = self.trunk.P.copy()
        P[:, [0, 2]] *= max(s, 0.35)
        P[:, 1] *= s
        add("trunk", self.trunk, P)

        # garland draws itself upward
        reveal = float(smoothstep(0.50, 0.72, g))
        add("garland", self.garland, self.garland.P * s, self.garland_u <= reveal * 1.001 - 0.001 if reveal < 1 else None)

        # baubles pop in
        self.bauble_p = self._step(self.bauble_p, g >= self.bauble_T, dt, 2.2)
        sc = ease_out_back(self.bauble_p)[self.bauble_id][:, None]
        Pb = (self.bauble_center + (self.baubles.P - self.bauble_center) * sc) * s
        add("baubles", self.baubles, Pb, self.bauble_p[self.bauble_id] > 0.01)

        # twinkling lights
        self.light_p = self._step(self.light_p, g >= self.light_T, dt, 2.5)
        tw = self.light_p * (0.6 + 0.4 * np.sin(t * self.light_w + self.light_ph))
        add("lights", self.lights, self.lights.P * s, self.light_p[self.light_id] > 0.01, E=tw[self.light_id].astype(np.float32))

        # star
        self.star_p = float(self._step(self.star_p, g >= 0.86, dt, 1.8))
        if self.star_p > 0.01:
            Ps = rot_y(self.star.P - self.star_center, t * 0.8) * float(ease_out_back(self.star_p)) + self.star_center
            add("star", self.star, Ps * s, E=np.full(len(Ps), 0.9 + 0.1 * math.sin(t * 3), np.float32))

        # gifts drop in and bounce
        self.gift_p = self._step(self.gift_p, g >= self.gift_T, dt, 1.3)
        drop = (1 - ease_out_bounce(self.gift_p)) * 3.5
        Pg = self.gifts.P.copy()
        Pg[:, 1] += drop[self.gift_id]
        add("gifts", self.gifts, Pg, self.gift_p[self.gift_id] > 0.0)

        add(None, self.ground, self.ground.P)

        # snow
        nvis = int(len(self.snow_base) * ctl.snow)
        self.snow_base[:, 1] -= (self.snow_speed * dt * (0.5 + 1.3 * ctl.snow)).astype(np.float32)
        self.snow_base[:, 1] %= 7.0
        Psn = self.snow_base.copy()
        Psn[:, 0] += 0.18 * np.sin(t * 0.7 + self.snow_ph)
        Psn[:, 2] += 0.18 * np.cos(t * 0.6 + self.snow_ph)
        m = np.zeros(len(Psn), bool)
        m[:nvis] = True
        add(None, self.snow, Psn, m)
        return Cloud.cat(out)


# --------------------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, font, width, height, n_sky=260):
        self.cw = font.size("@")[0]
        self.ch = max(8, round(self.cw * 1.55))
        self.cols, self.rows = width // self.cw, height // self.ch
        self.W, self.H = self.cols * self.cw, self.rows * self.ch
        self.masks = np.zeros((len(GLYPHS), self.ch, self.cw), np.uint8)
        for i, c in enumerate(GLYPHS):
            if c == " ":
                continue
            surf = pygame.Surface((self.cw, self.ch))
            r = font.render(c, True, (255, 255, 255))
            surf.blit(r, ((self.cw - r.get_width()) // 2, (self.ch - r.get_height()) // 2))
            self.masks[i] = pygame.surfarray.array3d(surf)[:, :, 0].T
        self.surface = pygame.Surface((self.W, self.H), 0, 32)
        self.color_small = pygame.Surface((self.cols, self.rows), 0, 32)
        self.color_big = pygame.Surface((self.W, self.H), 0, 32)
        n = self.cols * self.rows
        self.sky_cell = rng.choice(n, min(n_sky, n), replace=False)
        self.sky_glyph = rng.choice([G_DOT, G_DOT, G_DOT, G_PLUS, G_STAR], len(self.sky_cell))
        self.sky_ph = rng.random(len(self.sky_cell)) * TAU
        self.sky_w = rng.uniform(0.5, 2.5, len(self.sky_cell))

    def render(self, cl, yaw, pitch, zoom, t):
        cols, rows = self.cols, self.rows
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        P = cl.P
        x = P[:, 0] * cy_ + P[:, 2] * sy_
        z = -P[:, 0] * sy_ + P[:, 2] * cy_
        y = P[:, 1] - TARGET_Y
        y2 = y * cp + z * sp
        z2 = -y * sp + z * cp + CAM_DIST
        f = self.H * 1.12 * zoom
        zs = np.maximum(z2, 0.1)
        px = self.W * 0.5 + f * x / zs
        py = self.H * 0.47 - f * y2 / zs
        cx = np.floor(px / self.cw).astype(np.int64)
        cyy = np.floor(py / self.ch).astype(np.int64)
        ok = (z2 > 0.5) & (cx >= 0) & (cx < cols) & (cyy >= 0) & (cyy < rows)
        idx = np.nonzero(ok)[0]

        glyph = np.zeros(cols * rows, np.int64)
        col = np.zeros((cols * rows, 3), np.float32)
        if len(idx):
            # z-buffer: nearest depth per cell, then keep the points that match it
            cell = cyy[idx] * cols + cx[idx]
            zi = z2[idx]
            zbuf = np.full(cols * rows, np.inf, zi.dtype)
            np.minimum.at(zbuf, cell, zi)
            keep = zi <= zbuf[cell]
            win, wcell = idx[keep], cell[keep]

            n = cl.N[win]
            nx = n[:, 0] * cy_ + n[:, 2] * sy_
            nz0 = -n[:, 0] * sy_ + n[:, 2] * cy_
            ny = n[:, 1] * cp + nz0 * sp
            nz = -n[:, 1] * sp + nz0 * cp
            diff = np.clip(nx * LIGHT_DIR[0] + ny * LIGHT_DIR[1] + nz * LIGHT_DIR[2], 0, 1)
            spec = np.clip(nx * HALF_VEC[0] + ny * HALF_VEC[1] + nz * HALF_VEC[2], 0, 1) ** 28 * cl.S[win]
            lum = 0.22 + 0.85 * diff
            fog = np.clip(1.12 - (z2[win] - CAM_DIST) * 0.07, 0.55, 1.15)
            C = cl.C[win]
            rgb = C * ((0.30 + 0.85 * lum) * fog)[:, None] + spec[:, None] * 0.9
            bright = np.clip(lum * fog * 0.9 + spec, 0, 1)
            E = cl.E[win]
            em = E > 0
            rgb[em] = np.maximum(rgb[em], C[em] * (0.3 + 0.95 * E[em])[:, None])
            bright[em] = np.maximum(bright[em], E[em])
            g = 1 + np.floor(bright ** 0.85 * (len(RAMP) - 1.01)).astype(np.int64) + cl.J[win]
            g = np.clip(g, 1, len(RAMP) - 1)
            fixed = cl.G[win] >= 0
            g[fixed] = cl.G[win][fixed]
            glyph[wcell] = g
            col[wcell] = np.clip(rgb, 0, 1) * 255

        # twinkling sky in empty cells
        empty = glyph[self.sky_cell] == 0
        sc = self.sky_cell[empty]
        glyph[sc] = self.sky_glyph[empty]
        tw = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(t * self.sky_w[empty] + self.sky_ph[empty]))
        col[sc] = (np.array([190, 200, 235]) * tw[:, None])

        # glyph shapes as a grey image, multiplied by the cell colours scaled up
        m = self.masks[glyph.reshape(rows, cols)]                       # rows, cols, ch, cw
        gray = m.transpose(1, 3, 0, 2).reshape(self.W, self.H).astype(np.uint32) * 0x010101
        pygame.surfarray.blit_array(self.surface, gray)
        pygame.surfarray.blit_array(self.color_small, col.astype(np.uint8).reshape(rows, cols, 3).transpose(1, 0, 2))
        pygame.transform.scale(self.color_small, (self.W, self.H), self.color_big)
        self.surface.blit(self.color_big, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        return self.surface


# --------------------------------------------------------------------------- hand tracking
FINGERS = {"index": (8, 6), "middle": (12, 10), "ring": (16, 14), "pinky": (20, 18)}


def analyse_hand(p, aspect):
    """p: (21, 3) normalised landmarks of a mirrored frame."""
    q = p[:, :2] * [aspect, 1.0]
    wrist = q[0]
    dist = lambda i: np.linalg.norm(q[i] - wrist)
    size = np.linalg.norm(q[9] - wrist) + 1e-6
    ratio = {f: dist(tip) / (dist(pip) + 1e-6) for f, (tip, pip) in FINGERS.items()}
    ext = {f: r > 1.2 for f, r in ratio.items()}
    pinch = float(np.linalg.norm(q[4] - q[8]) / size)
    n_ext = sum(ext.values())
    if not (ext["middle"] or ext["ring"] or ext["pinky"]) and ratio["index"] > 1.05:
        gesture = "pinch"
    elif n_ext == 0:
        gesture = "fist"
    elif n_ext == 4 and pinch > 0.45:
        gesture = "open"
    else:
        gesture = "other"
    center = q[[0, 5, 9, 13, 17]].mean(0)
    return {"gesture": gesture, "pinch": pinch, "center": center / [aspect, 1.0], "center_a": center}


class HandTracker:
    def __init__(self, cam_index=0):
        import cv2
        import mediapipe as mp
        self.cv2, self.mp = cv2, mp
        # open on the main thread: macOS only asks for camera permission from there
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open camera {cam_index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.lock = threading.Lock()
        self.hands, self.preview, self.stamp = [], None, 0.0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        cv2, mp = self.cv2, self.mp
        det = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=0,
                                       min_detection_confidence=0.6, min_tracking_confidence=0.5)
        draw = mp.solutions.drawing_utils
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            res = det.process(rgb)
            hands = []
            for lm in res.multi_hand_landmarks or []:
                pts = np.array([(l.x, l.y, l.z) for l in lm.landmark])
                info = analyse_hand(pts, w / h)
                hands.append(info)
                draw.draw_landmarks(rgb, lm, mp.solutions.hands.HAND_CONNECTIONS)
                cx, cy = int(pts[0, 0] * w), int(pts[0, 1] * h)
                cv2.putText(rgb, info["gesture"], (cx - 30, min(h - 10, cy + 40)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 230, 80), 3)
            small = cv2.resize(rgb, (256, int(256 * h / w)))
            with self.lock:
                self.hands, self.preview, self.stamp = hands, small, time.time()

    def get(self):
        with self.lock:
            fresh = time.time() - self.stamp < 0.5
            return (self.hands if fresh else []), self.preview

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


# --------------------------------------------------------------------------- controls
class Controls:
    def __init__(self):
        self.reset()

    def reset(self):
        self.growth, self.growth_t = 0.0, 1.0          # grows in on launch
        self.yaw, self.yaw_vel, self.yaw_vel_t = 0.0, 0.35, 0.35
        self.pitch, self.pitch_t = 0.28, 0.28
        self.zoom, self.zoom_t = 1.0, 1.0
        self.explode, self.explode_t = 0.0, 0.0
        self.snow, self.snow_t = 0.3, 0.3
        self.auto_spin = True
        self.counts = {}
        self.active = set()
        self.n_hands = 0
        self.last_hand = -10.0

    def apply_hands(self, hands, now):
        self.n_hands = len(hands)
        present = {h["gesture"] for h in hands}
        for g in ("pinch", "open", "fist", "other"):
            self.counts[g] = self.counts.get(g, 0) + 1 if g in present else 0
        self.active = {g for g, c in self.counts.items() if c >= 3}       # debounce
        if not hands:
            if now - self.last_hand > 1.5:
                self.yaw_vel_t = 0.35 if self.auto_spin else 0.0
            return
        self.last_hand = now
        c = np.mean([h["center"] for h in hands], axis=0)
        dx = c[0] - 0.5
        self.yaw_vel_t = math.copysign(max(0.0, abs(dx) - 0.12), dx) * 7.0
        self.pitch_t = float(np.clip(0.28 + (0.5 - c[1]) * 1.1, -0.2, 0.85))
        if len(hands) >= 2:
            d = float(np.linalg.norm(hands[0]["center_a"] - hands[1]["center_a"]))
            self.zoom_t = float(np.interp(d, [0.15, 0.9], [0.55, 2.1]))
        if "pinch" in self.active:
            p = max(h["pinch"] for h in hands if h["gesture"] == "pinch") if "pinch" in present else None
            if p is not None:
                self.growth_t = float(np.clip((p - 0.18) / 0.8, 0, 1))
        if "open" in self.active:
            self.explode_t, self.snow_t = 1.0, 1.0
        if "fist" in self.active:
            self.explode_t, self.snow_t = 0.0, 0.3

    def update(self, dt):
        self.growth = approach(self.growth, self.growth_t, 2.5, dt)
        self.yaw_vel = approach(self.yaw_vel, self.yaw_vel_t, 4.0, dt)
        self.yaw += self.yaw_vel * dt
        self.pitch = approach(self.pitch, self.pitch_t, 4.0, dt)
        self.zoom = approach(self.zoom, self.zoom_t, 4.0, dt)
        self.explode = approach(self.explode, self.explode_t, 2.2, dt)
        self.snow = approach(self.snow, self.snow_t, 1.5, dt)


HELP = [
    "HAND GESTURES",
    "  index+thumb out, others curled : gap = grow",
    "  move hand left/right           : spin",
    "  move hand up/down              : tilt",
    "  open palm                      : burst + blizzard",
    "  fist                           : pull back together",
    "  two hands apart/together       : zoom",
    "KEYS  arrows grow/spin  W/S tilt  +/- zoom",
    "      SPACE burst  A auto-spin  P preview",
    "      G glow  H help  R reset  ESC quit",
]


def pick_font(size):
    for name in ("menlo", "monaco", "consolas", "dejavusansmono", "couriernew", "courier"):
        path = pygame.font.match_font(name)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size + 4)


def main():
    ap = argparse.ArgumentParser(description="Hand-controlled ASCII Christmas tree")
    ap.add_argument("--width", type=int, default=1000)
    ap.add_argument("--height", type=int, default=860)
    ap.add_argument("--font-size", type=int, default=11, help="smaller = more detail, slower")
    ap.add_argument("--density", type=float, default=1.0, help="point-cloud density multiplier")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--no-camera", action="store_true", help="keyboard / mouse only")
    ap.add_argument("--fps", type=int, default=40)
    ap.add_argument("--screenshot", help=argparse.SUPPRESS)
    ap.add_argument("--frames", type=int, default=90, help=argparse.SUPPRESS)
    args = ap.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((args.width, args.height))
    pygame.display.set_caption("Christmas Tree")
    font = pick_font(args.font_size)
    hud_font = pick_font(13)
    renderer = Renderer(font, args.width, args.height)
    scene = Scene(args.density)
    ctl = Controls()

    tracker = None
    if not args.no_camera:
        try:
            tracker = HandTracker(args.camera)
        except Exception as ex:  # keep going with keyboard / mouse
            print(f"[hand tracking off] {ex}")

    show_help, show_preview, glow = True, True, True
    clock = pygame.time.Clock()
    t0 = time.time()
    dragging, frame_no = False, 0
    running = True
    while running:
        dt = min(clock.tick(args.fps) / 1000.0, 0.1)
        now = time.time()
        t = now - t0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif k == pygame.K_SPACE:
                    burst = ctl.explode_t < 0.5
                    ctl.explode_t, ctl.snow_t = (1.0, 1.0) if burst else (0.0, 0.3)
                elif k == pygame.K_a:
                    ctl.auto_spin = not ctl.auto_spin
                    ctl.yaw_vel_t = 0.35 if ctl.auto_spin else 0.0
                elif k == pygame.K_h:
                    show_help = not show_help
                elif k == pygame.K_p:
                    show_preview = not show_preview
                elif k == pygame.K_g:
                    glow = not glow
                elif k == pygame.K_r:
                    ctl.reset()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                dragging = True
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.MOUSEMOTION and dragging:
                ctl.yaw += ev.rel[0] * 0.01
                ctl.pitch_t = float(np.clip(ctl.pitch_t + ev.rel[1] * 0.005, -0.2, 0.85))
            elif ev.type == pygame.MOUSEWHEEL:
                ctl.zoom_t = float(np.clip(ctl.zoom_t * (1.1 ** ev.y), 0.5, 2.5))

        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]:
            ctl.growth_t = min(1.0, ctl.growth_t + 0.6 * dt)
        if keys[pygame.K_DOWN]:
            ctl.growth_t = max(0.0, ctl.growth_t - 0.6 * dt)
        if keys[pygame.K_LEFT]:
            ctl.yaw -= 1.8 * dt
        if keys[pygame.K_RIGHT]:
            ctl.yaw += 1.8 * dt
        if keys[pygame.K_w]:
            ctl.pitch_t = min(0.85, ctl.pitch_t + 0.8 * dt)
        if keys[pygame.K_s]:
            ctl.pitch_t = max(-0.2, ctl.pitch_t - 0.8 * dt)
        if keys[pygame.K_EQUALS] or keys[pygame.K_PLUS] or keys[pygame.K_KP_PLUS]:
            ctl.zoom_t = min(2.5, ctl.zoom_t * (1 + 1.2 * dt))
        if keys[pygame.K_MINUS] or keys[pygame.K_KP_MINUS]:
            ctl.zoom_t = max(0.5, ctl.zoom_t / (1 + 1.2 * dt))

        preview = None
        if tracker:
            hands, preview = tracker.get()
            ctl.apply_hands(hands, now)
        ctl.update(dt)

        cloud = scene.frame(ctl, t, dt)
        surf = renderer.render(cloud, ctl.yaw, ctl.pitch, ctl.zoom, t)
        screen.fill((0, 0, 0))
        ox, oy = (args.width - renderer.W) // 2, (args.height - renderer.H) // 2
        screen.blit(surf, (ox, oy))
        if glow:   # cheap bloom: blurred copy added on top
            small = pygame.transform.smoothscale(surf, (renderer.W // 10, renderer.H // 10))
            halo = pygame.transform.smoothscale(small, (renderer.W, renderer.H))
            halo.fill((110, 110, 110), special_flags=pygame.BLEND_RGB_MULT)
            screen.blit(halo, (ox, oy), special_flags=pygame.BLEND_RGB_ADD)

        # HUD
        status = (f"growth {ctl.growth * 100:3.0f}%   hands {ctl.n_hands}   "
                  f"gesture {', '.join(sorted(ctl.active)) or '-'}   {clock.get_fps():4.1f} fps")
        if not tracker:
            status += "   (no camera: keyboard / mouse)"
        screen.blit(hud_font.render(status, True, (200, 210, 230)), (12, 10))
        if show_help:
            for i, line in enumerate(HELP):
                screen.blit(hud_font.render(line, True, (150, 160, 185)), (12, 34 + i * 17))
        if show_preview and preview is not None:
            ph, pw = preview.shape[:2]
            img = pygame.image.frombuffer(preview.tobytes(), (pw, ph), "RGB")
            x, y = args.width - pw - 12, args.height - ph - 12
            screen.blit(img, (x, y))
            pygame.draw.rect(screen, (90, 100, 130), (x - 1, y - 1, pw + 2, ph + 2), 1)
        pygame.display.flip()

        frame_no += 1
        if args.screenshot and frame_no >= args.frames:
            pygame.image.save(screen, args.screenshot)
            running = False

    if tracker:
        tracker.stop()
    pygame.quit()


if __name__ == "__main__":
    main()
