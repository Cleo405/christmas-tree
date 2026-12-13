#!/usr/bin/env python3
"""
Hand-controlled ASCII Christmas tree.

A 3D scene (tree, garland, baubles, lights, star, gifts, snow) is sampled as a
point cloud, rotated and projected with numpy, z-buffered onto a grid of
character cells and drawn as coloured glyphs with pygame. A webcam + MediaPipe
hand tracker (running in a background thread) drives the scene:

  right hand, pointing: draw circles                        the tree turns with the finger
  right fist, moved up / down                               tilt the camera
  left hand, thumb-index gap ("pinch pose")                 growth
  left open palm / left fist                                burst into particles / pull back together
  left peace sign, held for a moment                        switch style
  both fists, apart / together                              zoom in / out

Before that the tree is built one gesture at a time (show.py).

Two styles: "ascii" (characters, this file) and "neon" (neon_style.py).

Keyboard: T or 1/2 style, arrows (grow / spin), W/S tilt, +/- zoom, SPACE burst, A auto-spin,
P camera preview, G glow, H help, X swap hands, R reset, ESC quit. Mouse drag rotates,
wheel zooms.
"""
from __future__ import annotations

import argparse
import math
import threading
import time

import numpy as np
import pygame

from neon_style import NeonStyle
from show import STEPS, Deer, Show, magic_circle, rainbow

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
LIGHT_DIR = np.array([-0.80, 0.50, -0.45]) / np.linalg.norm([-0.80, 0.50, -0.45])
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
        self._build_tree(int(90000 * d))
        self._build_trunk(int(2500 * d))
        self._build_garland(int(12000 * d))
        self._build_baubles(22, int(420 * d))
        self._build_lights(150)
        self._build_star(int(2600 * d))
        self._build_gifts(int(2600 * d))
        self._build_ground(int(26000 * d))
        self._build_snow(1600)
        self._build_show(d)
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
            shadow = 1.0 - (0.80 * smoothstep(0.12, 0.50, v) if k < len(TIERS) - 1 else 0 * v)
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

    def _build_garland(self, n, turns=5.5, tube=0.085):
        ygrid = np.linspace(0, TOP, 500)
        rg = tree_radius(ygrid)
        k = np.ones(31) / 31
        rs = np.convolve(np.pad(rg, 15, mode="edge"), k, mode="valid")   # smoothed envelope
        u = np.sort(rng.random(n))
        y = 0.6 + u * (TOP - 0.85)
        th = u * turns * TAU
        r = np.interp(y, ygrid, rs) * 1.0 + 0.05
        off = rand_unit(n)
        P = np.stack([r * np.cos(th), y, r * np.sin(th)], 1) + off * tube
        stripe = 0.78 + 0.22 * (np.floor(u * turns * 18) % 2)
        C = np.clip(rainbow(u * 3.0) * stripe[:, None] * (1 + rng.normal(0, 0.08, (n, 1))), 0, 1)
        self.garland = Cloud(P, off, C, shine=0.6, emit=0.8)
        self.garland_u = u
        self.env_y, self.env_r = ygrid, rs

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
        self.bauble_y = np.array([c[0, 1] for c in centers])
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
        self.light_y = centers[:, 1]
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
        self.ground = Cloud(P, N, colors((58, 64, 88), m, 0.08))

    def _build_snow(self, n):
        r = 4.6 * np.sqrt(rng.random(n))
        th = rng.random(n) * TAU
        self.snow_base = np.stack([r * np.cos(th), rng.uniform(0, 7, n), r * np.sin(th)], 1).astype(np.float32)
        self.snow_speed = rng.uniform(0.35, 0.85, n)
        self.snow_ph = rng.random(n) * TAU
        glyph = rng.choice([G_STAR, G_PLUS, G_DOT], n, p=[.55, .25, .2])
        self.snow = Cloud(self.snow_base, np.tile([0, 0, -1], (n, 1)), colors((235, 242, 255), n, 0.05),
                          emit=0.8, glyph=glyph, jitter=False)

    def _build_show(self, d):
        """Things that belong to the build show: magic circle, ring of light, star rays, reindeer."""
        xz = magic_circle(0.022)
        n = len(xz)
        P = np.stack([xz[:, 0], np.full(n, 0.07), xz[:, 1]], 1)
        self.circle = Cloud(P, np.tile([0, 1, 0], (n, 1)), colors((250, 205, 95), n, 0.08), emit=0.62)
        self.circle_r = np.hypot(xz[:, 0], xz[:, 1])
        self.ground_r = np.hypot(self.ground.P[:, 0], self.ground.P[:, 2])

        n = int(6000 * d)
        self.ring_a = np.sort(rng.random(n))
        self.ring_off = rand_unit(n) * 0.065
        stray = rng.random(n) < 0.12            # loose sparks around the ring
        self.ring_off[stray] *= rng.uniform(2, 6, (stray.sum(), 1))
        self.ring_cloud = Cloud(self.ring_off, self.ring_off, np.ones((n, 3)), emit=1.0)
        self.ring_dim = np.where(stray, 0.35, 1.0)

        n = int(900 * d)
        arm = rng.integers(0, 8, n)
        far = rng.random(n) ** 1.6
        reach = np.where(arm % 2 == 0, 1.0, 0.45)[:] * far
        a = arm * TAU / 8
        self.flare_xy = np.stack([reach * np.cos(a), reach * np.sin(a)], 1) + rng.normal(0, 0.008, (n, 2))
        self.flare_e = (1 - far) ** 1.1 * 0.85
        self.flare = Cloud(np.zeros((n, 3)), np.tile([0, 0, -1], (n, 1)), colors((255, 226, 150), n, 0.04), jitter=False)

        self.deer = Deer(16000 * d)
        n = self.deer.n
        self.deer_cloud = Cloud(np.zeros((n, 3)), rand_unit(n), colors((240, 246, 255), n, 0.05), emit=0.85)
        self.tree_rough = rng.normal(0, 0.05, len(self.tree.P)).astype(np.float32)
        seed = rng.random(260) ** 1.5
        self.seed_tail = np.stack([rng.normal(0, 0.03, 260), seed * 1.3, rng.normal(0, 0.03, 260)], 1)
        self.seed_cloud = Cloud(self.seed_tail, rand_unit(260), colors((235, 242, 255), 260, 0.03))
        self.seed_e = (1 - seed) * 0.95 + 0.05

    def _show_parts(self, ctl, t, add):
        p = ctl.show
        if p.planted and p.seed < 1:
            P = self.seed_tail.copy()
            P[:, 1] += 5.4 * (1 - p.seed ** 2)
            add(None, self.seed_cloud, P, E=self.seed_e)
        if p.ring > 0.02:
            y = 0.5 + p.grown * (TOP - 0.45)
            r = np.interp(y, self.env_y, self.env_r) + 0.28
            a = self.ring_a * TAU + p.ring_spin
            P = np.stack([r * np.cos(a), y + 0.04 * np.sin(a * 3 + t * 4), r * np.sin(a)], 1) + self.ring_off
            self.ring_cloud.C = np.clip(rainbow(self.ring_a * 2 + t * 0.2) * 0.85 + 0.15, 0, 1).astype(np.float32)
            flicker = self.ring_dim * (0.75 + 0.25 * np.sin(self.ring_a * 90 + t * 9))
            add(None, self.ring_cloud, P, self.ring_a <= p.ring_arc, E=p.ring * flicker)
        sparks = p.sparks(TOP + 0.24)
        if sparks is not None:
            P, c, e = sparks
            n = len(P)
            C = np.clip(rainbow(c) * 0.35 + 0.65, 0, 1)
            glyph = np.where(e > 0.6, G_STAR, np.where(e > 0.3, G_PLUS, G_DOT))
            add(None, Cloud(P, np.tile([0, 0, -1], (n, 1)), C, emit=0.3 + 0.7 * e, glyph=glyph, jitter=False), P)
        if p.deer > 0.01 and ctl.growth > 0.9:
            add(None, self.deer_cloud, self.deer.place(p, t, radius=2.45, lift=0.80, scale=1.45), E=np.full(self.deer.n, 0.25 + 0.65 * p.deer))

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
        show = ctl.show
        front = show.grown * (TOP + 0.2)        # the build show reveals the tree up to here
        out = []

        def add(name, cl, P, mask=None, E=None):
            P = self._burst(name, P, a, t) if name else P
            if a > 1e-3 and name:
                E = np.maximum(cl.E if E is None else E, a * 0.35)
            m = np.ones(len(P), bool) if mask is None else mask
            if E is not None:
                E = np.asarray(E, np.float32)
            out.append(cl.subset(m, P=np.asarray(P, np.float32), E=E))

        # tree: tiers unfurl one after another while the whole thing scales up
        k = self.tree_tier
        f = smoothstep(-0.15 + 0.1 * k, 0.35 + 0.1 * k, e)
        P = self.tree.P.copy()
        P[:, 0] *= f * s
        P[:, 2] *= f * s
        P[:, 1] *= s
        m = f > 0.02
        if show.grown < 1:
            m &= self.tree.P[:, 1] + self.tree_rough < front
        if m.any():
            add("tree", self.tree, P, m)

        P = self.trunk.P.copy()
        P[:, [0, 2]] *= max(s, 0.35)
        P[:, 1] *= s
        add("trunk", self.trunk, P, P[:, 1] < 0.8 * show.sprout if show.sprout < 1 else None)

        # garland draws itself upward
        reveal = float(smoothstep(0.50, 0.72, g))
        m = self.garland_u <= reveal * 1.001 - 0.001
        if show.garland < 1:
            m &= self.garland_u > 1 - show.garland
        add("garland", self.garland, self.garland.P * s, m)

        # baubles pop in
        self.bauble_p = self._step(self.bauble_p, (g >= self.bauble_T) & (self.bauble_y < front - 0.1), dt, 2.2)
        sc = ease_out_back(self.bauble_p)[self.bauble_id][:, None]
        Pb = (self.bauble_center + (self.baubles.P - self.bauble_center) * sc) * s
        add("baubles", self.baubles, Pb, self.bauble_p[self.bauble_id] > 0.01)

        # twinkling lights
        wound = -1 if show.garland >= 1 else 0.6 + (1 - show.garland) * (TOP - 0.6)
        self.light_p = self._step(self.light_p, (g >= self.light_T) & (self.light_y > wound), dt, 2.5)
        tw = self.light_p * (0.6 + 0.4 * np.sin(t * self.light_w + self.light_ph))
        add("lights", self.lights, self.lights.P * s, self.light_p[self.light_id] > 0.01, E=tw[self.light_id].astype(np.float32))

        # star
        self.star_p = float(self._step(self.star_p, g >= 0.86 and show.star, dt, 1.8))
        if self.star_p > 0.01:
            Ps = rot_y(self.star.P - self.star_center, t * 0.8) * float(ease_out_back(self.star_p)) + self.star_center
            add("star", self.star, Ps * s, E=np.full(len(Ps), 0.9 + 0.1 * math.sin(t * 3), np.float32))
            if a < 0.9:                         # rays always face the viewer
                k = float(ease_out_back(self.star_p)) * (0.9 + 0.1 * math.sin(t * 2.3))
                x, y = self.flare_xy.T * k
                Pf = np.stack([x * math.cos(ctl.yaw), y, x * math.sin(ctl.yaw)], 1) + self.star_center * s
                add(None, self.flare, Pf, E=self.flare_e * (1 - a) * self.star_p)

        # gifts drop in and bounce
        called = np.array([show.gift_out(i) for i in range(len(GIFTS))])
        self.gift_p = self._step(self.gift_p, (g >= self.gift_T) & called, dt, 1.3)
        drop = (1 - ease_out_bounce(self.gift_p)) * 3.5
        Pg = self.gifts.P.copy()
        Pg[:, 1] += drop[self.gift_id]
        add("gifts", self.gifts, Pg, self.gift_p[self.gift_id] > 0.0)

        if show.floor >= 1:
            add(None, self.ground, self.ground.P)
            add(None, self.circle, self.circle.P)
        elif show.floor > 0:                    # spreads outwards behind a bright edge
            edge = show.floor * 4.2
            for cl, r in ((self.ground, self.ground_r), (self.circle, self.circle_r)):
                lit = np.clip(1 - (edge - r) / 0.7, 0, 1)
                add(None, cl, cl.P, r < edge, E=np.maximum(cl.E, lit * 0.95))
        self._show_parts(ctl, t, add)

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
            lum = 0.16 + 0.95 * diff
            fog = np.clip(1.12 - (z2[win] - CAM_DIST) * 0.07, 0.55, 1.15)
            C = cl.C[win]
            rgb = C * ((0.12 + 1.05 * lum) * fog)[:, None] + spec[:, None] * 0.9
            rgb += (0.75 * diff ** 5)[:, None] * (0.45 + 0.55 * C)      # frosty where the light hits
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
    # thumb resting on the curled fingers = pointing; thumb out = pinch pose
    thumb_tucked = min(np.linalg.norm(q[4] - q[i]) for i in (5, 6, 9, 10, 11, 14, 15)) / size < 0.42
    if not (ext["middle"] or ext["ring"] or ext["pinky"]) and ratio["index"] > 1.05:
        gesture = "point" if thumb_tucked and pinch > 0.5 and ratio["index"] > 1.22 else "pinch"
    elif n_ext == 0:
        gesture = "fist"
    elif n_ext == 4 and pinch > 0.45:
        gesture = "open"
    elif ext["index"] and ext["middle"] and not (ext["ring"] or ext["pinky"]):
        gesture = "peace"
    else:
        gesture = "other"
    center = q[[0, 5, 9, 13, 17]].mean(0)
    return {"gesture": gesture, "pinch": pinch, "center": center / [aspect, 1.0], "center_a": center,
            "tip": q[8], "thumb": q[4], "size": size,
            "snap": float(np.linalg.norm(q[4] - q[12]) / size),         # thumb to middle finger
            "reach": float(np.linalg.norm(q[12] - q[9]) / size)}        # how far the middle finger is uncurled


class HandRoles:
    """Decides which hand is the left and which the right, and sticks to it.

    The detector names each hand afresh in every picture and sometimes gets it
    wrong, so each hand is followed by position and its names are put to a vote.
    """

    KEEP = 0.6          # seconds a lost hand is remembered

    def __init__(self, swap=False):
        self.swap = swap
        self.tracks = []

    def __call__(self, hands, now):
        """hands: dicts with center_a, size, label, score. Returns them with "side" set."""
        # the detector sometimes reports one hand twice, on top of itself, or sees tiny ones
        kept = []
        for h in sorted(hands, key=lambda h: -h["score"]):
            if h["size"] > 0.09 and all(np.linalg.norm(h["center_a"] - k["center_a"]) > 0.6 * max(h["size"], k["size"]) for k in kept):
                kept.append(h)
        self.tracks = [tr for tr in self.tracks if now - tr["seen"] < self.KEEP]
        pairs = sorted(((float(np.linalg.norm(h["center_a"] - tr["pos"])), i, j)
                        for i, h in enumerate(kept) for j, tr in enumerate(self.tracks)))
        owner = {}
        for d, i, j in pairs:
            if d < 0.35 and i not in owner and j not in owner.values():
                owner[i] = j
        for i, h in enumerate(kept):
            if i in owner:
                tr = self.tracks[owner[i]]
            else:
                tr = {"vote": 0.0, "side": None}
                self.tracks.append(tr)
            tr["pos"], tr["seen"] = h["center_a"], now
            tr["vote"] = float(np.clip(tr["vote"] + (h["score"] if h["label"] == "Right" else -h["score"]), -12, 12))
            h["track"] = tr
        for h in kept:
            tr = h["track"]
            named = "right" if tr["vote"] > 0 else "left"
            if abs(tr["vote"]) >= (2 if tr["side"] is None else 8) and tr["side"] != named:
                wrong = lambda o: abs(o["vote"]) >= 8 and (o["vote"] > 0) != (o["side"] == "right")
                taken = any(k is not h and k["track"]["side"] == named and not wrong(k["track"]) for k in kept)
                if not taken:
                    tr["side"] = named
                elif tr["side"] is None:            # two "right" hands: the newcomer is the other one
                    tr["side"] = "left" if named == "right" else "right"
        for h in kept:
            side = h.pop("track")["side"]
            h["side"] = {"left": "right", "right": "left"}.get(side) if self.swap else side
        return kept


class HandTracker:
    def __init__(self, cam_index=0, swap=False):
        import cv2
        import mediapipe as mp
        self.cv2, self.mp = cv2, mp
        # open on the main thread: macOS only asks for camera permission from there
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open camera {cam_index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.roles = HandRoles(swap)
        self.lock = threading.Lock()
        self.hands, self.preview, self.stamp = [], None, 0.0
        self.view = (256, None)         # size of the picture to hand out; no height = uncropped
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        cv2, mp = self.cv2, self.mp
        det = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1,
                                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
        draw = mp.solutions.drawing_utils
        dots = draw.DrawingSpec(color=(255, 255, 255), thickness=-1, circle_radius=5)
        lines = draw.DrawingSpec(color=(245, 245, 245), thickness=2)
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
            for lm, side in zip(res.multi_hand_landmarks or [], res.multi_handedness or []):
                pts = np.array([(l.x, l.y, l.z) for l in lm.landmark])
                info = analyse_hand(pts, w / h)
                # the detector expects a mirrored picture, which this is
                info["label"], info["score"] = side.classification[0].label, side.classification[0].score
                info["wrist"] = (int(pts[0, 0] * w), int(pts[0, 1] * h))
                hands.append(info)
                draw.draw_landmarks(rgb, lm, mp.solutions.hands.HAND_CONNECTIONS, dots, lines)
            hands = self.roles(hands, time.time())
            for info in hands:
                cx, cy = info["wrist"]
                text = f"{(info['side'] or '?').upper()} {info['gesture']}"
                big = self.view[1] is not None
                cv2.putText(rgb, text, (int(np.clip(cx - 70, 5, w - 220)), min(h - (70 if big else 10), cy + 40)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6 if big else 1.0,
                            (110, 210, 255) if info["side"] == "left" else (255, 230, 80), 2 if big else 3, cv2.LINE_AA)
            vw, vh = self.view
            if vh:                      # fill the view, cutting off the top and bottom
                keep = min(h, round(w * vh / vw))
                rgb = rgb[(h - keep) // 2:(h + keep) // 2]
            small = np.ascontiguousarray(cv2.resize(rgb, (vw, vh or round(vw * h / w))))
            with self.lock:
                self.hands, self.preview, self.stamp = hands, small, time.time()

    def get(self):
        with self.lock:
            fresh = time.time() - self.stamp < 0.5
            return (self.hands if fresh else []), self.preview, self.stamp

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


# --------------------------------------------------------------------------- controls
STYLES = ("ascii", "neon")
PEACE_HOLD = 0.4        # seconds the peace sign must be held to switch style
PEACE_REARM = 0.5       # seconds without it before it can switch again
POSE_HOLD = 0.12        # seconds a pose must last before it does anything
ZOOM_HOLD = 0.25        # seconds both fists must be closed before they zoom
GRACE = 0.3             # seconds of misread pose that are forgiven

SPIN_GAIN = 0.5         # tree turns per finger circle
MAX_SPIN = 4.5          # rad/s, however fast the finger goes


class CircleTracker:
    """Measures how far a fingertip has travelled around a circle.

    It adds up changes in the fingertip's direction of travel, so there is no
    circle centre to find, and drifting or waving in straight lines counts as
    nothing. Turning only starts after a clear arc, which keeps small
    movements from nudging the tree.
    """

    STEP = 0.12         # shortest move that counts, in hand sizes
    PAUSE = 0.35        # seconds without such a move = the circle has ended

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = self.heading = None
        self.arc = 0.0
        self.moved_at = -10.0
        self.turning = False

    def __call__(self, tip, size, now, start_arc):
        """Angle (radians, positive = clockwise on screen) added by this sample."""
        if self.last is None or now - self.moved_at > self.PAUSE:
            if self.last is None or self.turning or self.heading is not None:
                self.reset()
                self.last, self.moved_at = tip, now
                return 0.0
        move = tip - self.last
        if np.linalg.norm(move) < self.STEP * size:
            return 0.0
        heading = math.atan2(move[1], move[0])
        self.last, self.moved_at = tip, now
        previous, self.heading = self.heading, heading
        if previous is None:
            return 0.0
        turn = (heading - previous + math.pi) % TAU - math.pi
        if abs(turn) > 2.6:             # straight back the way it came: a wave, not a circle
            self.arc = 0.0
            return 0.0
        if self.turning:
            return turn
        self.arc = self.arc + turn if self.arc * turn >= 0 else turn
        self.turning = abs(self.arc) > start_arc
        return 0.0


class Controls:
    def __init__(self, style=STYLES[0], spin_speed=1.0, build=False):
        self.spin_gain = SPIN_GAIN * spin_speed
        self.circle = CircleTracker()
        self.style = style
        self.peace_since = None         # when the current peace sign started
        self.peace_seen = -10.0
        self.peace_used = False         # one switch per sign, however long it is held
        self.show = Show(CircleTracker, active=build)
        self.reset()

    def next_style(self):
        self.style = STYLES[(STYLES.index(self.style) + 1) % len(STYLES)]

    def _track_peace(self, showing, now):
        if showing:
            self.peace_seen = now
            if self.peace_since is None:
                self.peace_since = now
            if not self.peace_used and now - self.peace_since >= PEACE_HOLD:
                self.peace_used = True
                self.next_style()
        else:
            if not self.peace_used:
                self.peace_since = None
            if now - self.peace_seen > PEACE_REARM:
                self.peace_since, self.peace_used = None, False

    def reset(self):
        self.growth, self.growth_t = 0.0, 1.0          # grows in on launch
        self.yaw, self.yaw_vel, self.yaw_vel_t = 0.0, 0.35, 0.35
        self.yaw_t = 0.0                # where the finger wants the tree to point
        self.circle.reset()
        self.hand_stamp = None
        self.grab = None                # (hand height, tilt) when the right fist closed
        self.zoom_grab = None           # (distance between fists, zoom) when both closed
        self.zoomed_at = -10.0
        self.pitch, self.pitch_t = 0.28, 0.28
        self.zoom, self.zoom_t = 1.0, 1.0
        self.explode, self.explode_t = 0.0, 0.0
        self.snow, self.snow_t = 0.3, 0.3
        self.auto_spin = True
        self.pose = {"left": (None, 0.0), "right": (None, 0.0)}       # (gesture, since when)
        self.last_hand = -10.0

    def build(self):
        """Clear the stage and build the tree step by step."""
        self.reset()
        self.growth = 1.0               # the show decides what can be seen
        self.show.restart()

    def finish_build(self):
        """Hand over to the normal controls; skips whatever has not been built yet."""
        if self.show.active:
            self.show.finish()
        self.snow_t = 0.3
        self.yaw_vel_t = 0.35 if self.auto_spin else 0.0
        self.zoomed_at = self.last_hand = time.time()       # poses still held from the show do nothing

    def turn(self, angle):
        """Turn right away; positive moves the front of the tree to the right."""
        self.yaw -= angle
        self.yaw_t -= angle

    def _follow_finger(self, hand, stamp):
        """Circling the right index finger turns the tree; nothing else does."""
        if stamp == self.hand_stamp:
            return                      # same camera picture as last time
        self.hand_stamp = stamp
        # where the thumb is does not matter: only the left hand grows the tree
        if hand and hand["gesture"] in ("point", "pinch"):
            self.yaw_t += self.circle(hand["tip"], hand["size"], stamp, 1.2) * self.spin_gain
        elif stamp - self.circle.moved_at > CircleTracker.PAUSE:
            self.circle.reset()

    def _held(self, side, gesture, now, hold=POSE_HOLD):
        pose, since = self.pose[side]
        return pose == gesture and now - since >= hold

    def _zoom(self, left, right, now):
        """Two closed fists take hold of the tree. Any other pose leaves the zoom alone."""
        if not (left and right and left["gesture"] == right["gesture"] == "fist"):
            if now - self.zoomed_at > GRACE:
                self.zoom_grab = None
            return
        d = float(np.linalg.norm(left["center_a"] - right["center_a"]))
        if self.zoom_grab is None:
            if not (self._held("left", "fist", now, ZOOM_HOLD) and self._held("right", "fist", now, ZOOM_HOLD)):
                return
            self.zoom_grab = (d, self.zoom_t)
        self.zoomed_at = now
        self.zoom_t = float(np.clip(self.zoom_grab[1] * (d + 0.25) / (self.zoom_grab[0] + 0.25), 0.5, 2.5))

    def apply_hands(self, hands, now, stamp=None):
        """The right hand moves the view, the left hand changes the tree, both fists zoom."""
        stamp = now if stamp is None else stamp
        by_side = {h["side"]: h for h in hands}
        left, right = by_side.get("left"), by_side.get("right")
        for side, hand in (("left", left), ("right", right)):
            gesture = hand["gesture"] if hand else None
            if gesture != self.pose[side][0]:
                self.pose[side] = (gesture, now)
        self._track_peace(left is not None and left["gesture"] == "peace", now)
        if self.show.active:
            self.show.apply_hands({h["side"] or "?": h for h in hands}, now, stamp, self.yaw)
            return
        self._follow_finger(right, stamp)
        self._zoom(left, right, now)
        if not hands:
            resting = now - self.last_hand > 1.5
            self.yaw_vel_t = 0.35 if self.auto_spin and resting else 0.0
            self.grab = None
            return
        self.last_hand = now
        self.yaw_vel_t = 0.0            # a hand in view holds the tree still
        both_fists = self.zoom_grab is not None or (
            left and right and left["gesture"] == right["gesture"] == "fist")

        # right fist alone grabs the view: up / down tilts it from where it was.
        # A fist left over from zooming does not count until it has opened.
        if not both_fists and self._held("right", "fist", now) and self.pose["right"][1] > self.zoomed_at:
            y = float(right["center"][1])
            if self.grab is None:
                self.grab = (y, self.pitch_t)
            travel = self.grab[0] - y
            travel = math.copysign(max(0.0, abs(travel) - 0.03), travel)
            self.pitch_t = float(np.clip(self.grab[1] + travel * 1.4, -0.2, 0.85))
        else:
            self.grab = None

        # letting go after a zoom opens the hand; that is not a grow or a burst
        if both_fists or self.pose["left"][1] - self.zoomed_at < 1.0:
            return
        if self._held("left", "pinch", now):
            self.growth_t = float(np.clip((left["pinch"] - 0.18) / 0.8, 0, 1))
        elif self._held("left", "open", now):
            self.explode_t, self.snow_t = 1.0, 1.0
        elif self._held("left", "fist", now):
            self.explode_t, self.snow_t = 0.0, 0.3

    def update(self, dt):
        if self.show.active:
            self.growth = self.growth_t = 1.0
            self.explode_t = 0.0
            self.yaw_vel_t = 0.22       # turns gently by itself while it is being built
            self.snow_t = 1.0 if self.show.over else 0.04
            if self.show.update(dt):
                self.finish_build()
        else:
            self.show.update(dt)
        self.growth = approach(self.growth, self.growth_t, 2.5, dt)
        # coasting stops quickly and starts gently
        self.yaw_vel = approach(self.yaw_vel, self.yaw_vel_t, 6.0 if self.yaw_vel_t == 0 else 1.5, dt)
        self.yaw_t += self.yaw_vel * dt
        step = approach(self.yaw, self.yaw_t, 9.0, dt) - self.yaw
        self.yaw += float(np.clip(step, -MAX_SPIN * dt, MAX_SPIN * dt))
        self.yaw_t = float(np.clip(self.yaw_t, self.yaw - 0.8, self.yaw + 0.8))     # never spin on long after the finger
        self.pitch = approach(self.pitch, self.pitch_t, 6.0, dt)
        self.zoom = approach(self.zoom, self.zoom_t, 4.0, dt)
        self.explode = approach(self.explode, self.explode_t, 2.2, dt)
        self.snow = approach(self.snow, self.snow_t, 1.5, dt)


HELP = [
    "RIGHT HAND moves the view",
    "  point and draw circles    : spin",
    "  fist, moved up/down       : tilt",
    "LEFT HAND changes the tree",
    "  thumb-index gap           : grow",
    "  open palm / fist          : burst / gather",
    "  peace sign (hold briefly) : switch style",
    "BOTH FISTS apart/together   : zoom",
    "  open a hand to lock the zoom",
    "KEYS  arrows grow/spin  W/S tilt  +/- zoom",
    "      SPACE burst  A auto-spin  P preview",
    "      T style  G glow  H help  R reset",
    "      X swap hands  V camera view  B build again",
    "      ESC quit",
]


def pick_font(size):
    for name in ("menlo", "monaco", "consolas", "dejavusansmono", "couriernew", "courier"):
        path = pygame.font.match_font(name)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size + 4)


class StyleWipe:
    """Glitchy change of style: the old picture tears away in horizontal bands."""

    def __init__(self, old, now, duration=0.7, band=22):
        self.old, self.t0, self.duration, self.band = old, now, duration, band
        n = old.get_height() // band + 1
        self.leave = rng.uniform(0.15, 1.0, n)
        self.side = rng.choice([-1, 1], n)

    def draw(self, screen, now):
        p = (now - self.t0) / self.duration
        for i in np.nonzero(self.leave > p)[0]:
            y = int(i) * self.band
            dx = int(self.side[i] * 160 * (p / self.leave[i]) ** 3)
            screen.blit(self.old, (dx, y), (0, y, self.old.get_width(), self.band))
        return p < 1


def draw_text(screen, font, text, pos, color, shadow):
    if shadow:
        screen.blit(font.render(text, True, (0, 10, 60)), (pos[0] + 1, pos[1] + 1))
    screen.blit(font.render(text, True, color), pos)


def draw_hint(screen, font, small, text, keys, progress, on_blue):
    """The next gesture, at the bottom of the tree view."""
    a = font.render(text, True, (255, 255, 255))
    room = screen.get_width() - 56
    if a.get_width() > room:            # narrow camera view
        a = pygame.transform.smoothscale(a, (room, round(a.get_height() * room / a.get_width())))
    b = small.render(keys, True, (190, 214, 255) if on_blue else (165, 172, 190))
    w, h = max(a.get_width(), b.get_width()) + 32, 58 if progress is None else 68
    x = 14 if w + 300 < screen.get_width() else (screen.get_width() - w) // 2      # leaves room for the camera corner
    y = screen.get_height() - h - 12
    card = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(card, (0, 14, 70, 190) if on_blue else (12, 14, 22, 205), (0, 0, w, h), border_radius=8)
    card.blit(a, (16, 8))
    card.blit(b, (16, 34))
    if progress is not None:
        pygame.draw.rect(card, (255, 255, 255, 50), (16, h - 12, w - 32, 4))
        pygame.draw.rect(card, (255, 214, 90, 255), (16, h - 12, int((w - 32) * progress), 4))
    screen.blit(card, (x, y))


def main():
    ap = argparse.ArgumentParser(description="Hand-controlled ASCII Christmas tree")
    ap.add_argument("--width", type=int, default=1000)
    ap.add_argument("--height", type=int, default=860)
    ap.add_argument("--font-size", type=int, default=8, help="smaller = more detail, slower")
    ap.add_argument("--density", type=float, default=1.0, help="point-cloud density multiplier")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--style", choices=STYLES, default=STYLES[0], help="look to start with")
    ap.add_argument("--spin-speed", type=float, default=1.0, help="how far the tree turns per finger circle (1 = half a turn)")
    ap.add_argument("--skip-build", action="store_true", help="start with the finished tree")
    ap.add_argument("--no-hints", action="store_true", help="start with the on-screen guides hidden (H shows them)")
    ap.add_argument("--camera-view", action="store_true", help="start with the large camera picture above the tree")
    ap.add_argument("--swap-hands", action="store_true", help="swap the jobs of the left and right hand")
    ap.add_argument("--no-camera", action="store_true", help="keyboard / mouse only")
    ap.add_argument("--fps", type=int, default=40)
    ap.add_argument("--screenshot", help=argparse.SUPPRESS)
    ap.add_argument("--frames", type=int, default=90, help=argparse.SUPPRESS)
    args = ap.parse_args()

    pygame.init()
    desktop_h = pygame.display.get_desktop_sizes()[0][1]
    hud_font, hint_font = pick_font(13), pick_font(19)
    scene = Scene(args.density)
    neon = NeonStyle(args.width, args.height)
    ctl = Controls(args.style, args.spin_speed, build=not args.skip_build)
    if ctl.show.active:
        ctl.build()
    shown_style, wipe = ctl.style, None

    def set_layout(camera_view):
        """Returns the window, the part of it for the tree, its picture and the ASCII renderer."""
        w, h, cam_h, size = args.width, args.height, 0, args.font_size
        if camera_view:                 # tall window: camera above, tree below
            h = min(1060, max(700, desktop_h - 110))
            w = round(h * 0.66)
            cam_h, size = round(w * 0.56), max(6, args.font_size - 2)
        screen = pygame.display.set_mode((w, h))
        neon.resize(w, h - cam_h)
        if tracker:
            tracker.view = (w, cam_h) if camera_view else (256, None)
        return screen, pygame.Rect(0, cam_h, w, h - cam_h), pygame.Surface((w, h - cam_h)), Renderer(pick_font(size), w, h - cam_h)

    tracker = None
    if not args.no_camera:
        try:
            tracker = HandTracker(args.camera, args.swap_hands)
        except Exception as ex:  # keep going with keyboard / mouse
            print(f"[hand tracking off] {ex}")

    camera_view = args.camera_view and tracker is not None
    screen, area, frame_img, renderer = set_layout(camera_view)
    pygame.display.set_caption("Christmas Tree")
    show_help, show_preview, glow = not args.no_hints, True, True
    handover = -10.0                    # when the build show ended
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
                elif k == pygame.K_b:
                    wipe = StyleWipe(frame_img.copy(), now)
                    ctl.build()
                elif k == pygame.K_n:
                    ctl.show.skip_step(ctl.yaw)
                elif k == pygame.K_RETURN:
                    if ctl.show.active:
                        ctl.finish_build()
                elif k == pygame.K_v and tracker:
                    camera_view, wipe = not camera_view, None
                    screen, area, frame_img, renderer = set_layout(camera_view)
                elif k == pygame.K_SPACE and not ctl.show.active:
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
                elif k == pygame.K_x and tracker:
                    tracker.roles.swap = not tracker.roles.swap
                elif k == pygame.K_t:
                    ctl.next_style()
                elif k in (pygame.K_1, pygame.K_2):
                    ctl.style = STYLES[k - pygame.K_1]
                elif k == pygame.K_r:
                    ctl.reset()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                dragging = True
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.MOUSEMOTION and dragging:
                ctl.turn(ev.rel[0] * 0.01)
                ctl.pitch_t = float(np.clip(ctl.pitch_t + ev.rel[1] * 0.005, -0.2, 0.85))
            elif ev.type == pygame.MOUSEWHEEL:
                ctl.zoom_t = float(np.clip(ctl.zoom_t * (1.1 ** ev.y), 0.5, 2.5))

        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP] and not ctl.show.active:
            ctl.growth_t = min(1.0, ctl.growth_t + 0.6 * dt)
        if keys[pygame.K_DOWN] and not ctl.show.active:
            ctl.growth_t = max(0.0, ctl.growth_t - 0.6 * dt)
        if keys[pygame.K_LEFT]:
            ctl.turn(-1.8 * dt)
        if keys[pygame.K_RIGHT]:
            ctl.turn(1.8 * dt)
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
            hands, preview, stamp = tracker.get()
            ctl.apply_hands(hands, now, stamp)
        building = ctl.show.active
        ctl.update(dt)
        if building and not ctl.show.active:
            handover = now

        if ctl.style != shown_style:
            wipe, shown_style = StyleWipe(frame_img.copy(), now), ctl.style
        if shown_style == "neon":
            frame_img.blit(neon.render(ctl, t, dt, glow), (0, 0))
        else:
            cloud = scene.frame(ctl, t, dt)
            surf = renderer.render(cloud, ctl.yaw, ctl.pitch, ctl.zoom, t)
            frame_img.fill((0, 0, 0))
            ox, oy = (area.w - renderer.W) // 2, (area.h - renderer.H) // 2
            frame_img.blit(surf, (ox, oy))
            if glow:   # cheap bloom: blurred copy added on top
                small = pygame.transform.smoothscale(surf, (renderer.W // 10, renderer.H // 10))
                halo = pygame.transform.smoothscale(small, (renderer.W, renderer.H))
                halo.fill((110, 110, 110), special_flags=pygame.BLEND_RGB_MULT)
                frame_img.blit(halo, (ox, oy), special_flags=pygame.BLEND_RGB_ADD)
        stage = screen.subsurface(area)
        stage.blit(frame_img, (0, 0))
        if wipe and not wipe.draw(stage, now):
            wipe = None
        if camera_view:
            if preview is not None and preview.shape[:2] == (area.y, area.w):
                screen.blit(pygame.image.frombuffer(preview.tobytes(), (area.w, area.y), "RGB"), (0, 0))
            else:
                screen.fill((20, 20, 24), (0, 0, area.w, area.y))

        # HUD
        on_blue = shown_style == "neon"
        show = ctl.show
        if not camera_view:
            status = (f"{shown_style}   growth {ctl.growth * 100:3.0f}%   zoom {ctl.zoom * 100:3.0f}%   "
                      f"left {ctl.pose['left'][0] or '-'}   right {ctl.pose['right'][0] or '-'}   {clock.get_fps():4.1f} fps")
            if not tracker:
                status += "   (no camera: keyboard / mouse)"
            draw_text(stage, hud_font, status, (12, 10), (255, 255, 255) if on_blue else (200, 210, 230), on_blue)
            if show_help and not show.active:
                for i, line in enumerate(HELP):
                    draw_text(stage, hud_font, line, (12, 34 + i * 17),
                              (205, 228, 255) if on_blue else (150, 160, 185), on_blue)
            if show_preview and preview is not None and preview.shape[1] == 256:
                ph, pw = preview.shape[:2]
                img = pygame.image.frombuffer(preview.tobytes(), (pw, ph), "RGB")
                x, y = area.w - pw - 12, area.h - ph - 12
                stage.blit(img, (x, y))
                pygame.draw.rect(stage, (90, 100, 130), (x - 1, y - 1, pw + 2, ph + 2), 1)
        if not show_help:
            pass                        # H hides every guide, also when building again
        elif show.active and not show.over:
            draw_hint(stage, hint_font, hud_font, f"{show.step + 1}/{len(STEPS)}  {show.hint}",
                      "N plays this step   ENTER finishes the tree   H hides this", show.progress, on_blue)
        elif now - handover < 5:
            draw_hint(stage, hint_font, hud_font, "Your hands control the tree now", "H shows the gestures   B builds it again", None, on_blue)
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
